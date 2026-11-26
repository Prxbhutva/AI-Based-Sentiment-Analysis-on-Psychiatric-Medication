# ML-Based Sentiment Analysis of Psychiatric Medications on Social Media

Reference implementation of the RoBERTa + XGBoost ensemble described in the ICCTRDA'25 paper
*"ML-Based Sentiment Analysis of Psychiatric Medications on Social Media"* (Mehta, Agarwal,
Maheshwari, Akshita, Behera, Mohammed, Anand).

Reviews and posts about psychiatric drugs are classified as **positive**, **negative** or **neutral**
by combining a fine-tuned RoBERTa model with an XGBoost classifier trained on engineered features plus
RoBERTa embeddings, and fusing both through a meta-learner and confidence-weighted voting.

```
raw text ─► preprocessing ─┬─► RoBERTa (fine-tuned) ──► class probs ─────────────┐
                           │         └─► 768-d embeddings ─► PCA(100) ─┐         │
                           └─► statistical + lexical + TF-IDF 1-3gram ─┴► XGBoost ┤
                                + medication category / temporal / engagement     ▼
                                              meta-learner (LogReg) + Bayesian-optimised
                                              confidence-weighted voting ─► label
```

## Quick start

```bash
pip install -r requirements.txt

# 1. smoke test, no internet or GPU needed (synthetic data + tiny random RoBERTa)
python -m medsent.train --sample --model tiny-random --epochs 2 --out outputs/smoke
pytest -q

# 2. real data: download Drugs.com reviews (UCI #462) and keep psychiatric conditions
python scripts/prepare_data.py

# 3. full experiment from the paper: roberta-base, 5-fold stratified CV, all baselines
python -m medsent.train --out outputs/full
#    pure stacking (LR meta-model only, no weighted voting): add --ensemble stacking
#    faster look: python -m medsent.train --limit 8000 --max-folds 1 --out outputs/quick

# 4. train once on everything and classify new text
python scripts/predict.py --save models/final
python scripts/predict.py --load models/final --text "Lexapro gave me my life back"
```

### Collecting Reddit data

`scripts/collect_reddit.py` pulls posts and comments that mention psychiatric drugs from about 20
mental-health subreddits through Reddit's official API (PRAW, needs your own free API key). Reddit
posts have no star ratings, so label them by hand or pseudo-label them with the Drugs.com model
(`scripts/predict.py --input reddit.csv --min-confidence 0.9`) and spot-check before training.
Details and the ethics notes are in the script's header.

A GPU is strongly recommended for steps 3 and 4. `notebooks/run_colab.ipynb` runs everything on
Google Colab. Results land in the `--out` folder: `RESULTS.md`, `table1…table4*.csv`,
`compare_*.png` (Figures 2-5), `per_fold_metrics.csv` and `oof_predictions.csv`.

## Dataset

The paper does not name or publish its corpus, so this code uses the public
**Drugs.com Drug Review dataset** (Gräßer, Kallumadi, Malberg & Zaunseder, 2018, UCI ML Repository #462),
filtered to psychiatric conditions (depression, anxiety, panic, bipolar, schizophrenia, OCD, PTSD,
ADHD, insomnia, …). Star ratings are mapped to sentiment: 1-4 negative, 5-6 neutral, 7-10 positive.
The class balance therefore differs from the paper's Table 2 (Drugs.com skews positive), and numbers
from this repo should not be read as a reproduction of the paper's figures.

To use your own data, pass any CSV with a `review` column and either `label`
(positive/negative/neutral) or `rating`: `python -m medsent.train --data my.csv`.
Optional columns `drugName`, `date` and `usefulCount` enable the medication, temporal and engagement features.

`--sample` generates **synthetic template sentences** for testing the code only. They are not patient
reviews and the scores they produce are meaningless.

## How the code maps to the paper (Section 3)

| Paper | Code |
|---|---|
| Preprocessing: normalisation, URL / mention / hashtag standardisation, removal of irrelevant text, medication-name standardisation via a pharmaceutical dictionary, emoji → text, segmentation of long text, redundancy checks | `medsent/preprocess.py`, dictionary in `medsent/lexicons.py` |
| RoBERTa base transformer, fine-tuned 5 epochs, batch 16, AdamW, weight decay 0.01 | `medsent/roberta_model.py`, `configs/default.yaml → roberta` |
| Statistical features: text length, medication mentions, `!` / `?` frequency (emotional density) | `features.handcrafted_features` |
| Lexical features: VADER, TextBlob polarity, domain-specific dictionaries | `features.handcrafted_features`, `lexicons.DOMAIN_POSITIVE/NEGATIVE` |
| N-gram features: TF-IDF uni/bi/tri-grams with stop-word removal | `features.FeatureBuilder` |
| Semantic features: 768-d fine-tuned RoBERTa embeddings → PCA top 100 | `RobertaSentiment.predict_proba_and_embed`, `FeatureBuilder` |
| Medication category (antidepressant, antipsychotic, mood stabiliser), temporal indicators, engagement metrics | `features.handcrafted_features` (`cat_*`, `year`, `month`, `log_useful`) |
| XGBoost: 1000 estimators, max depth 6, lr 0.1, early stopping on validation loss, sample-weight class balancing | `medsent/xgb_model.py` |
| Meta-learning logistic regression on raw predictions, confidence values and agreement measures | `ensemble.meta_features`, `ConfidenceWeightedEnsemble` |
| Weighted voting, higher weight for high-confidence predictions, weights tuned by Bayesian optimisation for accuracy / F1 / precision / recall | `ConfidenceWeightedEnsemble` (Optuna TPE, objective = mean of the four metrics) |
| 5-fold stratified cross-validation | `medsent/train.py` |
| Table 1 (overall metrics with 95 % CI) | `evaluate.table1` (bootstrap CI over pooled out-of-fold predictions) |
| Table 2 (per class), Table 3 (normalised confusion matrix) | `evaluate.table2`, `evaluate.table3` |
| Table 4 baselines: Naive Bayes, VADER + BiLSTM, TF-IDF, NB-SVM-LR ensemble, RF-AdaBoost-LR-ExtraTrees ensemble | `medsent/baselines.py` |
| Figures 2-5 (bar charts of accuracy, macro F1, precision, recall) | `evaluate.comparison_plots` → `compare_*.png` |

### Implementation choices the paper leaves open

* **Validation data.** Inside each training fold, 15 % is held out. XGBoost early-stops on it, and the
  meta-learner and voting weights are fitted on it, so neither ever sees the test fold.
  The meta-learner's probabilities used during the weight search are themselves out-of-fold.
* **Voting rule.** `p = w_r·g(c_r)·p_roberta + w_x·g(c_x)·p_xgb + w_m·p_meta` with
  `g(c) = 1 + β·[c ≥ τ]`; Optuna searches `w_r, w_x, w_m, β, τ`.
* **Embeddings.** Mean-pooled last hidden layer of the fine-tuned model. XGBoost is trained on embeddings
  of RoBERTa's own training data, as the paper describes; the test fold stays unseen by both.
* **RoBERTa learning rate** 2e-5 with 6 % linear warm-up and max length 256 tokens (not stated in the paper).
* **Simple "TF-IDF" baseline** is TF-IDF + logistic regression.
* **Expert review of outliers** mentioned in the paper is a manual step; `oof_predictions.csv` lists every
  prediction of every model to support it.

## Repository layout

```
configs/default.yaml        hyper-parameters (all values from the paper where given)
medsent/preprocess.py       text cleaning pipeline
medsent/lexicons.py         medication dictionary + domain sentiment cues
medsent/features.py         engineered features + TF-IDF + PCA embeddings
medsent/roberta_model.py    RoBERTa fine-tuning, probabilities, embeddings
medsent/xgb_model.py        XGBoost component
medsent/ensemble.py         meta-learner + Bayesian-optimised confidence-weighted voting
medsent/baselines.py        Table 4 baselines
medsent/evaluate.py         metrics, bootstrap CIs, tables, figures
medsent/train.py            cross-validated experiment (entry point)
scripts/prepare_data.py     download + filter Drugs.com data
scripts/predict.py          train a final model, classify new text or label a CSV
scripts/collect_reddit.py   collect Reddit posts via the official API
notebooks/run_colab.ipynb   GPU run on Google Colab
tests/                      unit + end-to-end smoke tests
```

## Ethics

The reviews are public, but they describe mental-health experiences. Do not try to identify reviewers,
and do not use predictions for decisions about individual patients.

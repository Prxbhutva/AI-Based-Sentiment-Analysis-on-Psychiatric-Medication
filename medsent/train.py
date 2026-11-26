"""End-to-end training / evaluation with 5-fold stratified cross-validation.

For each outer fold:
  outer-train ──split──> inner-train (85 %) + inner-val (15 %)
  1. fine-tune RoBERTa on inner-train
  2. RoBERTa -> probabilities + 768-d embeddings for inner-train / inner-val / test
  3. build engineered features (fit on inner-train), append PCA(100) of embeddings
  4. XGBoost on inner-train, early stopping on inner-val, balanced sample weights
  5. meta-learner + Bayesian-optimised confidence-weighted voting fitted on inner-val
  6. predict the held-out test fold with RoBERTa, XGBoost and the ensemble
Baselines are trained on the whole outer-train and scored on the same test fold.
Out-of-fold predictions are pooled for the final tables.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split

from .baselines import run_baselines
from .data import LABELS, encode_labels, load_csv, make_sample_data
from .ensemble import ConfidenceWeightedEnsemble
from .evaluate import core_metrics, write_report
from .features import FeatureBuilder
from .preprocess import preprocess_frame
from .roberta_model import RobertaSentiment
from .xgb_model import XGBSentiment


def run(cfg: dict, df: pd.DataFrame, out_dir: Path, dataset_name: str, skip_baselines=False, max_folds=None):
    seed = cfg["cv"]["seed"]
    df = preprocess_frame(df, "review", max_segment_words=cfg["data"]["max_segment_words"])
    y_all = encode_labels(df["label"])
    print(f"{len(df)} reviews after preprocessing; class counts:",
          dict(zip(LABELS, np.bincount(y_all, minlength=3))))

    skf = StratifiedKFold(cfg["cv"]["n_folds"], shuffle=True, random_state=seed)
    oof = {k: np.full(len(df), -1) for k in ("roberta", "xgboost", "roberta_xgboost_ensemble")}
    base_oof: dict[str, np.ndarray] = {}
    per_fold = []

    for fold, (tr, te) in enumerate(skf.split(df, y_all)):
        if max_folds is not None and fold >= max_folds:
            break
        t0 = time.time()
        print(f"\n=== fold {fold + 1}/{cfg['cv']['n_folds']}  train={len(tr)} test={len(te)}")
        itr, iva = train_test_split(tr, test_size=cfg["cv"]["inner_val_size"], stratify=y_all[tr], random_state=seed)
        d_tr, d_va, d_te = df.iloc[itr], df.iloc[iva], df.iloc[te]
        y_tr, y_va, y_te = y_all[itr], y_all[iva], y_all[te]

        rc = cfg["roberta"]
        rob = RobertaSentiment(rc["model_name"], 3, rc["epochs"], rc["batch_size"], rc["lr"], rc["weight_decay"],
                               rc["max_length"], rc["warmup_ratio"], seed=seed).fit(d_tr["text"], y_tr)
        pr_tr, e_tr = rob.predict_proba_and_embed(d_tr["text"])
        pr_va, e_va = rob.predict_proba_and_embed(d_va["text"])
        pr_te, e_te = rob.predict_proba_and_embed(d_te["text"])

        fc = cfg["features"]
        fb = FeatureBuilder(fc["tfidf_max_features"], fc["tfidf_ngram_range"], fc["pca_components"], seed)
        X_tr, X_va, X_te = fb.fit_transform(d_tr, e_tr), fb.transform(d_va, e_va), fb.transform(d_te, e_te)

        xc = cfg["xgboost"]
        xg = XGBSentiment(xc["n_estimators"], xc["max_depth"], xc["learning_rate"], xc["early_stopping_rounds"],
                          xc["subsample"], xc["colsample_bytree"], seed).fit(X_tr, y_tr, X_va, y_va)
        px_va, px_te = xg.predict_proba(X_va), xg.predict_proba(X_te)

        ec = cfg["ensemble"]
        ens = ConfidenceWeightedEnsemble(ec["optuna_trials"], ec["high_conf_threshold"], seed, ec.get("mode", "weighted")).fit(pr_va, px_va, y_va)
        pe_te = ens.predict_proba(pr_te, px_te)

        oof["roberta"][te] = pr_te.argmax(1)
        oof["xgboost"][te] = px_te.argmax(1)
        oof["roberta_xgboost_ensemble"][te] = pe_te.argmax(1)
        row = {"fold": fold + 1, "xgb_best_iter": xg.best_iteration,
               **{f"ens_{k}": v for k, v in ens.params.items()},
               **{f"{m}_{k}": v for m in ("roberta", "xgboost", "roberta_xgboost_ensemble")
                  for k, v in core_metrics(y_te, oof[m][te]).items() if k in ("accuracy", "macro_f1")}}

        if not skip_baselines:
            for name, pred in run_baselines(df.iloc[tr]["text"], y_all[tr], d_te["text"], seed).items():
                base_oof.setdefault(name, np.full(len(df), -1))[te] = pred
                row[f"{name}_accuracy"] = core_metrics(y_te, pred)["accuracy"]
        per_fold.append(row)
        print(f"    fold done in {time.time() - t0:.0f}s  ensemble acc={row['roberta_xgboost_ensemble_accuracy']:.4f}"
              f"  macro-F1={row['roberta_xgboost_ensemble_macro_f1']:.4f}")

    mask = oof["roberta_xgboost_ensemble"] >= 0
    y = y_all[mask]
    order = ["naive_bayes", "vader_bilstm", "tfidf", "nb_svm_lr", "rf_ada_lr_et",
             "roberta", "xgboost", "roberta_xgboost_ensemble"]
    preds = {**base_oof, **oof}
    comp = pd.DataFrame({m: core_metrics(y, preds[m][mask]) for m in order if m in preds}).T
    comp = comp[["accuracy", "macro_f1", "macro_precision", "macro_recall", "weighted_f1"]]
    report = write_report(out_dir, y, oof["roberta_xgboost_ensemble"][mask], comp, per_fold,
                          {"dataset": dataset_name, "n_folds": cfg["cv"]["n_folds"],
                           "roberta_model": cfg["roberta"]["model_name"]})
    pd.DataFrame({"text": df["text"][mask], "label": df["label"][mask],
                  **{m: [LABELS[i] for i in preds[m][mask]] for m in comp.index}}).to_csv(
        out_dir / "oof_predictions.csv", index=False)
    print("\n" + report)
    return comp


def main(argv=None):
    ap = argparse.ArgumentParser(description="RoBERTa + XGBoost ensemble for psychiatric-medication sentiment")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", help="CSV with review + label/rating columns (default: config data.path)")
    ap.add_argument("--sample", action="store_true", help="use synthetic sample data (smoke test only)")
    ap.add_argument("--model", help="override roberta.model_name, e.g. distilroberta-base or tiny-random")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit", type=int, help="stratified subsample of N reviews (quick experiments)")
    ap.add_argument("--max-folds", type=int, help="stop after this many folds")
    ap.add_argument("--ensemble", choices=["weighted", "stacking"], help="override ensemble.mode")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--out", default="outputs/run")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(open(a.config))
    if a.model:
        cfg["roberta"]["model_name"] = a.model
    if a.ensemble:
        cfg["ensemble"]["mode"] = a.ensemble
    if a.epochs:
        cfg["roberta"]["epochs"] = a.epochs
    if a.sample:
        df, name = make_sample_data(), "synthetic sample data (NOT real reviews)"
    else:
        path = a.data or cfg["data"]["path"]
        df, name = load_csv(path, cfg["data"]["text_col"], cfg["data"]["label_col"]), path
    if a.limit and a.limit < len(df):
        df, _ = train_test_split(df, train_size=a.limit, stratify=df["label"], random_state=cfg["cv"]["seed"])
        df = df.reset_index(drop=True)
    run(cfg, df, Path(a.out), name, a.skip_baselines, a.max_folds)


if __name__ == "__main__":
    main()

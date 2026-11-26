"""Train one final model on all data and classify new text.

    python scripts/predict.py --data data/raw/drugs_psych.csv --save models/final
    python scripts/predict.py --load models/final --text "Lexapro made me feel human again"
"""
import argparse
import pickle
import sys
from pathlib import Path

import yaml
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from medsent.data import LABELS, encode_labels, load_csv, make_sample_data  # noqa: E402
from medsent.ensemble import ConfidenceWeightedEnsemble  # noqa: E402
from medsent.features import FeatureBuilder  # noqa: E402
from medsent.preprocess import clean_text, normalize, preprocess_frame  # noqa: E402
from medsent.roberta_model import RobertaSentiment  # noqa: E402
from medsent.xgb_model import XGBSentiment  # noqa: E402


def train_final(cfg, df):
    df = preprocess_frame(df)
    y = encode_labels(df["label"])
    tr, va = train_test_split(range(len(df)), test_size=cfg["cv"]["inner_val_size"], stratify=y, random_state=42)
    d_tr, d_va = df.iloc[tr], df.iloc[va]
    rc, fc, xc, ec = cfg["roberta"], cfg["features"], cfg["xgboost"], cfg["ensemble"]
    rob = RobertaSentiment(rc["model_name"], 3, rc["epochs"], rc["batch_size"], rc["lr"], rc["weight_decay"],
                           rc["max_length"], rc["warmup_ratio"]).fit(d_tr["text"], y[tr])
    p_tr, e_tr = rob.predict_proba_and_embed(d_tr["text"])
    p_va, e_va = rob.predict_proba_and_embed(d_va["text"])
    fb = FeatureBuilder(fc["tfidf_max_features"], fc["tfidf_ngram_range"], fc["pca_components"])
    X_tr, X_va = fb.fit_transform(d_tr, e_tr), fb.transform(d_va, e_va)
    xg = XGBSentiment(xc["n_estimators"], xc["max_depth"], xc["learning_rate"], xc["early_stopping_rounds"],
                      xc["subsample"], xc["colsample_bytree"]).fit(X_tr, y[tr], X_va, y[va])
    ens = ConfidenceWeightedEnsemble(ec["optuna_trials"], ec["high_conf_threshold"], mode=ec.get("mode", "weighted")).fit(p_va, xg.predict_proba(X_va), y[va])
    return {"roberta": rob, "features": fb, "xgb": xg, "ensemble": ens}


def predict(bundle, texts):
    # same cleaning as training, but without dropping short or duplicate rows
    df = pd.DataFrame({"raw_text": [normalize(t) for t in texts], "text": [clean_text(t) for t in texts]})
    p_r, e = bundle["roberta"].predict_proba_and_embed(df["text"])
    p_x = bundle["xgb"].predict_proba(bundle["features"].transform(df, e))
    p = bundle["ensemble"].predict_proba(p_r, p_x)
    return [(t, LABELS[i], float(pp.max())) for t, i, pp in zip(df["raw_text"], p.argmax(1), p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data"); ap.add_argument("--sample", action="store_true")
    ap.add_argument("--model"); ap.add_argument("--save"); ap.add_argument("--load")
    ap.add_argument("--text", nargs="*")
    ap.add_argument("--input", help="CSV with a review column to label (e.g. Reddit data)")
    ap.add_argument("--output", help="where to write the labelled CSV")
    ap.add_argument("--min-confidence", type=float, default=0.0, help="drop predictions below this confidence")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.model:
        cfg["roberta"]["model_name"] = a.model
    if a.load:
        bundle = pickle.load(open(Path(a.load) / "bundle.pkl", "rb"))
    else:
        df = make_sample_data() if a.sample else load_csv(a.data or cfg["data"]["path"])
        bundle = train_final(cfg, df)
        if a.save:
            Path(a.save).mkdir(parents=True, exist_ok=True)
            pickle.dump(bundle, open(Path(a.save) / "bundle.pkl", "wb"))
    if a.input:
        df = pd.read_csv(a.input)
        res = predict(bundle, df["review"].astype(str).tolist())
        df["label"] = [r[1] for r in res]
        df["confidence"] = [r[2] for r in res]
        df = df[df["confidence"] >= a.min_confidence]
        df.to_csv(a.output or a.input.replace(".csv", "_labelled.csv"), index=False)
        print(f"labelled {len(df)} rows (confidence >= {a.min_confidence})")
        print(df["label"].value_counts().to_string())
        return
    for t, lab, conf in predict(bundle, a.text or ["Zoloft saved my life, no side effects at all!",
                                                   "Seroquel turned me into a zombie and I gained 20 lbs.",
                                                   "Week two on Lexapro, not much change yet."]):
        print(f"{lab:>8}  {conf:.2f}  {t}")


if __name__ == "__main__":
    main()

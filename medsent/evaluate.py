"""Metrics, bootstrap confidence intervals and figures matching Tables 1-4 / Figures 2-5."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             precision_score, recall_score)

from .data import LABELS


def core_metrics(y, p):
    return {"accuracy": accuracy_score(y, p),
            "macro_precision": precision_score(y, p, average="macro", zero_division=0),
            "macro_recall": recall_score(y, p, average="macro", zero_division=0),
            "macro_f1": f1_score(y, p, average="macro", zero_division=0),
            "weighted_f1": f1_score(y, p, average="weighted", zero_division=0)}


def bootstrap_ci(y, p, n_boot=1000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    samples = {k: [] for k in core_metrics(y, p)}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for k, v in core_metrics(y[idx], p[idx]).items():
            samples[k].append(v)
    return {k: (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))) for k, v in samples.items()}


def table1(y, p):
    m, ci = core_metrics(y, p), bootstrap_ci(y, p)
    names = {"accuracy": "Accuracy", "macro_precision": "Macro-averaged Precision",
             "macro_recall": "Macro-averaged Recall", "macro_f1": "Macro-averaged F1-Score",
             "weighted_f1": "Weighted-averaged F1-Score"}
    return pd.DataFrame([{"Metric": names[k], "Score": f"{100 * m[k]:.1f}%",
                          "95% CI": f"[{100 * ci[k][0]:.1f}%, {100 * ci[k][1]:.1f}%]"} for k in names])


def table2(y, p):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(len(LABELS)), zero_division=0)
    rows = [{"Sentiment Class": LABELS[i].title(), "Precision": pr[i], "Recall": rc[i], "F1-Score": f1[i],
             "Support": int(sup[i]), "Percentage": sup[i] / sup.sum()} for i in range(len(LABELS))]
    for avg in ("macro", "weighted"):
        a = precision_recall_fscore_support(y, p, average=avg, zero_division=0)
        rows.append({"Sentiment Class": f"{avg.title()} Average", "Precision": a[0], "Recall": a[1],
                     "F1-Score": a[2], "Support": int(sup.sum()), "Percentage": 1.0})
    df = pd.DataFrame(rows)
    for c in ("Precision", "Recall", "F1-Score", "Percentage"):
        df[c] = df[c].map(lambda v: f"{100 * v:.1f}%")
    return df


def table3(y, p):
    cm = confusion_matrix(y, p, labels=range(len(LABELS)), normalize="true")
    return pd.DataFrame(cm.round(3), index=[f"Actual {l}" for l in LABELS], columns=[f"Pred {l}" for l in LABELS])


def comparison_plots(comp: pd.DataFrame, out: Path):
    """Figures 2-5: one bar chart per metric across models."""
    for metric, title in [("accuracy", "Accuracy"), ("macro_f1", "Macro F1-Score"),
                          ("macro_precision", "Macro Precision"), ("macro_recall", "Macro Recall")]:
        fig, ax = plt.subplots(figsize=(8, 4))
        vals = comp[metric] * 100
        colors = ["#2a6fdb" if m == "roberta_xgboost_ensemble" else "#9aa5b1" for m in comp.index]
        ax.barh(comp.index, vals, color=colors)
        for i, v in enumerate(vals):
            ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
        ax.set_xlim(0, 100); ax.set_xlabel(f"{title} (%)"); ax.set_title(f"{title} Comparison Across Models")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(out / f"compare_{metric}.png", dpi=150); plt.close(fig)


def write_report(out: Path, y, p_ens, comp: pd.DataFrame, per_fold: list[dict], extra: dict):
    out.mkdir(parents=True, exist_ok=True)
    t1, t2, t3 = table1(y, p_ens), table2(y, p_ens), table3(y, p_ens)
    t1.to_csv(out / "table1_overall.csv", index=False)
    t2.to_csv(out / "table2_per_class.csv", index=False)
    t3.to_csv(out / "table3_confusion_normalized.csv")
    comp.to_csv(out / "table4_model_comparison.csv")
    pd.DataFrame(per_fold).to_csv(out / "per_fold_metrics.csv", index=False)
    comparison_plots(comp, out)
    pct = comp.map(lambda v: f"{100 * v:.1f}%")
    md = ["# Results", "", f"Dataset: {extra.get('dataset')}  ", f"Samples: {len(y)}  ",
          f"Folds: {extra.get('n_folds')} (stratified)  ", "",
          "## Table 1 – overall (pooled out-of-fold predictions, 95% bootstrap CI)", t1.to_markdown(index=False), "",
          "## Table 2 – per class", t2.to_markdown(index=False), "",
          "## Table 3 – normalised confusion matrix", t3.to_markdown(), "",
          "## Table 4 – model comparison", pct.to_markdown(), "",
          "## Per fold", pd.DataFrame(per_fold).round(4).to_markdown(index=False), ""]
    (out / "RESULTS.md").write_text("\n".join(md))
    (out / "summary.json").write_text(json.dumps({"ensemble": core_metrics(y, p_ens), **extra}, indent=2, default=str))
    return "\n".join(md)

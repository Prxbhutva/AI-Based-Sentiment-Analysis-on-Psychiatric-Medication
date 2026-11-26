"""Ensemble mechanism (paper, Section 3, paragraph 4).

Two layers, both fitted on a validation slice the base models never trained on:

1. **Meta-learner** – a multinomial logistic regression whose inputs are the raw
   class probabilities of RoBERTa and XGBoost, each model's confidence
   (max probability) and agreement measures (same arg-max, L1 distance between
   the two distributions).

2. **Confidence-weighted voting** – the final distribution is

       p = w_r * g(c_r) * p_roberta + w_x * g(c_x) * p_xgb + w_m * p_meta
       g(c) = 1 + beta * [c >= tau]        (high-confidence predictions weigh more)

   (w_r, w_x, w_m, beta, tau) are found with Bayesian optimisation (Optuna TPE),
   maximising the mean of accuracy, macro-F1, macro-precision and macro-recall.
   The meta-learner's probabilities used during the search are out-of-fold, so the
   search does not reward an over-fitted meta-learner.
"""
from __future__ import annotations

import numpy as np
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

optuna.logging.set_verbosity(optuna.logging.WARNING)


def meta_features(p_r: np.ndarray, p_x: np.ndarray) -> np.ndarray:
    c_r, c_x = p_r.max(1, keepdims=True), p_x.max(1, keepdims=True)
    agree = (p_r.argmax(1) == p_x.argmax(1)).astype(float)[:, None]
    l1 = np.abs(p_r - p_x).sum(1, keepdims=True)
    return np.hstack([p_r, p_x, c_r, c_x, agree, l1, p_r * p_x])


def objective_score(y, pred):
    return np.mean([accuracy_score(y, pred),
                    f1_score(y, pred, average="macro", zero_division=0),
                    precision_score(y, pred, average="macro", zero_division=0),
                    recall_score(y, pred, average="macro", zero_division=0)])


class ConfidenceWeightedEnsemble:
    def __init__(self, n_trials=60, high_conf_threshold=0.85, seed=42, mode="weighted"):
        """mode="weighted": meta-learner + Bayesian-optimised confidence-weighted voting (default).
        mode="stacking": plain stacking, the logistic-regression meta-learner alone decides."""
        assert mode in ("weighted", "stacking")
        self.n_trials, self.seed, self.mode = n_trials, seed, mode
        self.params = {"w_r": 1.0, "w_x": 1.0, "w_m": 1.0, "beta": 0.5, "tau": high_conf_threshold}
        self.meta = LogisticRegression(max_iter=2000, C=1.0)

    @staticmethod
    def _combine(p_r, p_x, p_m, w_r, w_x, w_m, beta, tau):
        g_r = 1 + beta * (p_r.max(1, keepdims=True) >= tau)
        g_x = 1 + beta * (p_x.max(1, keepdims=True) >= tau)
        p = w_r * g_r * p_r + w_x * g_x * p_x + w_m * p_m
        return p / p.sum(1, keepdims=True)

    def fit(self, p_r, p_x, y):
        F = meta_features(p_r, p_x)
        if self.mode == "stacking":
            self.meta.fit(F, y)
            self.params = {"w_r": 0.0, "w_x": 0.0, "w_m": 1.0, "beta": 0.0, "tau": 1.0}
            return self
        n_splits = int(min(5, np.bincount(y).min()))
        if n_splits >= 2:
            cv = StratifiedKFold(n_splits, shuffle=True, random_state=self.seed)
            p_m_oof = cross_val_predict(self.meta, F, y, cv=cv, method="predict_proba")
        else:
            p_m_oof = np.full_like(p_r, 1 / p_r.shape[1])
        self.meta.fit(F, y)

        def obj(trial):
            prm = {"w_r": trial.suggest_float("w_r", 0.0, 1.0),
                   "w_x": trial.suggest_float("w_x", 0.0, 1.0),
                   "w_m": trial.suggest_float("w_m", 0.0, 1.0),
                   "beta": trial.suggest_float("beta", 0.0, 2.0),
                   "tau": trial.suggest_float("tau", 0.5, 0.99)}
            if prm["w_r"] + prm["w_x"] + prm["w_m"] < 1e-6:
                return 0.0
            return objective_score(y, self._combine(p_r, p_x, p_m_oof, **prm).argmax(1))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed))
        study.enqueue_trial(self.params)                       # start from equal weights
        study.optimize(obj, n_trials=self.n_trials)
        self.params, self.best_val_score = study.best_params, study.best_value
        return self

    def predict_proba(self, p_r, p_x):
        p_m = self.meta.predict_proba(meta_features(p_r, p_x))
        return self._combine(p_r, p_x, p_m, **self.params)

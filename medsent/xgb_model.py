"""XGBoost component: 1000 trees, max depth 6, learning rate 0.1, early stopping on
validation log-loss, and balanced sample weights for class imbalance (paper, Section 3)."""
from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight


class XGBSentiment:
    def __init__(self, n_estimators=1000, max_depth=6, learning_rate=0.1, early_stopping_rounds=50,
                 subsample=0.9, colsample_bytree=0.8, seed=42, n_jobs=-1):
        self.clf = xgb.XGBClassifier(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
            subsample=subsample, colsample_bytree=colsample_bytree, objective="multi:softprob",
            eval_metric="mlogloss", early_stopping_rounds=early_stopping_rounds,
            tree_method="hist", random_state=seed, n_jobs=n_jobs,
        )

    def fit(self, X, y, X_val, y_val):
        self.clf.fit(X, y, sample_weight=compute_sample_weight("balanced", y),
                     eval_set=[(X_val, y_val)], sample_weight_eval_set=[compute_sample_weight("balanced", y_val)],
                     verbose=False)
        return self

    def predict_proba(self, X):
        return self.clf.predict_proba(X)

    @property
    def best_iteration(self):
        return getattr(self.clf, "best_iteration", None)

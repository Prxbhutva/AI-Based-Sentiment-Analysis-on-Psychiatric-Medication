"""Baselines from Table 4 of the paper, re-implemented so they run on the same folds.

  naive_bayes          TF-IDF + Multinomial Naive Bayes                     (Putri et al. [1])
  vader_bilstm         BiLSTM over word tokens, VADER scores concatenated   (Subathra & Meenakshisundaram [3])
  tfidf                TF-IDF + logistic regression                         (Nema et al. [2])
  nb_svm_lr            soft-voting ensemble of NB, linear SVM and LR        (Dave & Shah [4], Kaushik & Sharma [9])
  rf_ada_lr_et         soft-voting ensemble of RF, AdaBoost, LR, ExtraTrees (Tawde & Dias [10])
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def _tfidf(ngram=(1, 2)):
    return TfidfVectorizer(ngram_range=ngram, stop_words="english", min_df=1, max_features=30000, sublinear_tf=True)


def sklearn_baselines(seed=42):
    return {
        "naive_bayes": make_pipeline(_tfidf((1, 1)), MultinomialNB()),
        "tfidf": make_pipeline(_tfidf(), LogisticRegression(max_iter=2000)),
        "nb_svm_lr": make_pipeline(_tfidf(), VotingClassifier([
            ("nb", MultinomialNB()),
            ("svm", CalibratedClassifierCV(LinearSVC(), cv=3)),
            ("lr", LogisticRegression(max_iter=2000))], voting="soft")),
        "rf_ada_lr_et": make_pipeline(_tfidf(), VotingClassifier([
            ("rf", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)),
            ("ada", AdaBoostClassifier(n_estimators=200, random_state=seed)),
            ("lr", LogisticRegression(max_iter=2000)),
            ("et", ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=seed))], voting="soft")),
    }


# ---------------------------------------------------------------- VADER + BiLSTM
_tok = re.compile(r"[a-z']+|[!?]")
_vader = SentimentIntensityAnalyzer()


class _BiLSTM(torch.nn.Module):
    def __init__(self, vocab, emb=128, hid=128, n_cls=3):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, emb, padding_idx=0)
        self.lstm = torch.nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.out = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(2 * hid + 4, n_cls))

    def forward(self, ids, vader):
        h, _ = self.lstm(self.emb(ids))
        mask = (ids != 0).unsqueeze(-1).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.out(torch.cat([pooled, vader], 1))


class VaderBiLSTM:
    def __init__(self, max_len=200, epochs=4, batch_size=64, seed=42):
        self.max_len, self.epochs, self.bs, self.seed = max_len, epochs, batch_size, seed

    def _ids(self, texts):
        arr = np.zeros((len(texts), self.max_len), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [self.vocab.get(w, 1) for w in _tok.findall(t.lower())][: self.max_len]
            arr[i, : len(ids)] = ids
        return torch.tensor(arr)

    @staticmethod
    def _vader(texts):
        return torch.tensor([[d["neg"], d["neu"], d["pos"], d["compound"]]
                             for d in map(_vader.polarity_scores, texts)], dtype=torch.float32)

    def fit(self, texts, y):
        torch.manual_seed(self.seed)
        cnt = Counter(w for t in texts for w in _tok.findall(t.lower()))
        self.vocab = {w: i + 2 for i, (w, c) in enumerate(cnt.most_common(30000)) if c >= 2}
        self.net = _BiLSTM(len(self.vocab) + 2)
        X, V, Y = self._ids(texts), self._vader(texts), torch.tensor(np.asarray(y))
        opt = torch.optim.Adam(self.net.parameters(), lr=2e-3)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(Y))
            for s in range(0, len(Y), self.bs):
                b = perm[s:s + self.bs]
                loss = torch.nn.functional.cross_entropy(self.net(X[b], V[b]), Y[b])
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def predict(self, texts):
        self.net.eval()
        return self.net(self._ids(texts), self._vader(texts)).argmax(1).numpy()


def run_baselines(train_texts, y_train, test_texts, seed=42, include=None):
    preds = {}
    for name, model in sklearn_baselines(seed).items():
        if include and name not in include:
            continue
        preds[name] = model.fit(list(train_texts), y_train).predict(list(test_texts))
    if not include or "vader_bilstm" in include:
        preds["vader_bilstm"] = VaderBiLSTM(seed=seed).fit(list(train_texts), y_train).predict(list(test_texts))
    return preds

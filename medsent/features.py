"""Feature engineering for the XGBoost component (paper, Section 3, paragraph 4).

Feature groups
--------------
statistical : text length (chars, words, sentences), number of medication mentions,
              '!' and '?' frequency, upper-case ratio, emoji count  -> "emotional density"
lexical     : VADER (neg/neu/pos/compound), TextBlob polarity + subjectivity,
              domain positive / negative cue counts (with simple negation handling)
n-gram      : TF-IDF over uni-, bi- and tri-grams with English stop-word removal
semantic    : 768-d RoBERTa embeddings compressed with PCA to the top 100 components
metadata    : medication-category indicators (antidepressant, antipsychotic, mood stabilizer,
              anxiolytic, stimulant), temporal indicators (year, month, days since first review)
              and user-engagement (log usefulCount) when those columns exist
"""
from __future__ import annotations

import re

import emoji
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .lexicons import DOMAIN_NEGATIVE, DOMAIN_POSITIVE, MEDICATION_CATEGORY, MEDICATION_SYNONYMS, NEGATIONS

_CATEGORIES = sorted(set(MEDICATION_CATEGORY.values()))
_MED_NAMES = set(MEDICATION_CATEGORY) | set(MEDICATION_SYNONYMS)
_MED_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, _MED_NAMES), key=len, reverse=True)) + r")\b", re.I)
_vader = SentimentIntensityAnalyzer()


def _cue_count(text: str, cues: set[str]) -> tuple[int, int]:
    """Return (# cues, # negated cues) – a cue preceded within 3 tokens by a negation is 'negated'."""
    low = text.lower()
    hits = negated = 0
    for cue in cues:
        for m in re.finditer(r"\b" + re.escape(cue) + r"\b", low):
            hits += 1
            window = low[max(0, m.start() - 25):m.start()].split()[-3:]
            if any(w in NEGATIONS or w.endswith("n't") for w in window):
                negated += 1
    return hits, negated


def handcrafted_features(df: pd.DataFrame) -> pd.DataFrame:
    raw, clean = df["raw_text"], df["text"]
    out = pd.DataFrame(index=df.index)
    # statistical
    out["n_chars"] = raw.str.len()
    out["n_words"] = clean.str.split().str.len()
    out["n_sents"] = raw.str.count(r"[.!?]+") + 1
    out["n_exclaim"] = raw.str.count("!")
    out["n_question"] = raw.str.count(r"\?")
    out["exclaim_rate"] = out["n_exclaim"] / out["n_words"].clip(lower=1)
    out["upper_ratio"] = raw.map(lambda t: sum(c.isupper() for c in t) / max(1, sum(c.isalpha() for c in t)))
    out["n_emoji"] = raw.map(emoji.emoji_count)
    meds = raw.map(lambda t: [MEDICATION_SYNONYMS.get(m.lower(), m.lower()) for m in _MED_RE.findall(t)])
    out["n_med_mentions"] = meds.str.len()
    # lexical
    vs = raw.map(_vader.polarity_scores)
    for k in ("neg", "neu", "pos", "compound"):
        out[f"vader_{k}"] = vs.map(lambda d: d[k])
    tb = clean.map(lambda t: TextBlob(t).sentiment)
    out["tb_polarity"] = tb.map(lambda s: s.polarity)
    out["tb_subjectivity"] = tb.map(lambda s: s.subjectivity)
    pos = clean.map(lambda t: _cue_count(t, DOMAIN_POSITIVE))
    neg = clean.map(lambda t: _cue_count(t, DOMAIN_NEGATIVE))
    out["dom_pos"] = pos.map(lambda x: x[0] - x[1]) + neg.map(lambda x: x[1])
    out["dom_neg"] = neg.map(lambda x: x[0] - x[1]) + pos.map(lambda x: x[1])
    out["dom_balance"] = out["dom_pos"] - out["dom_neg"]
    # medication category indicators (from drugName column if present, else from mentions)
    drug_col = df["drugName"].str.lower() if "drugName" in df.columns else pd.Series([""] * len(df), index=df.index)
    for cat in _CATEGORIES:
        out[f"cat_{cat}"] = [
            int(any(MEDICATION_CATEGORY.get(MEDICATION_SYNONYMS.get(m, m)) == cat for m in ms + [d.strip()]))
            for ms, d in zip(meds, drug_col)
        ]
    # temporal + engagement
    if "date" in df.columns and df["date"].notna().any():
        d = pd.to_datetime(df["date"], errors="coerce")
        out["year"] = d.dt.year.fillna(d.dt.year.median())
        out["month"] = d.dt.month.fillna(6)
    if "usefulCount" in df.columns:
        out["log_useful"] = np.log1p(df["usefulCount"].fillna(0).clip(lower=0))
    return out.astype(float)


class FeatureBuilder:
    """Fits TF-IDF, scaler and PCA on the training fold only, then transforms any split."""

    def __init__(self, tfidf_max_features=20000, ngram_range=(1, 3), pca_components=100, seed=42):
        self.tfidf = TfidfVectorizer(max_features=tfidf_max_features, ngram_range=tuple(ngram_range),
                                     stop_words="english", min_df=2, sublinear_tf=True)
        self.scaler = StandardScaler()
        self.pca_components = pca_components
        self.seed = seed
        self.pca: PCA | None = None
        self.hand_cols: list[str] = []

    def _pca_fit(self, emb):
        k = min(self.pca_components, emb.shape[0] - 1, emb.shape[1])
        self.pca = PCA(n_components=k, random_state=self.seed).fit(emb)

    def fit_transform(self, df, embeddings):
        hand = handcrafted_features(df)
        self.hand_cols = list(hand.columns)
        try:
            tf = self.tfidf.fit_transform(df["text"])
        except ValueError:                                   # min_df too high for a tiny fold
            self.tfidf.set_params(min_df=1)
            tf = self.tfidf.fit_transform(df["text"])
        h = self.scaler.fit_transform(hand.values)
        self._pca_fit(embeddings)
        return self._stack(h, tf, self.pca.transform(embeddings))

    def transform(self, df, embeddings):
        hand = handcrafted_features(df).reindex(columns=self.hand_cols, fill_value=0.0)
        return self._stack(self.scaler.transform(hand.values), self.tfidf.transform(df["text"]),
                           self.pca.transform(embeddings))

    @staticmethod
    def _stack(hand, tfidf, pca):
        return sparse.hstack([sparse.csr_matrix(hand), tfidf, sparse.csr_matrix(pca)]).tocsr()

    @property
    def feature_names(self):
        return (self.hand_cols + [f"tfidf:{t}" for t in self.tfidf.get_feature_names_out()]
                + [f"pca_{i}" for i in range(self.pca.n_components_)])

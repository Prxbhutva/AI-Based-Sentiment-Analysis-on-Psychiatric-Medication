"""Preprocessing pipeline (paper, Section 3, paragraph 2).

Steps, in the order the paper lists them:
  1. text normalisation (HTML entities, unicode, whitespace, elongations)
  2. standardisation of URLs, @mentions and #hashtags into placeholder tokens
  3. removal of context-irrelevant text (boilerplate, empty / too-short reviews)
  4. medication-name standardisation through a pharmaceutical dictionary
  5. emoji handling: emojis -> textual equivalents so their sentiment is kept
  6. segmentation of long texts
  7. redundancy checks (exact and near-duplicate removal)
"""
from __future__ import annotations

import html
import re
import unicodedata

import emoji
import pandas as pd

from .lexicons import MEDICATION_SYNONYMS

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_ELONGATED = re.compile(r"(\w)\1{3,}")          # "sooooo" -> "soo"
_WS = re.compile(r"\s+")
_BOILERPLATE = re.compile(r"\b(edit:|update:|sorry for (my )?(bad )?english)\b", re.I)

# word-boundary regex for every synonym -> canonical generic name
_MED_PATTERNS = [
    (re.compile(r"\b" + re.escape(syn) + r"\b", re.I), canon)
    for syn, canon in sorted(MEDICATION_SYNONYMS.items(), key=lambda kv: -len(kv[0]))
]


def normalize(text: str) -> str:
    text = html.unescape(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("&#039;", "'").strip('"').strip()
    text = _ELONGATED.sub(r"\1\1", text)
    return _WS.sub(" ", text).strip()


def standardize_social(text: str) -> str:
    text = _URL.sub(" <url> ", text)
    text = _MENTION.sub(" <user> ", text)
    text = _HASHTAG.sub(lambda m: " " + m.group(1) + " ", text)   # keep hashtag word, drop '#'
    return _WS.sub(" ", text).strip()


def remove_irrelevant(text: str) -> str:
    return _WS.sub(" ", _BOILERPLATE.sub(" ", text)).strip()


def standardize_medications(text: str) -> str:
    for pat, canon in _MED_PATTERNS:
        text = pat.sub(canon, text)
    return text


def demojize(text: str) -> str:
    text = emoji.demojize(text, delimiters=(" ", " "))
    return _WS.sub(" ", text.replace("_", " ")).strip()


def segment(text: str, max_words: int = 200) -> list[str]:
    """Split a long review into sentence-aligned chunks of <= max_words words."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    sents = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s]).split()) > max_words:
            chunks.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def clean_text(text: str) -> str:
    text = normalize(text)
    text = standardize_social(text)
    text = remove_irrelevant(text)
    text = standardize_medications(text)
    text = demojize(text)
    return text


def preprocess_frame(df: pd.DataFrame, text_col: str = "review", min_words: int = 3,
                     max_segment_words: int = 200, explode_segments: bool = False) -> pd.DataFrame:
    """Apply the full pipeline to a DataFrame.

    `raw_text` keeps the original string (some features, e.g. '!' counts and
    VADER, work better on it); `text` is the cleaned version.
    """
    df = df.copy()
    df["raw_text"] = df[text_col].astype(str).map(normalize)
    df["text"] = df[text_col].astype(str).map(clean_text)
    df = df[df["text"].str.split().str.len() >= min_words]

    # redundancy check: exact duplicates and near duplicates (case/punct-insensitive)
    key = df["text"].str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True)
    df = df.loc[~key.duplicated()].reset_index(drop=True)

    if explode_segments:
        df["text"] = df["text"].map(lambda t: segment(t, max_segment_words))
        df = df.explode("text").reset_index(drop=True)
    else:
        # RoBERTa truncates anyway; keep the first `max_segment_words`-word segments joined
        df["segments"] = df["text"].map(lambda t: len(segment(t, max_segment_words)))
    return df

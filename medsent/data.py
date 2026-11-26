"""Dataset loading and labelling.

The paper does not publish its corpus, so this repo uses the public
**Drugs.com drug review dataset** (Gräßer et al., 2018; UCI ML Repository #462),
filtered to psychiatric conditions. Star ratings (1-10) are mapped to the
paper's three sentiment classes:

    rating 1-4  -> negative
    rating 5-6  -> neutral
    rating 7-10 -> positive

Any CSV with a text column and either a `label` column (positive / negative /
neutral) or a `rating` column can be used instead (see README).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

LABELS = ["positive", "negative", "neutral"]          # order used in the paper's tables
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

PSYCH_CONDITION_PATTERN = re.compile(
    r"depress|anxiety|panic|bipolar|schizo|psychos|obsessive|ocd|ptsd|post traumatic|"
    r"adhd|attention deficit|insomnia|social phobia|agoraphobia|borderline|mania|"
    r"premenstrual dysphoric|dysthymia|generalized anxiety|smoking cessation|seasonal affective",
    re.I,
)


def rating_to_label(r: float) -> str:
    if r <= 4:
        return "negative"
    if r <= 6:
        return "neutral"
    return "positive"


def load_drugscom(paths: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(p, sep="\t", quoting=0) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={df.columns[0]: "id"}) if df.columns[0].startswith("Unnamed") else df
    df = df.dropna(subset=["review", "condition"])
    df = df[df["condition"].str.contains(PSYCH_CONDITION_PATTERN)]
    df = df[~df["condition"].str.contains("users found this comment helpful", case=False)]
    df["label"] = df["rating"].map(rating_to_label)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.reset_index(drop=True)


def load_csv(path: str, text_col: str = "review", label_col: str = "label") -> pd.DataFrame:
    df = pd.read_csv(path)
    if label_col not in df.columns and "rating" in df.columns:
        df[label_col] = df["rating"].map(rating_to_label)
    df = df.dropna(subset=[text_col, label_col])
    df[label_col] = df[label_col].str.lower().str.strip()
    df = df[df[label_col].isin(LABELS)]
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if text_col != "review":
        df = df.rename(columns={text_col: "review"})
    if label_col != "label":
        df = df.rename(columns={label_col: "label"})
    return df.reset_index(drop=True)


def encode_labels(labels: pd.Series) -> np.ndarray:
    return labels.map(LABEL2ID).to_numpy()


# --------------------------------------------------------------------------- #
# Synthetic sample data (ONLY for smoke-testing the pipeline offline).
# These are template-generated sentences, not real patient reviews.
# --------------------------------------------------------------------------- #
_POS = ["{d} has been a life saver for my {c}.", "After 6 weeks on {d} the fog lifted and I feel like myself again!",
        "{d} works great, minimal side effects and I sleep better.", "Highly recommend {d}, my {c} improved a lot :)",
        "I was skeptical but {d} helped me feel calm and stable 😊"]
_NEG = ["{d} made my {c} worse and I gained weight.", "Terrible experience with {d}, constant nausea and insomnia.",
        "I felt like a zombie on {d}, emotionally numb. Stopped taking it.",
        "{d} gave me brain zaps and panic attacks!! Awful 😡", "Did not work for my {c} at all, horrible headaches."]
_NEU = ["Started {d} for {c} two weeks ago, too early to tell.", "{d} is okay, some days are better than others.",
        "Mild improvement on {d} but some tiredness, not sure yet.", "My doctor switched me to {d}. Some side effects, some benefit.",
        "{d} is fine I guess, nothing dramatic either way."]
_DRUGS = ["Zoloft", "Lexapro", "Wellbutrin", "Abilify", "Seroquel", "Lamictal", "lithium", "Prozac", "Cymbalta", "Xanax"]
_CONDS = ["depression", "anxiety", "bipolar disorder", "panic disorder", "insomnia"]


def make_sample_data(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        lab = rng.choice(LABELS, p=[0.35, 0.42, 0.23])        # class mix of the paper's Table 2
        tmpl = {"positive": _POS, "negative": _NEG, "neutral": _NEU}[lab]
        # mix in a sentence from another class 15 % of the time so the task is not trivial
        parts = [rng.choice(tmpl)]
        if rng.random() < 0.15:
            parts.append(rng.choice(_POS + _NEG + _NEU))
        d, c = rng.choice(_DRUGS), rng.choice(_CONDS)
        text = " ".join(p.format(d=d, c=c) for p in parts) + f" (review {i})"
        rows.append({"review": text, "label": lab, "drugName": d, "condition": c,
                     "date": pd.Timestamp("2015-01-01") + pd.Timedelta(days=int(rng.integers(0, 3000))),
                     "usefulCount": int(rng.poisson(10))})
    return pd.DataFrame(rows)

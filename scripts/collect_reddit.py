"""Collect Reddit posts and comments that mention psychiatric medications.

Uses Reddit's official API through PRAW, so you need your own (free) API app:
  1. https://www.reddit.com/prefs/apps  ->  "create another app"  ->  type "script"
  2. export REDDIT_CLIENT_ID=...  REDDIT_CLIENT_SECRET=...  REDDIT_USER_AGENT="med-sentiment research by u/<you>"

    pip install praw
    python scripts/collect_reddit.py --limit 300 --out data/raw/reddit_psych.csv

Reddit posts carry no star rating, so the output has no `label` column. Label it with
  * manual annotation (add a `label` column: positive / negative / neutral), or
  * pseudo-labels from a model trained on Drugs.com:
        python scripts/predict.py --load models/final --input data/raw/reddit_psych.csv \
               --output data/raw/reddit_pseudo.csv --min-confidence 0.9
    and spot-check a sample by hand before training on it.

Usernames are not stored, only a SHA-256 hash of the post id. Follow Reddit's API terms
(rate limits, no redistribution of raw content) and your institution's ethics rules.
"""
import argparse
import hashlib
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsent.lexicons import MEDICATION_CATEGORY, MEDICATION_SYNONYMS  # noqa: E402

SUBREDDITS = ["antidepressants", "depression", "Anxiety", "bipolar", "BipolarReddit", "ADHD", "OCD",
              "ptsd", "schizophrenia", "SSRIs", "Effexor", "lexapro", "zoloft", "Wellbutrin", "lamictal",
              "Seroquel", "lithium", "mentalhealth", "PanicAttack", "insomnia"]
QUERIES = ["side effects", "experience", "review", "weeks on", "started taking", "stopped taking", "worked for me"]
_MED_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, set(MEDICATION_CATEGORY) | set(MEDICATION_SYNONYMS)),
                                               key=len, reverse=True)) + r")\b", re.I)


def first_med(text):
    m = _MED_RE.search(text)
    return MEDICATION_SYNONYMS.get(m.group(1).lower(), m.group(1).lower()) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subreddits", nargs="*", default=SUBREDDITS)
    ap.add_argument("--limit", type=int, default=200, help="posts per subreddit per query")
    ap.add_argument("--comments", type=int, default=20, help="top-level comments kept per post")
    ap.add_argument("--min-words", type=int, default=15)
    ap.add_argument("--out", default="data/raw/reddit_psych.csv")
    a = ap.parse_args()

    import praw
    reddit = praw.Reddit(client_id=os.environ["REDDIT_CLIENT_ID"], client_secret=os.environ["REDDIT_CLIENT_SECRET"],
                         user_agent=os.environ.get("REDDIT_USER_AGENT", "psych-med-sentiment research script"))
    rows, seen = [], set()

    def keep(uid, text, sub, created, score, kind):
        text = (text or "").strip()
        if uid in seen or text in ("[deleted]", "[removed]") or len(text.split()) < a.min_words:
            return
        med = first_med(text)
        if not med:
            return
        seen.add(uid)
        rows.append({"id": hashlib.sha256(uid.encode()).hexdigest()[:16], "review": text, "drugName": med,
                     "condition": sub, "date": datetime.fromtimestamp(created, timezone.utc).date().isoformat(),
                     "usefulCount": max(0, int(score)), "source": f"reddit:{kind}"})

    for sub in a.subreddits:
        for q in QUERIES:
            try:
                for post in reddit.subreddit(sub).search(q, limit=a.limit, sort="relevance", time_filter="all"):
                    keep(post.id, f"{post.title}. {post.selftext}", sub, post.created_utc, post.score, "post")
                    post.comments.replace_more(limit=0)
                    for c in post.comments[: a.comments]:
                        keep(c.id, c.body, sub, c.created_utc, c.score, "comment")
            except Exception as e:                      # private / banned subreddit, rate limit, ...
                print(f"  skip r/{sub} '{q}': {e}")
                time.sleep(2)
        print(f"r/{sub}: {len(rows)} texts so far")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"wrote {len(rows)} texts to {a.out}")


if __name__ == "__main__":
    main()

"""Download the Drugs.com review dataset (UCI #462) and keep psychiatric-medication reviews.

    python scripts/prepare_data.py                 # downloads into data/raw/
    python scripts/prepare_data.py --tsv a.tsv b.tsv   # use already-downloaded files

Writes data/raw/drugs_psych.csv with columns:
    review, label, rating, drugName, condition, date, usefulCount
"""
import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsent.data import LABELS, load_drugscom  # noqa: E402

UCI_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip",
    "https://archive.ics.uci.edu/static/public/462/drug+review+dataset+drugs+com.zip",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", nargs="*", help="drugsComTrain_raw.tsv / drugsComTest_raw.tsv")
    ap.add_argument("--out", default="data/raw/drugs_psych.csv")
    a = ap.parse_args()
    raw = Path("data/raw"); raw.mkdir(parents=True, exist_ok=True)
    paths = a.tsv
    if not paths:
        for url in UCI_URLS:
            try:
                print(f"downloading {url} ...")
                with urllib.request.urlopen(url) as r:
                    zipfile.ZipFile(io.BytesIO(r.read())).extractall(raw)
                break
            except Exception as e:                      # try the next mirror
                print(f"  failed: {e}")
        else:
            sys.exit("download failed; fetch drugsCom_raw.zip manually and pass --tsv")
        paths = sorted(str(p) for p in raw.rglob("drugsCom*_raw.tsv"))
    df = load_drugscom(paths)
    cols = ["review", "label", "rating", "drugName", "condition", "date", "usefulCount"]
    df[cols].to_csv(a.out, index=False)
    print(f"wrote {len(df)} psychiatric reviews to {a.out}")
    print(df["label"].value_counts().reindex(LABELS).to_string())
    print("top conditions:\n" + df["condition"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()

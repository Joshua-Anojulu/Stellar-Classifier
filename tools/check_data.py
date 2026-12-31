"""
check_data.py
-------------
Says whether the CSV in data/ is the file every number in this repo was
measured on, before you spend eighteen minutes finding out it was not.

The catalogue cannot be committed here, so a stranger has to fetch their own
copy. This checks the copy they got: the columns, the row count, the class
counts, and the MD5 of the exact file I used.

Run from the repo root:
    python tools/check_data.py
"""

import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_loader import (  # noqa: E402  (path has to be set first)
    DEFAULT_DATA_PATH,
    PHOTOMETRIC_FEATURES,
    TARGET,
)

# The file this repo's numbers come from: the Kaggle "Stellar Classification
# Dataset SDSS17" CSV, unchanged.
EXPECTED_MD5 = "92a559f93cda6ddcd893ffb977a2ee6d"
EXPECTED_BYTES = 16_655_862
EXPECTED_ROWS = 100_000
EXPECTED_CLASS_COUNTS = {"GALAXY": 59445, "STAR": 21594, "QSO": 18961}

NEEDED_COLUMNS = PHOTOMETRIC_FEATURES + ["redshift", TARGET]


def md5_of(path, chunk=1 << 20):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def check(path=DEFAULT_DATA_PATH):
    """Print what is right and what is wrong. Return True if the file is the
    exact one the published numbers come from."""
    path = Path(path)
    if not path.exists():
        print(f"missing   {path}")
        print("          See README.md > The data for where to get it.")
        return False

    size = path.stat().st_size
    print(f"found     {path} ({size / 1e6:.1f} MB)")

    digest = md5_of(path)
    exact = digest == EXPECTED_MD5
    print(f"{'ok       ' if exact else 'different'} md5 {digest}")
    if not exact:
        print(f"          expected {EXPECTED_MD5} ({EXPECTED_BYTES} bytes)")

    df = pd.read_csv(path)
    missing = [c for c in NEEDED_COLUMNS if c not in df.columns]
    if missing:
        print(f"MISSING   column(s) {missing}: the experiments cannot run")
        return False
    print(f"ok        all {len(NEEDED_COLUMNS)} needed columns are there")

    print(f"{'ok       ' if len(df) == EXPECTED_ROWS else 'different'} "
          f"{len(df)} rows (expected {EXPECTED_ROWS})")

    counts = df[TARGET].value_counts().to_dict()
    same_counts = counts == EXPECTED_CLASS_COUNTS
    print(f"{'ok       ' if same_counts else 'different'} class counts {counts}")
    if not same_counts:
        print(f"          expected {EXPECTED_CLASS_COUNTS}")

    if exact:
        print("\nThis is the file every number in the README and findings.md "
              "was measured on.")
    else:
        print("\nThis is not byte-for-byte the file I used. The experiments "
              "will still run if the\ncolumns are there, but your numbers will "
              "not match mine to four decimals.")
    return exact


if __name__ == "__main__":
    sys.exit(0 if check() else 1)

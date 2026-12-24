"""Download the IIT Bombay English–Hindi corpus (CC BY-NC 4.0) into data/iitb/ as JSONL.

Usage:
    pip install -e ".[data]"
    python scripts/download_data.py                 # test split (2,507 pairs, ~0.5 MB)
    python scripts/download_data.py --split train   # ~190 MB, only needed for training

The data is gitignored and never committed.
"""

from __future__ import annotations

import argparse
import logging

from hindimt.data import DATA_DIR, IITB_FILES, download_iitb, load_pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=list(IITB_FILES), default="test")
    parser.add_argument("--out-dir", default=str(DATA_DIR / "iitb"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    path = download_iitb(args.split, args.out_dir)
    print(f"{len(load_pairs(path))} pairs in {path}")


if __name__ == "__main__":
    main()

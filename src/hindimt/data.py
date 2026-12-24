"""Parallel test data: download the IIT Bombay English–Hindi corpus, load it, sample it.

Data is stored as JSONL (one ``{"id", "en", "hi"}`` object per line) under ``data/``, which is
gitignored: the corpus is licensed CC BY-NC 4.0 and is never committed. Only the download
needs ``pyarrow`` (the ``data`` extra); loading and sampling use the standard library.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import tempfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

DATA_DIR = Path("data")

# Pinned dataset revision and the SHA-256 of each file (the Git LFS object ids), so a download
# always yields the same data or fails loudly.
IITB_REPO = "cfilt/iitb-english-hindi"
IITB_REVISION = "321516f50bdcc1214fa75164c545478976ed84bd"
IITB_FILES = {
    "test": (
        "data/test-00000-of-00001.parquet",
        "8a08370197a8ef3e52b4e1542024c9e545f78388873e93113284ceb5358165f0",
    ),
    "validation": (
        "data/validation-00000-of-00001.parquet",
        "292bc0f79244888b4dcda40b4fb57cf5955923dd6fa3f397765f141911241b65",
    ),
    "train": (
        "data/train-00000-of-00001.parquet",
        "39f6095040a8b3a202b9f13c8a95183e00177621c06923b0a3941bfeef0905ae",
    ),
}
DATASETS = {"iitb-test": DATA_DIR / "iitb" / "test.jsonl"}


@dataclass(frozen=True)
class Pair:
    id: str
    en: str
    hi: str


def dataset_path(name_or_path: str | Path) -> Path:
    """Resolve a dataset name such as ``iitb-test`` to its JSONL file; paths pass through."""
    return DATASETS.get(str(name_or_path), Path(name_or_path))


def load_pairs(path: str | Path) -> list[Pair]:
    path = dataset_path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download it first: python scripts/download_data.py"
        )
    pairs = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                record = json.loads(line)
                pairs.append(Pair(str(record["id"]), record["en"], record["hi"]))
    return pairs


def write_pairs(pairs: Sequence[Pair], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for pair in pairs:
            record = {"id": pair.id, "en": pair.en, "hi": pair.hi}
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def sample_pairs(pairs: Sequence[Pair], limit: int | None, seed: int = 42) -> list[Pair]:
    """A seeded random subset of ``limit`` pairs, kept in corpus order (all pairs if None)."""
    if limit is None or limit >= len(pairs):
        return list(pairs)
    if limit < 1:
        raise ValueError("limit must be at least 1")
    chosen = sorted(random.Random(seed).sample(range(len(pairs)), limit))
    return [pairs[i] for i in chosen]


def fingerprint(pairs: Sequence[Pair]) -> str:
    """Hash of the exact sentences evaluated, stored in results so runs can be compared."""
    digest = hashlib.sha256()
    for pair in pairs:
        digest.update(f"{pair.id}\x00{pair.en}\x00{pair.hi}\x01".encode())
    return digest.hexdigest()[:16]


# --- download -------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iitb_pairs_from_parquet(path: Path, split: str) -> list[Pair]:
    """Read the dataset's parquet file (a ``translation`` column of ``{en, hi}`` structs).

    Rows where either side is empty after stripping whitespace are dropped; ids keep the
    original row number so they stay stable.
    """
    import pyarrow.parquet as pq  # optional dependency: pip install -e ".[data]"

    rows = pq.read_table(path, columns=["translation"]).column("translation").to_pylist()
    pairs = []
    for index, row in enumerate(rows, 1):
        en, hi = (row.get("en") or "").strip(), (row.get("hi") or "").strip()
        if en and hi:
            pairs.append(Pair(f"iitb-{split}-{index:07d}", en, hi))
    return pairs


def download_iitb(split: str = "test", out_dir: str | Path = DATA_DIR / "iitb") -> Path:
    """Download one split at the pinned revision, verify its checksum and write JSONL."""
    if split not in IITB_FILES:
        raise ValueError(f"unknown split {split!r} (choose from {', '.join(IITB_FILES)})")
    remote, expected_sha = IITB_FILES[split]
    url = f"https://huggingface.co/datasets/{IITB_REPO}/resolve/{IITB_REVISION}/{remote}"
    out = Path(out_dir) / f"{split}.jsonl"
    with tempfile.TemporaryDirectory() as tmp:
        parquet = Path(tmp) / "split.parquet"
        log.info("downloading %s", url)
        urllib.request.urlretrieve(url, parquet)  # fixed https URL at a pinned revision
        actual_sha = _sha256(parquet)
        if actual_sha != expected_sha:
            raise RuntimeError(f"checksum mismatch for {remote}: got {actual_sha}")
        pairs = iitb_pairs_from_parquet(parquet, split)
    write_pairs(pairs, out)
    log.info("wrote %d pairs to %s", len(pairs), out)
    return out

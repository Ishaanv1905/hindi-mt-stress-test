"""Clean the IITB training pairs for the scratch model and keep evaluation sentences out.

Each dropped pair is counted under the first rule it breaks, and the counts are saved with the
cleaned data. The overlap rule removes any training pair whose English or Hindi side matches
(after lower-casing and stripping punctuation) a sentence of the IITB test or validation set
or the English source of a stress case, so the model is never tested on what it trained on.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hindimt.data import Pair, load_pairs, write_pairs
from hindimt.text import WORD_CHARS, devanagari_share, normalize

MAX_WORDS = 80
MAX_LENGTH_RATIO = 3.0
MIN_HINDI_DEVANAGARI = 0.5
MAX_ENGLISH_DEVANAGARI = 0.1

_NOT_WORD = re.compile(rf"[^{WORD_CHARS}]+")


def overlap_key(text: str) -> str:
    """Lower-cased, normalised text with punctuation removed: equal keys = same sentence."""
    return " ".join(_NOT_WORD.sub(" ", normalize(text).lower()).split())


@dataclass(frozen=True)
class Rules:
    max_words: int = MAX_WORDS
    max_length_ratio: float = MAX_LENGTH_RATIO


def drop_reason(pair: Pair, rules: Rules = Rules()) -> str | None:
    """The first cleaning rule ``pair`` breaks, or None to keep it."""
    en, hi = pair.en.strip(), pair.hi.strip()
    if not en or not hi:
        return "empty"
    n_en, n_hi = len(en.split()), len(hi.split())
    if n_en > rules.max_words or n_hi > rules.max_words:
        return "too_long"
    if max(n_en, n_hi) / min(n_en, n_hi) > rules.max_length_ratio and max(n_en, n_hi) > 3:
        return "length_ratio"
    if devanagari_share(hi) < MIN_HINDI_DEVANAGARI:
        return "hindi_not_devanagari"
    if devanagari_share(en) > MAX_ENGLISH_DEVANAGARI:
        return "english_has_devanagari"
    if overlap_key(en) == overlap_key(hi):
        return "copied_source"
    return None


def clean_pairs(
    pairs: Iterable[Pair], held_out: Iterable[str] = (), rules: Rules = Rules()
) -> tuple[list[Pair], Counter[str]]:
    """Filter ``pairs``; drop exact duplicates and pairs whose either side is in ``held_out``."""
    held = {overlap_key(text) for text in held_out}
    held.discard("")
    seen: set[tuple[str, str]] = set()
    kept: list[Pair] = []
    counts: Counter[str] = Counter()
    for pair in pairs:
        counts["input"] += 1
        reason = drop_reason(pair, rules)
        if reason is None:
            en, hi = " ".join(pair.en.split()), " ".join(pair.hi.split())
            if overlap_key(en) in held or overlap_key(hi) in held:
                reason = "overlaps_evaluation"
            elif (en, hi) in seen:
                reason = "duplicate"
            else:
                seen.add((en, hi))
                kept.append(Pair(pair.id, en, hi))
        if reason:
            counts[f"dropped_{reason}"] += 1
    counts["kept"] = len(kept)
    return kept, counts


def held_out_sentences(eval_files: Sequence[Path], cases_dir: Path | None) -> list[str]:
    """Both sides of every evaluation pair, plus every stress-case source."""
    texts: list[str] = []
    for path in eval_files:
        for pair in load_pairs(path):
            texts += [pair.en, pair.hi]
    if cases_dir is not None:
        from hindimt.suite import load_cases

        texts += [case.source for case in load_cases([cases_dir])]
    return texts


def prepare(
    train: Path, out: Path, eval_files: Sequence[Path], cases_dir: Path | None
) -> dict[str, Any]:
    """Clean ``train`` into ``out`` (JSONL) and write the counts next to it."""
    held = held_out_sentences(eval_files, cases_dir)
    kept, counts = clean_pairs(load_pairs(train), held)
    write_pairs(kept, out)
    stats = {
        "source": str(train),
        "held_out_files": [str(p) for p in eval_files],
        "held_out_cases": str(cases_dir) if cases_dir else None,
        "held_out_sentences": len(held),
        "rules": {
            "max_words": MAX_WORDS,
            "max_length_ratio": MAX_LENGTH_RATIO,
            "min_hindi_devanagari": MIN_HINDI_DEVANAGARI,
            "max_english_devanagari": MAX_ENGLISH_DEVANAGARI,
        },
        "counts": dict(sorted(counts.items())),
    }
    stats_path = out.with_suffix(".stats.json")
    stats_path.write_bytes((json.dumps(stats, indent=2) + "\n").encode("utf-8"))
    return stats

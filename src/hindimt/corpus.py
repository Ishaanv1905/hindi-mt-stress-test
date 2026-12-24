"""Corpus evaluation: translate a parallel test set and score it against the references.

Results files keep the system outputs (not the references, which stay in the gitignored data
folder because of the corpus licence) plus a fingerprint of the exact sentences evaluated, so
``hindimt compare`` can pair two runs sentence by sentence and refuse mismatched ones.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hindimt.data import Pair, fingerprint, load_pairs
from hindimt.meta import run_metadata
from hindimt.metrics import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    bootstrap_ci,
    paired_bootstrap,
    signatures,
)
from hindimt.systems.base import Translator

log = logging.getLogger(__name__)


def translate_pairs(
    translator: Translator, pairs: Sequence[Pair], batch_size: int = 16
) -> list[str]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    outputs: list[str] = []
    for start in range(0, len(pairs), batch_size):
        batch = [pair.en for pair in pairs[start : start + batch_size]]
        translated = translator.translate(batch)
        if len(translated) != len(batch):
            raise RuntimeError(
                f"{translator.name} returned {len(translated)} outputs for {len(batch)} inputs"
            )
        outputs.extend(translated)
        log.info("%s: translated %d/%d sentences", translator.name, len(outputs), len(pairs))
    return outputs


def build_corpus_results(
    translator: Translator,
    pairs: Sequence[Pair],
    hyps: Sequence[str],
    *,
    dataset: str,
    limit: int | None,
    seed: int = DEFAULT_SEED,
    resamples: int = DEFAULT_RESAMPLES,
    **extra: Any,
) -> dict[str, Any]:
    """The JSON document written by ``hindimt corpus``."""
    refs = [pair.hi for pair in pairs]
    return {
        "schema": 1,
        "kind": "corpus",
        "system": translator.name,
        "config": translator.config,
        "data": {
            "dataset": dataset,
            "sentences": len(pairs),
            "limit": limit,
            "sample_seed": seed,
            "fingerprint": fingerprint(pairs),
        },
        "metrics": bootstrap_ci(hyps, refs, resamples=resamples, seed=seed),
        "bootstrap": {"resamples": resamples, "seed": seed, "confidence": 0.95},
        "signatures": signatures(),
        "meta": {**run_metadata(), **extra},
        "outputs": [{"id": p.id, "hyp": h} for p, h in zip(pairs, hyps, strict=True)],
    }


def load_results(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def references_for(results: dict[str, Any], data_path: str | Path) -> list[str]:
    """Look up the references for a corpus results file and check its fingerprint."""
    by_id = {pair.id: pair for pair in load_pairs(data_path)}
    ids = [row["id"] for row in results["outputs"]]
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(
            f"{len(missing)} sentence ids not found in {data_path} (e.g. {missing[0]})"
        )
    pairs = [by_id[i] for i in ids]
    if fingerprint(pairs) != results["data"]["fingerprint"]:
        raise ValueError(f"{data_path} does not match the data this run was scored on")
    return [pair.hi for pair in pairs]


def compare_runs(
    a: dict[str, Any],
    b: dict[str, Any],
    data_path: str | Path,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Paired bootstrap of run ``b`` against run ``a`` on the same sentences."""
    if a["data"]["fingerprint"] != b["data"]["fingerprint"]:
        raise ValueError(
            "the two runs were scored on different sentences; rerun with the same data"
        )
    refs = references_for(a, data_path)
    hyps_a = [row["hyp"] for row in a["outputs"]]
    hyps_b = [row["hyp"] for row in b["outputs"]]
    return {
        "a": a["system"],
        "b": b["system"],
        "sentences": len(refs),
        "resamples": resamples,
        "metrics": paired_bootstrap(hyps_a, hyps_b, refs, resamples=resamples, seed=seed),
    }

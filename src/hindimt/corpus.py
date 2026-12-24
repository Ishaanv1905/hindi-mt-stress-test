"""Corpus evaluation: translate a parallel test set and score it against the references.

A run writes two files:

* ``results/corpus/<label>.json``: scores, intervals, settings and a fingerprint of the exact
  sentences evaluated. Small and committed.
* ``results/corpus/outputs/<label>.jsonl``: the system's translation of every sentence.
  Gitignored, because the test sentences are licensed CC BY-NC 4.0 and their translations are
  derived from them. ``hindimt compare`` needs it to pair two runs sentence by sentence.

References are never copied into either file; they stay in the gitignored data folder.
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
    """The JSON document written by ``hindimt corpus`` (scores only, no sentences)."""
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
    }


def outputs_path(results_path: str | Path) -> Path:
    """Where the per-sentence outputs of a results file live."""
    results_path = Path(results_path)
    return results_path.parent / "outputs" / f"{results_path.stem}.jsonl"


def write_outputs(results_path: str | Path, pairs: Sequence[Pair], hyps: Sequence[str]) -> Path:
    path = outputs_path(results_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for pair, hyp in zip(pairs, hyps, strict=True):
            fh.write(json.dumps({"id": pair.id, "hyp": hyp}, ensure_ascii=False) + "\n")
    return path


def load_results(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_outputs(results_path: str | Path) -> list[dict[str, str]]:
    path = outputs_path(results_path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: the per-sentence outputs are needed to compare runs"
        )
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def references_for(
    results: dict[str, Any], outputs: Sequence[dict[str, str]], data_path: str | Path
) -> list[str]:
    """Look up the references for a run's outputs and check the data fingerprint."""
    by_id = {pair.id: pair for pair in load_pairs(data_path)}
    ids = [row["id"] for row in outputs]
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
    path_a: str | Path,
    path_b: str | Path,
    data_path: str | Path,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Paired bootstrap of run ``b`` against run ``a`` on the same sentences."""
    a, b = load_results(path_a), load_results(path_b)
    if a["data"]["fingerprint"] != b["data"]["fingerprint"]:
        raise ValueError(
            "the two runs were scored on different sentences; rerun with the same data"
        )
    out_a, out_b = load_outputs(path_a), load_outputs(path_b)
    if [r["id"] for r in out_a] != [r["id"] for r in out_b]:
        raise ValueError("the two output files list different sentences")
    refs = references_for(a, out_a, data_path)
    hyps_a = [row["hyp"] for row in out_a]
    hyps_b = [row["hyp"] for row in out_b]
    return {
        "a": a.get("label", a["system"]),
        "b": b.get("label", b["system"]),
        "sentences": len(refs),
        "resamples": resamples,
        "metrics": paired_bootstrap(hyps_a, hyps_b, refs, resamples=resamples, seed=seed),
    }

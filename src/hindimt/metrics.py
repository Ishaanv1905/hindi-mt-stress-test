"""Corpus metrics (sacreBLEU BLEU, chrF, chrF++) with bootstrap confidence intervals.

Bootstrap resampling works on sacreBLEU's per-sentence sufficient statistics: each resample
sums the statistics of a random multiset of sentences and recomputes the corpus score, which
is exact for these metrics and fast enough for thousands of resamples.

* :func:`bootstrap_ci` gives a 95% interval for one system's score.
* :func:`paired_bootstrap` resamples the *same* sentences for two systems and gives an
  interval for the difference (Koehn, 2004). If the interval contains 0, the systems are not
  distinguishable on this test set and should not be ranked.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

METRICS = ("bleu", "chrf", "chrf++")
DEFAULT_RESAMPLES = 1000
DEFAULT_SEED = 42


def make_metric(name: str) -> BLEU | CHRF:
    if name == "bleu":
        return BLEU(tokenize="13a")
    if name == "chrf":
        return CHRF()
    if name == "chrf++":
        return CHRF(word_order=2)
    raise ValueError(f"unknown metric {name!r} (choose from {', '.join(METRICS)})")


def signatures() -> dict[str, str]:
    """sacreBLEU signature strings, recorded in results for reproducibility."""
    out = {}
    for name in METRICS:
        metric = make_metric(name)
        metric.corpus_score(["x"], [["x"]])  # the signature needs the reference count
        out[name] = str(metric.get_signature())
    return out


def _check_lengths(refs: Sequence[str], *hyp_lists: Sequence[str]) -> None:
    if not refs:
        raise ValueError("no sentences to score")
    for hyps in hyp_lists:
        if len(hyps) != len(refs):
            raise ValueError(f"{len(hyps)} hypotheses for {len(refs)} references")


def _stats(name: str, hyps: Sequence[str], refs: Sequence[str]) -> np.ndarray:
    metric = make_metric(name)
    return np.asarray(metric._extract_corpus_statistics(list(hyps), [list(refs)]), dtype=np.int64)


def _score(metric: BLEU | CHRF, summed: np.ndarray) -> float:
    return float(metric._compute_score_from_stats(summed.tolist()).score)


def _resample_counts(n: int, resamples: int, seed: int) -> np.ndarray:
    """A ``resamples`` x ``n`` matrix: how often each sentence is drawn in each resample.

    Drawing with replacement and then counting lets ``counts @ stats`` sum the statistics of
    every resample in one matrix product.
    """
    draws = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
    return np.stack([np.bincount(row, minlength=n) for row in draws])


def corpus_scores(hyps: Sequence[str], refs: Sequence[str]) -> dict[str, float]:
    _check_lengths(refs, hyps)
    return {name: _score(make_metric(name), _stats(name, hyps, refs).sum(0)) for name in METRICS}


def _ci(values: np.ndarray, alpha: float) -> tuple[float, float]:
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def bootstrap_ci(
    hyps: Sequence[str],
    refs: Sequence[str],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Corpus score and a (1 - alpha) percentile bootstrap interval for each metric."""
    _check_lengths(refs, hyps)
    counts = _resample_counts(len(refs), resamples, seed)
    out = {}
    for name in METRICS:
        metric = make_metric(name)
        stats = _stats(name, hyps, refs)
        samples = np.array([_score(metric, row) for row in counts @ stats])
        low, high = _ci(samples, alpha)
        out[name] = {"score": _score(metric, stats.sum(0)), "ci_low": low, "ci_high": high}
    return out


def paired_bootstrap(
    hyps_a: Sequence[str],
    hyps_b: Sequence[str],
    refs: Sequence[str],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Difference B − A per metric, with a paired bootstrap interval.

    ``p_value`` is the share of resamples in which B does not beat A (a one-sided test of
    "B is better"); ``significant`` is true when the interval excludes 0.
    """
    _check_lengths(refs, hyps_a, hyps_b)
    counts = _resample_counts(len(refs), resamples, seed)
    out: dict[str, dict[str, Any]] = {}
    for name in METRICS:
        metric = make_metric(name)
        stats_a, stats_b = _stats(name, hyps_a, refs), _stats(name, hyps_b, refs)
        pairs = zip(counts @ stats_a, counts @ stats_b, strict=True)
        deltas = np.array([_score(metric, b) - _score(metric, a) for a, b in pairs])
        score_a, score_b = _score(metric, stats_a.sum(0)), _score(metric, stats_b.sum(0))
        low, high = _ci(deltas, alpha)
        out[name] = {
            "a": score_a,
            "b": score_b,
            "delta": score_b - score_a,
            "ci_low": low,
            "ci_high": high,
            "p_value": float(np.mean(deltas <= 0)),
            "significant": not (low <= 0 <= high),
        }
    return out

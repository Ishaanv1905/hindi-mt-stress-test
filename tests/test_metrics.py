import pytest
from sacrebleu.metrics import BLEU, CHRF

from hindimt.metrics import (
    METRICS,
    bootstrap_ci,
    corpus_scores,
    paired_bootstrap,
    signatures,
)

REFS = [
    "डॉक्टर ने कहा कि वह कल आएंगी।",
    "मुझे 500 ग्राम चीनी चाहिए, 50 नहीं।",
    "आज मौसम बहुत अच्छा है।",
    "कृपया खिड़की बंद कर दें।",
    "हमने नदी के किनारे पिकनिक मनाई।",
    "सबसे नज़दीकी अस्पताल कहां है?",
]
GOOD = list(REFS)
GOOD[0] = "डॉक्टर ने कहा कि वह कल आएगी।"
BAD = ["वह आया।", "चीनी चाहिए।", "मौसम।", "खिड़की।", "बैंक में।", "अस्पताल।"]


def test_corpus_scores_match_sacrebleu():
    scores = corpus_scores(GOOD, REFS)
    assert set(scores) == set(METRICS)
    assert scores["bleu"] == pytest.approx(BLEU().corpus_score(GOOD, [REFS]).score)
    assert scores["chrf"] == pytest.approx(CHRF().corpus_score(GOOD, [REFS]).score)
    assert scores["chrf++"] == pytest.approx(CHRF(word_order=2).corpus_score(GOOD, [REFS]).score)


def test_bootstrap_ci_contains_the_score_and_is_reproducible():
    ci = bootstrap_ci(GOOD, REFS, resamples=200, seed=1)
    for row in ci.values():
        assert row["ci_low"] <= row["score"] <= row["ci_high"]
    assert ci == bootstrap_ci(GOOD, REFS, resamples=200, seed=1)


def test_paired_bootstrap_detects_a_clear_difference():
    result = paired_bootstrap(BAD, GOOD, REFS, resamples=200)
    for row in result.values():
        assert row["delta"] == pytest.approx(row["b"] - row["a"])
        assert row["delta"] > 0
        assert row["ci_low"] > 0
        assert row["significant"]
        assert row["p_value"] < 0.05


def test_paired_bootstrap_of_identical_systems_is_not_significant():
    result = paired_bootstrap(GOOD, GOOD, REFS, resamples=200)
    for row in result.values():
        assert row["delta"] == 0
        assert not row["significant"]


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="5 hypotheses for 6 references"):
        corpus_scores(GOOD[:5], REFS)
    with pytest.raises(ValueError, match="no sentences"):
        corpus_scores([], [])


def test_signatures_record_tokenizer_and_version():
    sigs = signatures()
    assert "tok:13a" in sigs["bleu"]
    assert "nw:2" in sigs["chrf++"]

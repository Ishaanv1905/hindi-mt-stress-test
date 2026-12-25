"""Cleaning the training pairs, and keeping evaluation sentences out of them."""

import json

from conftest import write_yaml

from hindimt.data import Pair, write_pairs
from hindimt.scratch.prep import clean_pairs, drop_reason, overlap_key, prepare


def pair(en, hi, n=0):
    return Pair(f"p{n}", en, hi)


def test_overlap_key_ignores_case_punctuation_and_spacing():
    assert overlap_key("  Hello,   World! ") == overlap_key("hello world")
    assert overlap_key("ज़मीन।") == overlap_key("जमीन")


def test_drop_reasons():
    assert drop_reason(pair("Good morning.", "सुप्रभात।")) is None
    assert drop_reason(pair("", "नमस्ते")) == "empty"
    assert drop_reason(pair("word " * 81, "शब्द " * 81)) == "too_long"
    assert drop_reason(pair("Infertility", "बंध्यता, बांझपन, प्रसवन-अशक्ति, अनुर्वरता")) == "length_ratio"
    assert drop_reason(pair("Two words", "75%")) == "hindi_not_devanagari"
    assert drop_reason(pair("Ask (तेजी)", "पूछो")) == "english_has_devanagari"


def test_clean_pairs_dedupes_and_holds_out_evaluation_sentences():
    pairs = [
        pair("The river is wide.", "नदी चौड़ी है।", 1),
        pair("The river  is wide.", "नदी चौड़ी है।", 2),  # same after whitespace clean-up
        pair("Where is the station?", "स्टेशन कहाँ है?", 3),  # English side held out
        pair("I like tea.", "मुझे चाय पसंद है।", 4),  # Hindi side held out
        pair("", "खाली", 5),
    ]
    kept, counts = clean_pairs(pairs, held_out=["where is the station", "मुझे चाय पसंद है"])
    assert [p.id for p in kept] == ["p1"]
    assert counts == {
        "input": 5,
        "kept": 1,
        "dropped_duplicate": 1,
        "dropped_overlaps_evaluation": 2,
        "dropped_empty": 1,
    }


def test_prepare_writes_clean_pairs_and_stats(tmp_path):
    train = tmp_path / "train.jsonl"
    test = tmp_path / "test.jsonl"
    write_pairs(
        [pair("The river is wide.", "नदी चौड़ी है।", 1), pair("Hello there.", "नमस्ते।", 2)], train
    )
    write_pairs([pair("Hello there!", "नमस्कार।", 9)], test)
    cases = tmp_path / "cases"
    cases.mkdir()
    write_yaml(
        cases,
        "c.yaml",
        """
        - id: c1
          category: questions
          source: "The river is wide."
          example: "नदी चौड़ी है।"
          counter: ["The river is wide."]
        """,
    )
    out = tmp_path / "clean.jsonl"
    stats = prepare(train, out, [test], cases)
    assert stats["counts"]["kept"] == 0
    assert stats["counts"]["dropped_overlaps_evaluation"] == 2
    saved = json.loads(out.with_suffix(".stats.json").read_text(encoding="utf-8"))
    assert saved["counts"] == stats["counts"]
    assert out.read_text(encoding="utf-8") == ""

"""End-to-end: corpus runs, paired comparison and report generation through the CLI."""

import json

import pytest

from hindimt.cli import main
from hindimt.data import Pair, write_pairs
from hindimt.systems import base as systems_base
from hindimt.systems import register
from hindimt.systems.echo import TableTranslator

PAIRS = [
    Pair("s1", "The doctor said that she will come tomorrow.", "डॉक्टर ने कहा कि वह कल आएंगी।"),
    Pair("s2", "I need 500 grams of sugar.", "मुझे 500 ग्राम चीनी चाहिए।"),
    Pair("s3", "The weather is nice today.", "आज मौसम अच्छा है।"),
    Pair("s4", "Please close the window.", "कृपया खिड़की बंद कर दें।"),
]
GOOD = {p.en: p.hi for p in PAIRS}
WEAK = {p.en: p.hi.split()[0] for p in PAIRS}  # only the first word of each reference


@pytest.fixture
def toy_systems(monkeypatch):
    systems_base._load_builtin_systems()
    monkeypatch.setattr(systems_base, "_REGISTRY", dict(systems_base._REGISTRY))

    @register("toy-good")
    def good():
        system = TableTranslator(GOOD, name="toy-good")
        system.num_parameters = 1_000_000
        return system

    @register("toy-weak")
    def weak():
        return TableTranslator(WEAK, name="toy-weak")


@pytest.fixture
def data_file(tmp_path):
    path = tmp_path / "pairs.jsonl"
    write_pairs(PAIRS, path)
    return path


def run_corpus(system, data_file, tmp_path, *extra):
    out = tmp_path / "results" / "corpus" / f"{system}.json"
    args = ["corpus", "-s", system, "--data", str(data_file), "--out", str(out)]
    code = main([*args, "--cache-dir", str(tmp_path / "cache"), "--resamples", "100", *extra])
    assert code == 0
    return out


def test_corpus_writes_scores_outputs_and_timing(toy_systems, data_file, tmp_path, capsys):
    out = run_corpus("toy-good", data_file, tmp_path)
    assert "chrf" in capsys.readouterr().out
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["kind"] == "corpus"
    assert payload["label"] == "toy-good"
    assert payload["metrics"]["chrf"]["score"] == pytest.approx(100.0)
    assert "outputs" not in payload
    outputs = (out.parent / "outputs" / "toy-good.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["id"] for line in outputs] == ["s1", "s2", "s3", "s4"]
    assert payload["data"]["sentences"] == 4
    assert payload["meta"]["num_parameters"] == 1_000_000
    assert payload["meta"]["translated_sentences"] == 4
    assert "hi" not in json.loads(outputs[0])  # references are never copied into results


def test_corpus_limit_takes_a_seeded_subset(toy_systems, data_file, tmp_path):
    out = run_corpus("toy-good", data_file, tmp_path, "--limit", "2")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["data"]["sentences"] == 2
    assert payload["data"]["limit"] == 2


def test_cache_hits_are_not_timed(toy_systems, data_file, tmp_path):
    run_corpus("toy-good", data_file, tmp_path)
    out = run_corpus("toy-good", data_file, tmp_path)
    meta = json.loads(out.read_text(encoding="utf-8"))["meta"]
    assert meta["cache"] == {"hits": 4, "misses": 0}
    assert meta["translated_sentences"] == 0
    assert meta["sentences_per_second"] is None


def test_compare_two_runs(toy_systems, data_file, tmp_path, capsys):
    weak = run_corpus("toy-weak", data_file, tmp_path)
    good = run_corpus("toy-good", data_file, tmp_path)
    capsys.readouterr()
    out = tmp_path / "cmp.json"
    args = ["compare", str(weak), str(good), "--data", str(data_file), "--resamples", "100"]
    code = main([*args, "--out", str(out)])
    assert code == 0
    assert "toy-good minus toy-weak" in capsys.readouterr().out
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["metrics"]["chrf"]["delta"] > 0


def test_compare_refuses_runs_on_different_sentences(toy_systems, data_file, tmp_path, capsys):
    full = run_corpus("toy-good", data_file, tmp_path)
    subset = tmp_path / "subset.json"
    args = ["corpus", "-s", "toy-weak", "--data", str(data_file), "--limit", "2"]
    main([*args, "--out", str(subset), "--no-cache", "--resamples", "50"])
    capsys.readouterr()
    assert main(["compare", str(full), str(subset), "--data", str(data_file)]) == 2
    assert "different sentences" in capsys.readouterr().err


def test_missing_dataset_is_a_clear_error(toy_systems, tmp_path, capsys):
    code = main(["corpus", "-s", "toy-good", "--data", str(tmp_path / "none.jsonl")])
    assert code == 2
    assert "download_data.py" in capsys.readouterr().err


def test_compare_needs_the_outputs_file(toy_systems, data_file, tmp_path, capsys):
    a = run_corpus("toy-weak", data_file, tmp_path)
    b = run_corpus("toy-good", data_file, tmp_path)
    (a.parent / "outputs" / "toy-weak.jsonl").unlink()
    capsys.readouterr()
    assert main(["compare", str(a), str(b), "--data", str(data_file)]) == 2
    assert "per-sentence outputs" in capsys.readouterr().err

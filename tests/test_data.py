import pytest

from hindimt.data import Pair, dataset_path, fingerprint, load_pairs, sample_pairs, write_pairs

PAIRS = [Pair(f"p{i}", f"sentence {i}", f"वाक्य {i}") for i in range(10)]


def test_write_and_load_roundtrip(tmp_path):
    path = tmp_path / "pairs.jsonl"
    write_pairs(PAIRS, path)
    assert load_pairs(path) == PAIRS
    assert b"\r\n" not in path.read_bytes()


def test_missing_file_says_how_to_download(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"download_data\.py"):
        load_pairs(tmp_path / "nope.jsonl")


def test_dataset_names_resolve():
    assert dataset_path("iitb-test").as_posix() == "data/iitb/test.jsonl"
    assert dataset_path("some/file.jsonl").as_posix() == "some/file.jsonl"


def test_sample_is_seeded_and_keeps_corpus_order():
    first = sample_pairs(PAIRS, 4, seed=42)
    assert first == sample_pairs(PAIRS, 4, seed=42)
    assert first != sample_pairs(PAIRS, 4, seed=7)
    assert first == sorted(first, key=lambda p: int(p.id[1:]))
    assert sample_pairs(PAIRS, None) == PAIRS
    assert sample_pairs(PAIRS, 100) == PAIRS
    with pytest.raises(ValueError):
        sample_pairs(PAIRS, 0)


def test_fingerprint_changes_with_content():
    assert fingerprint(PAIRS) == fingerprint(list(PAIRS))
    changed = [*PAIRS[:-1], Pair("p9", "sentence 9", "बदला हुआ")]
    assert fingerprint(changed) != fingerprint(PAIRS)

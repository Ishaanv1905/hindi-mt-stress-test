"""Tokenizer, batching and a full tiny train → resume → export → translate cycle on CPU."""

import json
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sentencepiece")

import numpy as np  # noqa: E402

from hindimt.cli import main  # noqa: E402
from hindimt.data import Pair, write_pairs  # noqa: E402
from hindimt.scratch.__main__ import main as scratch_main  # noqa: E402
from hindimt.scratch.model import BOS_ID, EOS_ID, PAD_ID, PRESETS  # noqa: E402
from hindimt.scratch.tokenizer import Tokenizer, train_tokenizer  # noqa: E402
from hindimt.scratch.train import (  # noqa: E402
    TokenPairs,
    TrainConfig,
    collate,
    learning_rate,
    load_exported,
    make_batches,
    train,
)

WORDS = {
    "i": "मैं",
    "you": "तुम",
    "we": "हम",
    "eat": "खाते",
    "see": "देखते",
    "like": "पसंद",
    "the": "वह",
    "red": "लाल",
    "big": "बड़ा",
    "small": "छोटा",
    "house": "घर",
    "tree": "पेड़",
    "river": "नदी",
    "book": "किताब",
    "water": "पानी",
    "city": "शहर",
    "today": "आज",
    "now": "अब",
    "and": "और",
    "good": "अच्छा",
    "new": "नया",
    "old": "पुराना",
    "road": "सड़क",
}


def toy_pairs(n=400, seed=0):
    rng = random.Random(seed)
    words = sorted(WORDS)
    pairs = []
    for i in range(n):
        en = [rng.choice(words) for _ in range(rng.randint(3, 7))]
        pairs.append(Pair(f"t{i}", " ".join(en) + ".", " ".join(WORDS[w] for w in en) + "।"))
    return pairs


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    root = tmp_path_factory.mktemp("scratch")
    train_file, dev_file = root / "train.jsonl", root / "dev.jsonl"
    write_pairs(toy_pairs(400, seed=0), train_file)
    write_pairs(toy_pairs(6, seed=1), dev_file)
    tokenizer = train_tokenizer(toy_pairs(400), root / "tok" / "tokenizer.model", vocab_size=100)
    return root, train_file, dev_file, tokenizer


def test_tokenizer_has_fixed_special_ids_and_round_trips(toy):
    _, _, _, path = toy
    tok = Tokenizer(path)
    assert tok.vocab_size == 100
    ids = tok.encode(["the red house.", "लाल घर।"])
    assert all(i > EOS_ID for row in ids for i in row)
    assert tok.decode(ids) == ["the red house.", "लाल घर।"]
    assert not path.with_suffix(".train.txt").exists()


def test_batches_respect_the_token_budget_and_are_reproducible():
    rng = np.random.default_rng(0)
    src_len, tgt_len = rng.integers(1, 40, 500), rng.integers(1, 40, 500)
    src_len[0] = 200  # too long: skipped
    batches = make_batches(src_len, tgt_len, max_tokens=256, max_len=128, seed=3)
    seen = np.concatenate(batches)
    assert sorted(seen.tolist()) == list(range(1, 500))
    for batch in batches:
        assert len(batch) * int(np.maximum(src_len, tgt_len)[batch].max() + 1) <= 256
    again = make_batches(src_len, tgt_len, max_tokens=256, max_len=128, seed=3)
    assert all((a == b).all() for a, b in zip(batches, again, strict=True))


def test_collate_adds_bos_eos_and_padding():
    data = TokenPairs(
        np.array([5, 6, 7], dtype=np.uint16),
        np.array([0, 2, 3]),
        np.array([8, 9, 10], dtype=np.uint16),
        np.array([0, 1, 3]),
    )
    src, tgt_in, tgt_out = collate(data, np.array([0, 1]))
    assert src.tolist() == [[5, 6, EOS_ID], [7, EOS_ID, PAD_ID]]
    assert tgt_in.tolist() == [[BOS_ID, 8, PAD_ID], [BOS_ID, 9, 10]]
    assert tgt_out.tolist() == [[8, EOS_ID, PAD_ID], [9, 10, EOS_ID]]


def test_learning_rate_warms_up_then_decays():
    assert learning_rate(1, 1e-3, 100) == pytest.approx(1e-5)
    assert learning_rate(100, 1e-3, 100) == pytest.approx(1e-3)
    assert learning_rate(400, 1e-3, 100) == pytest.approx(5e-4)


def tiny_config(**overrides):
    model = {**PRESETS["tiny"].to_dict(), "dropout": 0.0}
    settings = dict(
        max_tokens=400,
        accumulate=1,
        warmup_steps=5,
        max_steps=6,
        eval_every=3,
        save_every=3,
        log_every=1,
        eval_max_new_tokens=8,
        model=model,
    )
    return TrainConfig(**{**settings, **overrides})


def test_train_resume_export_and_translate(toy, tmp_path, monkeypatch):
    _, train_file, dev_file, tok = toy
    out = tmp_path / "run"
    first = train(train_file, dev_file, tok, out, tiny_config(), device="cpu")
    assert first["step"] == 6 and first["stopped"] == "max_steps"
    for name in ("checkpoint.pt", "tokens.npz", "train_log.jsonl"):
        assert (out / name).exists()
    best = out / "best"
    assert {p.name for p in best.iterdir()} >= {
        "model.safetensors",
        "config.json",
        "tokenizer.model",
    }

    with pytest.raises(FileExistsError):
        train(train_file, dev_file, tok, out, tiny_config(), device="cpu")
    second = train(
        train_file, dev_file, tok, out, tiny_config(max_steps=8), resume=True, device="cpu"
    )
    assert second["step"] == 8

    records = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    steps = [r["step"] for r in records if "train_loss" in r]
    assert steps == list(range(1, 9))  # resumed exactly where it stopped
    assert any("val_chrf" in r for r in records)

    model, tokenizer, info = load_exported(best)
    assert info["num_parameters"] == model.num_parameters()
    assert tokenizer.vocab_size == 100

    # The trained files work as the registered system.
    assert (
        main(["translate", "-s", "scratch-transformer", "-o", f"source={best}", "the red house."])
        == 0
    )


def test_scratch_cli_runs_every_step(toy, tmp_path, capsys):
    _, train_file, dev_file, _ = toy
    clean = tmp_path / "clean.jsonl"
    assert (
        scratch_main(
            [
                "prep",
                "--train",
                str(train_file),
                "--out",
                str(clean),
                "--held-out",
                str(dev_file),
                "--no-cases",
            ]
        )
        == 0
    )
    tok = tmp_path / "tok.model"
    assert (
        scratch_main(["tokenizer", "--data", str(clean), "--out", str(tok), "--vocab-size", "90"])
        == 0
    )
    args = [
        "train",
        "--data",
        str(clean),
        "--dev",
        str(dev_file),
        "--tokenizer",
        str(tok),
        "--out",
        str(tmp_path / "m"),
        "--preset",
        "tiny",
        "--device",
        "cpu",
        "--max-steps",
        "2",
        "--eval-every",
        "2",
        "--max-tokens",
        "400",
        "--accumulate",
        "1",
    ]
    assert scratch_main(args) == 0
    assert '"step": 2' in capsys.readouterr().out


def test_missing_source_is_a_clear_error(capsys):
    assert main(["translate", "-s", "scratch-transformer", "-o", "source=./nowhere", "Hi"]) == 2
    assert "not a model directory" in capsys.readouterr().err

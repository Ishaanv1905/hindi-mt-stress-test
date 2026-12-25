"""IndicTrans2 wrapper tests. No model or toolkit is needed: fakes stand in for both."""

import sys

import pytest

from hindimt.cli import main
from hindimt.systems import available_systems
from hindimt.systems.hf_common import Decoding
from hindimt.systems.indictrans2 import INDICTRANS2_MODELS, PINNED_REVISIONS


def test_indictrans2_systems_are_registered_and_pinned():
    names = {spec.name for spec in available_systems()}
    assert set(INDICTRANS2_MODELS) <= names
    # The checkpoints run their own code, so every one is loaded at a fixed commit.
    assert set(INDICTRANS2_MODELS.values()) == set(PINNED_REVISIONS)
    assert all(len(commit) == 40 for commit in PINNED_REVISIONS.values())


class FakeProcessor:
    """Tags each sentence like IndicProcessor and swaps a number for a placeholder."""

    def __init__(self):
        self.calls = []
        self.placeholders = {}

    def preprocess_batch(self, batch, src_lang, tgt_lang):
        self.calls.append(("pre", src_lang, tgt_lang))
        self.placeholders = {}
        out = []
        for text in batch:
            if "42" in text:
                self.placeholders["<ID1>"] = "42"
                text = text.replace("42", "<ID1>")
            out.append(f"{src_lang} {tgt_lang} {text}")
        return out

    def postprocess_batch(self, sents, lang):
        self.calls.append(("post", lang))
        for key, value in self.placeholders.items():
            sents = [s.replace(key, value) for s in sents]
        return sents


class FakeTokenizer:
    """Encodes a sentence as one token per word; decoding echoes the tagged input back."""

    pad_token_id = 1

    def __init__(self):
        self.inputs = []

    def __call__(self, texts, **kwargs):
        import torch

        ids = [[5] * len(t.split()) for t in texts]
        if not kwargs.get("return_tensors"):
            return {"input_ids": ids}
        self.inputs = list(texts)
        width = max(map(len, ids))
        tensor = torch.tensor([row + [1] * (width - len(row)) for row in ids])

        class Batch(dict):
            def to(self, device):
                return self

        return Batch(input_ids=tensor, attention_mask=(tensor != 1).long())

    def batch_decode(self, rows, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and clean_up_tokenization_spaces
        # "Translate" by dropping the two language tags: placeholders survive untouched.
        return [" " + " ".join(text.split()[2:]) + " " for text in self.inputs]


class FakeModel:
    def __init__(self, lengths):
        self.lengths = lengths
        self.kwargs = None

    def num_parameters(self):
        return 211_000_000

    def generate(self, **kwargs):
        import torch

        self.kwargs = kwargs
        width = 1 + max(self.lengths)
        return torch.tensor([[2] + [5] * n + [1] * (width - 1 - n) for n in self.lengths])


def make_translator(lengths, max_new_tokens=8):
    pytest.importorskip("torch")
    from hindimt.systems.indictrans2 import IndicTrans2Translator

    return IndicTrans2Translator(
        "indictrans2-test",
        "ai4bharat/fake",
        FakeTokenizer(),
        FakeModel(lengths),
        FakeProcessor(),
        decoding=Decoding(max_new_tokens=max_new_tokens),
        device="cpu",
        dtype="float32",
        revision="abc",
        toolkit_version="1.1.1",
    )


def test_translate_runs_the_processor_around_the_model():
    system = make_translator([3, 4])
    assert system.translate(["Call me at 42.", "Hello there"]) == ["Call me at 42.", "Hello there"]
    # The tokenizer sees the tagged, placeholder version of each sentence.
    assert system.tokenizer.inputs == [
        "eng_Latn hin_Deva Call me at <ID1>.",
        "eng_Latn hin_Deva Hello there",
    ]
    assert system.processor.calls == [("pre", "eng_Latn", "hin_Deva"), ("post", "hin_Deva")]
    kwargs = system.model.kwargs
    assert "forced_bos_token_id" not in kwargs  # the target tag is in the input instead
    assert kwargs["num_beams"] == 1 and kwargs["do_sample"] is False
    assert kwargs["max_new_tokens"] == 8
    assert system.num_parameters == 211_000_000
    assert system.config["decoding"]["strategy"] == "greedy"
    assert system.config["toolkit"] == "1.1.1"


def test_outputs_that_hit_the_cap_are_counted():
    system = make_translator([8, 2], max_new_tokens=8)
    system.translate(["a", "b"])
    assert system.stats() == {"truncated_inputs": 0, "capped_outputs": 1}


def test_empty_batch():
    system = make_translator([1])
    assert system.translate([]) == []
    assert system.processor.calls == []


def test_missing_toolkit_is_a_clear_error(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "IndicTransToolkit", None)
    monkeypatch.setitem(sys.modules, "IndicTransToolkit.processor", None)
    assert main(["translate", "-s", "indictrans2-200m", "Hello"]) == 2
    assert "IndicTransToolkit" in capsys.readouterr().err

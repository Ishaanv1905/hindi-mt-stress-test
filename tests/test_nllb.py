"""NLLB wrapper tests. No model is downloaded: a fake tokenizer and model stand in."""

import subprocess
import sys

import pytest

from hindimt.systems import available_systems
from hindimt.systems.hf_common import Decoding


def test_nllb_systems_are_registered():
    names = {spec.name for spec in available_systems()}
    assert {"nllb-600m", "nllb-1.3b"} <= names


def test_listing_systems_does_not_import_torch():
    code = (
        "import sys; from hindimt.systems import available_systems; available_systems();"
        " print('torch' in sys.modules or 'transformers' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_decoding_defaults_are_greedy_and_recorded():
    decoding = Decoding()
    assert decoding.generate_kwargs() == {"max_new_tokens": 256, "num_beams": 1, "do_sample": False}
    assert decoding.as_config()["strategy"] == "greedy"
    assert Decoding(num_beams=4).as_config()["strategy"] == "beam-4"
    with pytest.raises(ValueError):
        Decoding(max_new_tokens=0)


class FakeTokenizer:
    pad_token_id = 0

    def __init__(self):
        self.calls = []

    def convert_tokens_to_ids(self, token):
        return {"hin_Deva": 99}[token]

    def __call__(self, texts, **kwargs):
        import torch

        self.calls.append(kwargs)
        ids = [[1] * len(t.split()) for t in texts]
        if not kwargs.get("return_tensors"):
            return {"input_ids": ids}
        width = max(map(len, ids))
        tensor = torch.tensor([row + [0] * (width - len(row)) for row in ids])

        class Batch(dict):
            def to(self, device):
                return self

        return Batch(input_ids=tensor, attention_mask=(tensor != 0).long())

    def batch_decode(self, rows, skip_special_tokens):
        return [f" अनुवाद {int((row != 0).sum())} " for row in rows]


class FakeModel:
    def __init__(self, lengths):
        self.lengths = lengths
        self.kwargs = None

    def num_parameters(self):
        return 600_000_000

    def generate(self, **kwargs):
        import torch

        self.kwargs = kwargs
        width = 1 + max(self.lengths)
        return torch.tensor([[2] + [5] * n + [0] * (width - 1 - n) for n in self.lengths])


def make_translator(lengths, max_new_tokens=8):
    pytest.importorskip("torch")
    from hindimt.systems.nllb import NLLBTranslator

    return NLLBTranslator(
        "nllb-test",
        "facebook/fake",
        FakeTokenizer(),
        FakeModel(lengths),
        decoding=Decoding(max_new_tokens=max_new_tokens),
        device="cpu",
        dtype="float32",
    )


def test_translate_forces_hindi_and_greedy_decoding():
    system = make_translator([3, 4])
    assert system.translate(["one two", "three four five"]) == ["अनुवाद 4", "अनुवाद 5"]
    kwargs = system.model.kwargs
    assert kwargs["forced_bos_token_id"] == 99
    assert kwargs["num_beams"] == 1
    assert kwargs["do_sample"] is False
    assert kwargs["max_new_tokens"] == 8
    assert system.num_parameters == 600_000_000
    assert system.config["tgt_lang"] == "hin_Deva"
    assert system.config["decoding"]["strategy"] == "greedy"


def test_outputs_that_hit_the_cap_are_counted():
    system = make_translator([8, 2], max_new_tokens=8)
    system.translate(["a", "b"])
    assert system.stats() == {"truncated_inputs": 0, "capped_outputs": 1}


def test_empty_batch():
    assert make_translator([1]).translate([]) == []

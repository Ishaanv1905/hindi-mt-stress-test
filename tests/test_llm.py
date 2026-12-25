"""Chat-LLM backend tests: output cleaning, registration and the translator itself.

No model is downloaded: a fake tokenizer and model stand in.
"""

import pytest

from hindimt.prompts import prompt_version, render
from hindimt.systems import available_systems
from hindimt.systems.hf_common import Decoding
from hindimt.systems.hf_llm import LLM_MODELS, TEMPLATE_DATE, clean_output

# --- output cleaning -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("नमस्ते।", "नमस्ते।"),
        ("  Hindi: नमस्ते।  ", "नमस्ते।"),
        ("Hindi translation: नमस्ते।", "नमस्ते।"),
        ("अनुवाद: नमस्ते।", "नमस्ते।"),
        ("हिंदी अनुवाद: नमस्ते।", "नमस्ते।"),
        ("**नमस्ते।**", "नमस्ते।"),
        ('"नमस्ते।"', "नमस्ते।"),
        ("“नमस्ते।”", "नमस्ते।"),
        ("\n\nनमस्ते।\n\n(Note: this is a greeting.)", "नमस्ते।"),
        ("```\nनमस्ते।\n```", "नमस्ते।"),
        # An introduction ending in a colon, with the translation on a later line.
        ("यहाँ अनुवाद है:\n\nनमस्ते।", "नमस्ते।"),
        ("Sure, here is the translation:\n**नमस्ते।**", "नमस्ते।"),
        ("**हिंदी अनुवाद:**\n```\nनमस्ते।\n```", "नमस्ते।"),
        # A reply that is only an introduction is kept as it is (and fails the checks).
        ("यहाँ अनुवाद है:", "यहाँ अनुवाद है:"),
        # Quotes that are part of the sentence stay.
        ('"मैं बाज़ार जा रही हूँ", मेरी माँ ने कहा।', '"मैं बाज़ार जा रही हूँ", मेरी माँ ने कहा।'),
        ("", ""),
    ],
)
def test_clean_output(reply, expected):
    assert clean_output(reply) == expected


def test_llm_systems_are_registered():
    names = {spec.name for spec in available_systems()}
    assert set(LLM_MODELS) <= names


# --- the translator, with a fake model -------------------------------------------------------

PAD, EOS, PROMPT_TOKEN = 0, 2, 7
OTHER_EOS = 99
VOCAB = {11: "Hindi: ", 12: "नमस्ते", 13: "।", EOS: "", OTHER_EOS: "", PAD: ""}


class FakeTokenizer:
    pad_token_id = PAD

    def __init__(self):
        self.chat_calls = []
        self.call_kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.chat_calls.append((messages, kwargs))
        return "<user>" + messages[0]["content"] + "</user>"

    def __call__(self, prompts, **kwargs):
        import torch

        self.call_kwargs = kwargs
        lengths = [len(p.split()) for p in prompts]
        width = max(lengths)
        rows = [[PAD] * (width - n) + [PROMPT_TOKEN] * n for n in lengths]  # left padding
        tensor = torch.tensor(rows)

        class Batch(dict):
            def to(self, device):
                return self

        return Batch(input_ids=tensor, attention_mask=(tensor != PAD).long())

    def batch_decode(self, rows, skip_special_tokens):
        return ["".join(VOCAB[int(t)] for t in row) for row in rows]


class FakeGenerationConfig:
    eos_token_id = (EOS, OTHER_EOS)


class FakeModel:
    generation_config = FakeGenerationConfig()

    def __init__(self, replies):
        self.replies = replies
        self.kwargs = None

    def num_parameters(self):
        return 500_000_000

    def generate(self, input_ids, attention_mask, **kwargs):
        import torch

        self.kwargs = kwargs
        width = max(map(len, self.replies))
        new = [reply + [PAD] * (width - len(reply)) for reply in self.replies]
        return torch.cat([input_ids, torch.tensor(new)], dim=1)


def make_llm(replies, prompt="basic", decoding=None):
    pytest.importorskip("torch")
    from hindimt.systems.hf_llm import LLMTranslator

    return LLMTranslator(
        "llm-test",
        "org/fake",
        FakeTokenizer(),
        FakeModel(replies),
        prompt=prompt,
        decoding=decoding or Decoding(max_new_tokens=8),
        device="cpu",
        dtype="float32",
    )


def test_prompt_goes_in_the_user_turn():
    system = make_llm([[12, 13, EOS]], prompt="guided")
    assert system.translate(["Hello."]) == ["नमस्ते।"]
    messages, kwargs = system.tokenizer.chat_calls[0]
    assert messages == [{"role": "user", "content": render("guided", "Hello.")}]
    assert kwargs["add_generation_prompt"] is True
    assert kwargs["date_string"] == TEMPLATE_DATE
    assert system.tokenizer.call_kwargs["add_special_tokens"] is False


def test_only_new_tokens_are_decoded_and_replies_are_cleaned():
    system = make_llm([[11, 12, 13, EOS], [12, EOS]])
    assert system.translate(["Hello there, friend.", "Hi."]) == ["नमस्ते।", "नमस्ते"]
    assert system.stats() == {"capped_outputs": 0, "cleaned_outputs": 1}


def test_replies_without_an_end_token_are_counted_as_capped():
    system = make_llm([[12, 12, 12], [12, OTHER_EOS]])
    system.translate(["a", "b"])
    assert system.stats()["capped_outputs"] == 1


def test_config_and_generate_settings():
    system = make_llm([[12, EOS]], decoding=Decoding(max_new_tokens=8, temperature=0.7))
    system.translate(["Hello."])
    assert system.model.kwargs["do_sample"] is True
    assert system.model.kwargs["max_new_tokens"] == 8
    assert system.config["prompt"] == "basic"
    assert system.config["prompt_version"] == prompt_version("basic")
    assert system.config["decoding"]["strategy"] == "sample"
    assert system.num_parameters == 500_000_000


def test_unknown_prompt_is_rejected():
    with pytest.raises(ValueError, match="unknown prompt"):
        make_llm([[EOS]], prompt="fancy")


def test_empty_batch():
    assert make_llm([[EOS]]).translate([]) == []

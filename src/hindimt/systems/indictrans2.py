"""AI4Bharat's IndicTrans2: dedicated English→Indic translation models (no prompting).

IndicTrans2 expects its own pre- and post-processing, done by ``IndicProcessor`` from
IndicTransToolkit. Pre-processing normalises punctuation, swaps URLs, e-mails and numbers for
placeholders, and adds the language tags (``eng_Latn hin_Deva``) to each sentence;
post-processing puts the placeholders back and normalises the Hindi. The processor remembers
the placeholders of the last batch, so each batch is pre-processed, translated and
post-processed in turn.

IndicTransToolkit supports Linux and macOS only, so on Windows these systems need WSL, Kaggle or
Colab. The model and tokenizer code ships with the checkpoint (``trust_remote_code``); it is
pinned to a fixed commit so it cannot change under the published results.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from hindimt.systems.base import register
from hindimt.systems.hf_common import DEFAULT_MAX_NEW_TOKENS, Decoding

log = logging.getLogger(__name__)

SRC_LANG = "eng_Latn"
TGT_LANG = "hin_Deva"
MAX_INPUT_TOKENS = 256
INDICTRANS2_MODELS = {
    "indictrans2-200m": "ai4bharat/indictrans2-en-indic-dist-200M",
    "indictrans2-1b": "ai4bharat/indictrans2-en-indic-1B",
}
# The checkpoints run their own Python code, so they are always loaded at a fixed commit.
PINNED_REVISIONS = {
    "ai4bharat/indictrans2-en-indic-dist-200M": "2cfd0a20057756d756bf3e53528f492afc52f91a",
    "ai4bharat/indictrans2-en-indic-1B": "89cd0007fd7b9e0693a2fd4404d187e07dac79fd",
}
TOOLKIT_HINT = (
    "IndicTrans2 needs IndicTransToolkit, which supports Linux and macOS only: "
    'pip install -e ".[models,indictrans]" (on Windows, use WSL, Kaggle or Colab)'
)


class IndicTrans2Translator:
    """Translates with a loaded IndicTrans2 model. Use :func:`load` to build one."""

    def __init__(
        self,
        name: str,
        model_id: str,
        tokenizer: Any,
        model: Any,
        processor: Any,
        *,
        decoding: Decoding,
        device: str,
        dtype: str,
        revision: str | None = None,
        toolkit_version: str | None = None,
    ) -> None:
        self.name = name
        self.tokenizer = tokenizer
        self.model = model
        self.processor = processor
        self.decoding = decoding
        self.device = device
        self.num_parameters = model.num_parameters()
        self.truncated_inputs = 0
        self.capped_outputs = 0
        self.config: dict[str, Any] = {
            "system": name,
            "model": model_id,
            "revision": revision,
            "src_lang": SRC_LANG,
            "tgt_lang": TGT_LANG,
            "decoding": decoding.as_config(),
            "max_input_tokens": MAX_INPUT_TOKENS,
            "toolkit": toolkit_version,
            "device": device.split(":")[0],
            "dtype": dtype,
        }

    def translate(self, texts: Sequence[str]) -> list[str]:
        if not texts:
            return []
        import torch

        tagged = self.processor.preprocess_batch(list(texts), src_lang=SRC_LANG, tgt_lang=TGT_LANG)
        full = self.tokenizer(tagged)["input_ids"]
        self.truncated_inputs += sum(len(ids) > MAX_INPUT_TOKENS for ids in full)
        batch = self.tokenizer(
            tagged,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
            return_attention_mask=True,
        ).to(self.device)
        with torch.inference_mode():
            generated = self.model.generate(**batch, **self.decoding.generate_kwargs())
        pad_id = self.tokenizer.pad_token_id
        for row in generated:
            produced = int((row != pad_id).sum()) - 1  # minus the decoder start token
            self.capped_outputs += produced >= self.decoding.max_new_tokens
        decoded = self.tokenizer.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        outputs = self.processor.postprocess_batch(decoded, lang=TGT_LANG)
        return [text.strip() for text in outputs]

    def stats(self) -> dict[str, int]:
        """Counts worth reporting with the results: inputs cut short, outputs that hit the cap."""
        return {"truncated_inputs": self.truncated_inputs, "capped_outputs": self.capped_outputs}


def _processor() -> tuple[Any, str | None]:
    """A fresh ``IndicProcessor`` and the toolkit's version, or a clear error without it."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        from IndicTransToolkit.processor import IndicProcessor
    except ImportError as exc:
        raise ImportError(TOOLKIT_HINT) from exc
    try:
        toolkit_version = version("indictranstoolkit")
    except PackageNotFoundError:
        toolkit_version = None
    return IndicProcessor(inference=True), toolkit_version


def load(
    name: str,
    model_id: str,
    *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    num_beams: int = 1,
    device: str | None = None,
) -> IndicTrans2Translator:
    """Download (first time only) and load an IndicTrans2 checkpoint at its pinned commit."""
    processor, toolkit_version = _processor()  # fail early, before any download

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from hindimt.systems.hf_common import (
        neutral_generation_config,
        pick_device,
        pick_dtype,
        seed_everything,
    )

    seed_everything()
    device = pick_device(device)
    dtype = pick_dtype(device)
    revision = PINNED_REVISIONS[model_id]
    log.info("loading %s@%s on %s (%s)", model_id, revision[:8], device, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id, revision=revision, trust_remote_code=True, dtype=dtype
    )
    model = model.to(device).eval()
    start = getattr(model.config, "decoder_start_token_id", None)
    neutral_generation_config(model, **({"decoder_start_token_id": start} if start else {}))
    return IndicTrans2Translator(
        name,
        model_id,
        tokenizer,
        model,
        processor,
        decoding=Decoding(max_new_tokens=max_new_tokens, num_beams=num_beams),
        device=device,
        dtype=str(dtype).removeprefix("torch."),
        revision=revision,
        toolkit_version=toolkit_version,
    )


@register("indictrans2-200m", "AI4Bharat IndicTrans2 En→Indic distilled 200M: dedicated MT")
def indictrans2_200m(
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, num_beams: int = 1, device: str | None = None
) -> IndicTrans2Translator:
    return load(
        "indictrans2-200m",
        INDICTRANS2_MODELS["indictrans2-200m"],
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        device=device,
    )


@register("indictrans2-1b", "AI4Bharat IndicTrans2 En→Indic 1B: dedicated MT")
def indictrans2_1b(
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, num_beams: int = 1, device: str | None = None
) -> IndicTrans2Translator:
    return load(
        "indictrans2-1b",
        INDICTRANS2_MODELS["indictrans2-1b"],
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        device=device,
    )

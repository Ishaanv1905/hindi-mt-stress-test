"""Meta's NLLB-200 models: dedicated encoder–decoder translation models (no prompting).

The source language is set on the tokenizer (``eng_Latn``) and the target language is forced
as the first generated token (``hin_Deva``).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hindimt.systems.base import register
from hindimt.systems.hf_common import DEFAULT_MAX_NEW_TOKENS, Decoding

log = logging.getLogger(__name__)

SRC_LANG = "eng_Latn"
TGT_LANG = "hin_Deva"
MAX_INPUT_TOKENS = 256
NLLB_MODELS = {
    "nllb-600m": "facebook/nllb-200-distilled-600M",
    "nllb-1.3b": "facebook/nllb-200-distilled-1.3B",
}
# Hub commits the published results were produced with. A model without an entry here loads
# the latest commit, and the commit actually used is still recorded with the results.
PINNED_REVISIONS = {
    "facebook/nllb-200-distilled-600M": "f8d333a098d19b4fd9a8b18f94170487ad3f821d",
}


class NLLBTranslator:
    """Translates with a loaded NLLB model and tokenizer. Use :func:`load` to build one."""

    def __init__(
        self,
        name: str,
        model_id: str,
        tokenizer: Any,
        model: Any,
        *,
        decoding: Decoding,
        device: str,
        dtype: str,
        revision: str | None = None,
    ) -> None:
        self.name = name
        self.tokenizer = tokenizer
        self.model = model
        self.decoding = decoding
        self.device = device
        self.forced_bos_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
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
            "device": device.split(":")[0],
            "dtype": dtype,
        }

    def translate(self, texts: Sequence[str]) -> list[str]:
        if not texts:
            return []
        import torch

        texts = list(texts)
        full = self.tokenizer(texts)["input_ids"]
        self.truncated_inputs += sum(len(ids) > MAX_INPUT_TOKENS for ids in full)
        batch = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        ).to(self.device)
        with torch.inference_mode():
            generated = self.model.generate(
                **batch,
                forced_bos_token_id=self.forced_bos_token_id,
                **self.decoding.generate_kwargs(),
            )
        pad_id = self.tokenizer.pad_token_id
        for row in generated:
            # Decoder start token + forced language token precede the generated text.
            produced = int((row != pad_id).sum()) - 1
            self.capped_outputs += produced >= self.decoding.max_new_tokens
        outputs = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return [text.strip() for text in outputs]

    def stats(self) -> dict[str, int]:
        """Counts worth reporting with the results: inputs cut short, outputs that hit the cap."""
        return {"truncated_inputs": self.truncated_inputs, "capped_outputs": self.capped_outputs}


def load(
    name: str,
    model_id: str,
    *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    num_beams: int = 1,
    device: str | None = None,
) -> NLLBTranslator:
    """Download (first time only) and load an NLLB checkpoint."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from hindimt.systems.hf_common import pick_device, pick_dtype, seed_everything

    seed_everything()
    device = pick_device(device)
    dtype = pick_dtype(device)
    log.info("loading %s on %s (%s)", model_id, device, dtype)
    revision = PINNED_REVISIONS.get(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, src_lang=SRC_LANG, revision=revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=dtype, revision=revision)
    model = model.to(device).eval()
    # The checkpoint's generation config sets max_length=200; our max_new_tokens is the limit.
    model.generation_config.max_length = None
    return NLLBTranslator(
        name,
        model_id,
        tokenizer,
        model,
        decoding=Decoding(max_new_tokens=max_new_tokens, num_beams=num_beams),
        device=device,
        dtype=str(dtype).removeprefix("torch."),
        revision=revision or resolved_revision(model_id),
    )


def resolved_revision(model_id: str) -> str | None:
    """The Hub commit of the locally cached copy of ``model_id`` (read from the cache path)."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(model_id, "config.json")
    if not isinstance(path, str):
        return None
    # <cache>/models--org--name/snapshots/<commit>/config.json
    return Path(path).parent.name


@register("nllb-600m", "Meta NLLB-200 distilled 600M: dedicated translation model")
def nllb_600m(
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, num_beams: int = 1, device: str | None = None
) -> NLLBTranslator:
    return load(
        "nllb-600m",
        NLLB_MODELS["nllb-600m"],
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        device=device,
    )


@register("nllb-1.3b", "Meta NLLB-200 distilled 1.3B: dedicated translation model")
def nllb_1_3b(
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, num_beams: int = 1, device: str | None = None
) -> NLLBTranslator:
    return load(
        "nllb-1.3b",
        NLLB_MODELS["nllb-1.3b"],
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        device=device,
    )

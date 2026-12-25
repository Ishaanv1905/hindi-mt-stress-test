"""Small instruction-tuned LLMs from the Hugging Face Hub, prompted to translate.

Each sentence goes into the prompt template (see :mod:`hindimt.prompts`), which is sent as the
user turn of the model's chat template (Gemma has no system role, so no system turn is added).
Generation uses the shared :class:`~hindimt.systems.hf_common.Decoding` settings, and the reply
is cleaned with :func:`clean_output`, which keeps only the translation.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

from hindimt.prompts import PROMPTS, prompt_version, render
from hindimt.systems.base import register
from hindimt.systems.hf_common import DEFAULT_MAX_NEW_TOKENS, Decoding, resolved_revision

log = logging.getLogger(__name__)

LLM_MODELS = {
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "gemma3-1b": "google/gemma-3-1b-it",
    "llama3.2-1b": "meta-llama/Llama-3.2-1B-Instruct",
}
# Gemma 3 overflows in float16, so where pick_dtype chooses float16 it runs in float32 instead.
FP16_UNSAFE = {"google/gemma-3-1b-it"}
# Llama 3.2's chat template otherwise writes today's date into every prompt.
TEMPLATE_DATE = "26 Jul 2024"

_FENCE = re.compile(r"^\s*```")
_LABEL = re.compile(
    r"^(?:(?:hindi|english to hindi)\s*(?:translation)?|translation|"
    r"हिंदी\s*(?:अनुवाद)?|हिन्दी\s*(?:अनुवाद)?|अनुवाद)\s*[:：]\s*",
    re.IGNORECASE,
)
_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", "`": "`"}


def clean_output(text: str) -> str:
    """Keep only the translation from an LLM reply.

    Takes the first non-empty line outside code fences, then strips a leading label such as
    "Hindi:" or "अनुवाद:", Markdown bold, and quotes around the whole line. Lines ending in a
    colon are skipped while more lines follow, because small models often introduce the answer
    with a line such as "यहाँ अनुवाद है:" and put the translation on the next line.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not _FENCE.match(ln)]
    while len(lines) > 1 and lines[0].rstrip("*").rstrip().endswith((":", "：")):
        lines.pop(0)
    line = lines[0] if lines else ""
    line = line.replace("**", "").strip("*").strip()
    line = _LABEL.sub("", line).strip()
    if len(line) >= 2 and _QUOTES.get(line[0]) == line[-1]:
        line = line[1:-1].strip()
    return line


class LLMTranslator:
    """Translates with a loaded chat model and tokenizer. Use :func:`load` to build one."""

    def __init__(
        self,
        name: str,
        model_id: str,
        tokenizer: Any,
        model: Any,
        *,
        prompt: str,
        decoding: Decoding,
        device: str,
        dtype: str,
        revision: str | None = None,
    ) -> None:
        if prompt not in PROMPTS:
            raise ValueError(f"unknown prompt {prompt!r}; choose from {', '.join(PROMPTS)}")
        self.name = name
        self.tokenizer = tokenizer
        self.model = model
        self.prompt = prompt
        self.decoding = decoding
        self.device = device
        self.num_parameters = model.num_parameters()
        eos = model.generation_config.eos_token_id
        self.eos_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        self.capped_outputs = 0
        self.cleaned_outputs = 0
        self.config: dict[str, Any] = {
            "system": name,
            "model": model_id,
            "revision": revision,
            "prompt": prompt,
            "prompt_version": prompt_version(prompt),
            "decoding": decoding.as_config(),
            "device": device.split(":")[0],
            "dtype": dtype,
        }

    def chat_prompt(self, text: str) -> str:
        messages = [{"role": "user", "content": render(self.prompt, text)}]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, date_string=TEMPLATE_DATE
        )

    def translate(self, texts: Sequence[str]) -> list[str]:
        if not texts:
            return []
        import torch

        batch = self.tokenizer(
            [self.chat_prompt(text) for text in texts],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,  # the chat template already adds them
        ).to(self.device)
        with torch.inference_mode():
            generated = self.model.generate(**batch, **self.decoding.generate_kwargs())
        new_tokens = generated[:, batch["input_ids"].shape[1] :]
        for row in new_tokens.tolist():
            self.capped_outputs += not self.eos_ids.intersection(row)
        raw = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        outputs = [clean_output(reply) for reply in raw]
        self.cleaned_outputs += sum(
            out != reply.strip() for out, reply in zip(outputs, raw, strict=True)
        )
        return outputs

    def stats(self) -> dict[str, int]:
        """Replies that hit the token cap, and replies that needed cleaning."""
        return {"capped_outputs": self.capped_outputs, "cleaned_outputs": self.cleaned_outputs}


def load(
    name: str,
    model_id: str,
    *,
    prompt: str = "basic",
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    device: str | None = None,
) -> LLMTranslator:
    """Download (first time only) and load a chat model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from hindimt.systems.hf_common import (
        neutral_generation_config,
        pick_device,
        pick_dtype,
        seed_everything,
    )

    decoding = Decoding(max_new_tokens=max_new_tokens, temperature=temperature)
    seed_everything()
    device = pick_device(device)
    dtype = pick_dtype(device)
    if model_id in FP16_UNSAFE and dtype == torch.float16:
        dtype = torch.float32
    log.info("loading %s on %s (%s)", model_id, device, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    model = model.to(device).eval()
    neutral_generation_config(model, pad_token_id=tokenizer.pad_token_id)
    return LLMTranslator(
        name,
        model_id,
        tokenizer,
        model,
        prompt=prompt,
        decoding=decoding,
        device=device,
        dtype=str(dtype).removeprefix("torch."),
        revision=resolved_revision(model_id),
    )


def _register(name: str, model_id: str) -> None:
    def factory(
        prompt: str = "basic",
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = 0.0,
        device: str | None = None,
    ) -> LLMTranslator:
        return load(
            name,
            model_id,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            device=device,
        )

    register(name, f"{model_id}: chat LLM, prompted (--prompt basic|guided)")(factory)


for _name, _model_id in LLM_MODELS.items():
    _register(_name, _model_id)

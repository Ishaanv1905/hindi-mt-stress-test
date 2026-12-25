"""The from-scratch Transformer (see :mod:`hindimt.scratch`) as an evaluable system.

``source`` is a local directory with ``model.safetensors``, ``config.json`` and
``tokenizer.model`` (what training writes to ``models/scratch-transformer/best``) or a Hugging
Face model repository id. Results record a hash of the weights, so retrained weights never
reuse cached outputs.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hindimt.systems.base import register
from hindimt.systems.hf_common import DEFAULT_MAX_NEW_TOKENS, DEFAULT_SEED, Decoding

DEFAULT_SOURCE = "models/scratch-transformer/best"
MAX_INPUT_TOKENS = 256


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_source(source: str) -> Path:
    path = Path(source)
    if path.is_dir():
        return path
    if path.exists() or source.startswith((".", "/")) or source.count("/") != 1:
        raise FileNotFoundError(
            f"{source}: not a model directory. Train one (python -m hindimt.scratch train) or "
            "pass a Hugging Face repo id such as user/hindimt-scratch-transformer"
        )
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(source))


class ScratchTranslator:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        info: dict[str, Any],
        *,
        decoding: Decoding,
        device: str,
        weights_sha256: str,
    ) -> None:
        import torch

        self.name = "scratch-transformer"
        self.model = model
        self.tokenizer = tokenizer
        self.decoding = decoding
        self.device = device
        self.num_parameters = model.num_parameters()
        self.generator = torch.Generator().manual_seed(DEFAULT_SEED)
        self.truncated_inputs = 0
        self.capped_outputs = 0
        self.config: dict[str, Any] = {
            "system": self.name,
            "weights_sha256": weights_sha256[:16],
            "step": info.get("step"),
            "decoding": decoding.as_config(),
            "max_input_tokens": MAX_INPUT_TOKENS,
            "device": device.split(":")[0],
            "dtype": "float32",
        }

    def translate(self, texts: Sequence[str]) -> list[str]:
        if not texts:
            return []
        import torch

        from hindimt.scratch.decode import beam_search, greedy
        from hindimt.scratch.model import EOS_ID, PAD_ID

        encoded = self.tokenizer.encode(texts)
        self.truncated_inputs += sum(len(ids) > MAX_INPUT_TOKENS for ids in encoded)
        rows = [[*ids[:MAX_INPUT_TOKENS], EOS_ID] for ids in encoded]
        src = torch.full((len(rows), max(map(len, rows))), PAD_ID, dtype=torch.long)
        for i, row in enumerate(rows):
            src[i, : len(row)] = torch.tensor(row)
        src = src.to(self.device)
        d = self.decoding
        if d.num_beams > 1:
            hyps = beam_search(self.model, src, d.max_new_tokens, d.num_beams)
        else:
            hyps = greedy(self.model, src, d.max_new_tokens, d.temperature, self.generator)
        self.capped_outputs += sum(hyps.capped)
        return [text.strip() for text in self.tokenizer.decode(hyps.tokens)]

    def stats(self) -> dict[str, int]:
        return {"truncated_inputs": self.truncated_inputs, "capped_outputs": self.capped_outputs}


@register("scratch-transformer", "Transformer written and trained from scratch on IITB")
def scratch_transformer(
    source: str = DEFAULT_SOURCE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    num_beams: int = 1,
    temperature: float = 0.0,
    device: str | None = None,
) -> ScratchTranslator:
    from hindimt.scratch.train import load_exported
    from hindimt.systems.hf_common import pick_device

    decoding = Decoding(max_new_tokens=max_new_tokens, num_beams=num_beams, temperature=temperature)
    path = resolve_source(source)
    device = pick_device(device)
    model, tokenizer, info = load_exported(path, device)
    return ScratchTranslator(
        model,
        tokenizer,
        info,
        decoding=decoding,
        device=device,
        weights_sha256=_sha256(path / "model.safetensors"),
    )

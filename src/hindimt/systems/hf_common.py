"""Settings shared by every Hugging Face system, so all of them decode the same way.

The old version of this comparison gave different systems different output-length caps, which
truncated one model's answers and skewed its scores. Here every system uses the same
:class:`Decoding` defaults, the settings are written into each results file, and outputs that
hit the cap are counted.

Nothing in this module imports torch at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_SEED = 42


@dataclass(frozen=True)
class Decoding:
    """Greedy decoding by default: deterministic, identical for every system.

    A ``temperature`` above zero switches to plain temperature sampling (no top-k or top-p),
    seeded, for the temperature sweep.
    """

    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    num_beams: int = 1
    temperature: float = 0.0

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1 or self.num_beams < 1:
            raise ValueError("max_new_tokens and num_beams must be at least 1")
        if self.temperature < 0:
            raise ValueError("temperature must not be negative")
        if self.sampling and self.num_beams > 1:
            raise ValueError("choose either beam search or sampling (temperature > 0), not both")

    @property
    def sampling(self) -> bool:
        return self.temperature > 0

    def generate_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": self.num_beams,
            "do_sample": self.sampling,
        }
        if self.sampling:
            kwargs.update(temperature=self.temperature, top_k=0, top_p=1.0)
        return kwargs

    def as_config(self) -> dict[str, Any]:
        if self.sampling:
            strategy = "sample"
        else:
            strategy = "greedy" if self.num_beams == 1 else f"beam-{self.num_beams}"
        config: dict[str, Any] = {
            "strategy": strategy,
            "max_new_tokens": self.max_new_tokens,
            "num_beams": self.num_beams,
        }
        if self.sampling:
            config.update(temperature=self.temperature, top_k=0, top_p=1.0, seed=DEFAULT_SEED)
        return config


def pick_device(device: str | None = None) -> str:
    """The requested device, else CUDA if available, else CPU."""
    if device:
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype(device: str):
    """fp32 on CPU; bf16 on GPUs that support it, else fp16.

    PyTorch also counts emulated bf16 as supported, so a Colab/Kaggle T4 runs in bf16 too.
    """
    import torch

    if not device.startswith("cuda"):
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    import torch

    torch.manual_seed(seed)


def neutral_generation_config(model: Any, **ids: Any) -> None:
    """Replace a checkpoint's own generation defaults with transformers' neutral ones.

    Chat checkpoints often ship sampling settings and a repetition penalty (Qwen2.5: sampling at
    temperature 0.7, top-k 20, repetition penalty 1.1). Those would silently apply on top of the
    settings recorded with the results. Only the special-token ids are kept, plus any given.
    """
    from transformers import GenerationConfig

    old = model.generation_config
    keep = {
        name: getattr(old, name, None)
        for name in ("bos_token_id", "eos_token_id", "pad_token_id", "decoder_start_token_id")
    }
    keep.update(ids)
    model.generation_config = GenerationConfig(
        **{name: value for name, value in keep.items() if value is not None}
    )


def resolved_revision(model_id: str) -> str | None:
    """The Hub commit of the locally cached copy of ``model_id`` (read from the cache path)."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(model_id, "config.json")
    if not isinstance(path, str):
        return None
    # <cache>/models--org--name/snapshots/<commit>/config.json
    return Path(path).parent.name

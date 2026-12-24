"""Settings shared by every Hugging Face system, so all of them decode the same way.

The old version of this comparison gave different systems different output-length caps, which
truncated one model's answers and skewed its scores. Here every system uses the same
:class:`Decoding` defaults, the settings are written into each results file, and outputs that
hit the cap are counted.

Nothing in this module imports torch at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_SEED = 42


@dataclass(frozen=True)
class Decoding:
    """Greedy decoding by default: deterministic, identical for every system."""

    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    num_beams: int = 1

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1 or self.num_beams < 1:
            raise ValueError("max_new_tokens and num_beams must be at least 1")

    def generate_kwargs(self) -> dict[str, Any]:
        return {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": self.num_beams,
            "do_sample": False,
        }

    def as_config(self) -> dict[str, Any]:
        strategy = "greedy" if self.num_beams == 1 else f"beam-{self.num_beams}"
        return {
            "strategy": strategy,
            "max_new_tokens": self.max_new_tokens,
            "num_beams": self.num_beams,
        }


def pick_device(device: str | None = None) -> str:
    """The requested device, else CUDA if available, else CPU."""
    if device:
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype(device: str):
    """fp32 on CPU; bf16 on GPUs that support it, else fp16 (e.g. a Colab/Kaggle T4)."""
    import torch

    if not device.startswith("cuda"):
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    import torch

    torch.manual_seed(seed)

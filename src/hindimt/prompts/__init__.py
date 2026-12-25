"""Prompt templates for LLM systems, kept as text files next to this module.

Each template contains ``{text}`` where the English source goes. Results record the prompt's
name and a short hash of its text, so editing a prompt never mixes with old cached outputs.
"""

from __future__ import annotations

import hashlib
from functools import cache
from importlib import resources

PROMPTS = ("basic", "guided")
PLACEHOLDER = "{text}"


@cache
def load_prompt(name: str) -> str:
    if name not in PROMPTS:
        raise ValueError(f"unknown prompt {name!r}; choose from {', '.join(PROMPTS)}")
    template = resources.files(__name__).joinpath(f"{name}.txt").read_text(encoding="utf-8")
    if template.count(PLACEHOLDER) != 1:
        raise ValueError(f"prompt {name!r} must contain {PLACEHOLDER} exactly once")
    return template.strip()


def prompt_version(name: str) -> str:
    """First 12 hex digits of the SHA-256 of the template text."""
    return hashlib.sha256(load_prompt(name).encode("utf-8")).hexdigest()[:12]


def render(name: str, text: str) -> str:
    return load_prompt(name).replace(PLACEHOLDER, text)

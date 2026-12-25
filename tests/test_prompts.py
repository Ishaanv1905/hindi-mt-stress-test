"""Prompt templates: loading, rendering and versioning."""

import pytest

from hindimt.prompts import PROMPTS, load_prompt, prompt_version, render


@pytest.mark.parametrize("name", PROMPTS)
def test_prompts_load_and_render(name):
    template = load_prompt(name)
    assert template.count("{text}") == 1
    rendered = render(name, "It is {not} a placeholder.")
    assert rendered.endswith("It is {not} a placeholder.")
    assert len(prompt_version(name)) == 12


def test_prompt_versions_differ_and_unknown_prompts_are_rejected():
    assert prompt_version("basic") != prompt_version("guided")
    with pytest.raises(ValueError, match="unknown prompt"):
        load_prompt("fancy")

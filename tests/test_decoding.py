"""Decoding settings shared by Hugging Face systems, and the CLI options that set them."""

import json

import pytest

from hindimt.cli import main
from hindimt.systems import base as systems_base
from hindimt.systems import register
from hindimt.systems.echo import TableTranslator
from hindimt.systems.hf_common import Decoding


def test_sampling_uses_plain_temperature_and_is_recorded():
    decoding = Decoding(temperature=0.7)
    kwargs = decoding.generate_kwargs()
    assert kwargs["do_sample"] is True
    assert (kwargs["temperature"], kwargs["top_k"], kwargs["top_p"]) == (0.7, 0, 1.0)
    config = decoding.as_config()
    assert config["strategy"] == "sample"
    assert config["temperature"] == 0.7
    assert config["seed"] == 42


def test_greedy_config_has_no_sampling_keys():
    # Keeps greedy configs (and so cache keys) identical to before sampling existed.
    assert "temperature" not in Decoding().as_config()


def test_bad_decoding_settings():
    with pytest.raises(ValueError):
        Decoding(temperature=-0.1)
    with pytest.raises(ValueError, match="either beam search or sampling"):
        Decoding(num_beams=4, temperature=0.7)


def test_temperature_is_rejected_by_systems_without_it(capsys):
    # The option is checked against the factory before any model is loaded.
    assert main(["translate", "-s", "nllb-600m", "--temperature", "0.7", "Hi"]) == 2
    assert "does not accept" in capsys.readouterr().err


@pytest.fixture
def toy_llm(monkeypatch):
    systems_base._load_builtin_systems()
    monkeypatch.setattr(systems_base, "_REGISTRY", dict(systems_base._REGISTRY))
    seen = []

    @register("toy-llm")
    def toy(prompt="basic", temperature=0.0):
        seen.append((prompt, temperature))
        system = TableTranslator({}, name="toy-llm", missing="नमस्ते")
        system.config.update(prompt=prompt, temperature=temperature)
        return system

    return seen


def test_cli_passes_prompt_and_temperature_and_labels_the_run(toy_llm, cases_dir, tmp_path):
    args = ["stress", "-s", "toy-llm", "--prompt", "guided", "--temperature", "0.7"]
    args += ["--cases", str(cases_dir), "--no-cache"]
    out = tmp_path / "run.json"
    assert main([*args, "--out", str(out)]) == 0
    assert toy_llm == [("guided", 0.7)]
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["label"] == "toy-llm-guided-t0.7"
    assert payload["config"]["temperature"] == 0.7

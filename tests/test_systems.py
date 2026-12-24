import pytest

from hindimt.systems import (
    CachedTranslator,
    available_systems,
    config_id,
    get_system,
    register,
    translate_all,
)
from hindimt.systems import base as systems_base
from hindimt.systems.echo import TableTranslator


class CountingTranslator:
    """Upper-cases its input and records every batch it is asked to translate."""

    def __init__(self, name="counting", **config):
        self.name = name
        self.config = {"system": name, **config}
        self.calls = []

    def translate(self, texts):
        self.calls.append(list(texts))
        return [t.upper() for t in texts]


@pytest.fixture
def clean_registry(monkeypatch):
    systems_base._load_builtin_systems()  # so built-ins land in the real registry, not the copy
    monkeypatch.setattr(systems_base, "_REGISTRY", dict(systems_base._REGISTRY))


def test_echo_is_registered_and_echoes():
    assert "echo" in [spec.name for spec in available_systems()]
    echo = get_system("echo")
    assert echo.translate(["Hello.", "Bye."]) == ["Hello.", "Bye."]
    assert echo.config == {"system": "echo"}


def test_unknown_system_lists_available_ones():
    with pytest.raises(ValueError, match=r"available: .*echo"):
        get_system("does-not-exist")


def test_unsupported_option_is_a_clear_error():
    with pytest.raises(ValueError, match=r"does not accept option.*prompt"):
        get_system("echo", prompt="guided")


def test_register_rejects_duplicates_and_passes_options(clean_registry):
    @register("toy", "A toy system.")
    def make_toy(prompt="basic"):
        return CountingTranslator("toy", prompt=prompt)

    assert get_system("toy", prompt="guided").config["prompt"] == "guided"
    assert {s.name: s.description for s in available_systems()}["toy"] == "A toy system."
    with pytest.raises(ValueError, match="already registered"):
        register("toy")(make_toy)


def test_table_translator():
    table = TableTranslator({"a": "अ"})
    assert table.translate(["a", "a"]) == ["अ", "अ"]
    with pytest.raises(KeyError, match="'b'"):
        table.translate(["b"])
    assert TableTranslator({"a": "अ"}, missing="").translate(["b"]) == [""]


def test_config_id_ignores_key_order():
    assert config_id({"a": 1, "b": 2}) == config_id({"b": 2, "a": 1})
    assert config_id({"a": 1}) != config_id({"a": 2})


def test_cache_dedupes_and_persists(tmp_path):
    inner = CountingTranslator()
    cached = CachedTranslator(inner, tmp_path)
    assert cached.translate(["a", "b", "a"]) == ["A", "B", "A"]
    assert inner.calls == [["a", "b"]]
    assert cached.translate(["b", "c"]) == ["B", "C"]
    assert inner.calls[-1] == ["c"]

    # A fresh wrapper reads the file and never calls the model again.
    inner2 = CountingTranslator()
    again = CachedTranslator(inner2, tmp_path)
    assert again.translate(["a", "b", "c"]) == ["A", "B", "C"]
    assert inner2.calls == []
    assert again.hits == 3


def test_cache_is_separate_per_config(tmp_path):
    first = CachedTranslator(CountingTranslator(prompt="basic"), tmp_path)
    second = CachedTranslator(CountingTranslator(prompt="guided"), tmp_path)
    assert first.path != second.path
    first.translate(["x"])
    second.translate(["x"])
    assert second.inner.calls == [["x"]]


def test_cache_skips_malformed_lines(tmp_path):
    cached = CachedTranslator(CountingTranslator(), tmp_path)
    cached.translate(["a"])
    with cached.path.open("a", encoding="utf-8") as fh:
        fh.write('{"truncated": \n')
    reloaded = CachedTranslator(CountingTranslator(), tmp_path)
    assert reloaded.translate(["a"]) == ["A"]
    assert reloaded.inner.calls == []


def test_cache_rejects_wrong_output_count(tmp_path):
    class Broken(CountingTranslator):
        def translate(self, texts):
            return []

    with pytest.raises(RuntimeError, match="0 outputs for 1 inputs"):
        CachedTranslator(Broken(), tmp_path).translate(["a"])


def test_translate_all_batches_by_length_and_keeps_input_order():
    system = CountingTranslator()
    texts = ["a much longer sentence", "hi", "medium one", "yo", "the longest sentence of them all"]
    assert translate_all(system, texts, batch_size=2) == [t.upper() for t in texts]
    assert system.calls == [
        ["hi", "yo"],
        ["medium one", "a much longer sentence"],
        ["the longest sentence of them all"],
    ]


def test_translate_all_checks_output_count():
    class Lossy(CountingTranslator):
        def translate(self, texts):
            return list(texts)[:-1]

    with pytest.raises(RuntimeError, match="returned 1 outputs for 2 inputs"):
        translate_all(Lossy(), ["a", "b"], batch_size=2)
    with pytest.raises(ValueError, match="batch_size"):
        translate_all(Lossy(), ["a"], batch_size=0)

import hindimt


def test_version_is_set():
    assert isinstance(hindimt.__version__, str)
    assert hindimt.__version__ != "0.0.0+unknown", "package should be installed (pip install -e .)"

import json

from conftest import write_yaml

from hindimt.cli import main


def test_systems_lists_echo(capsys):
    assert main(["systems"]) == 0
    assert "echo" in capsys.readouterr().out


def test_translate_with_echo(capsys):
    assert main(["translate", "--system", "echo", "Hello.", "Bye."]) == 0
    assert capsys.readouterr().out.splitlines() == ["Hello.", "Bye."]


def test_unsupported_option_is_reported(capsys):
    assert main(["translate", "--system", "echo", "--prompt", "guided", "Hi"]) == 2
    assert "does not accept" in capsys.readouterr().err


def test_check_passes_and_fails(capsys):
    assert main(["check", "I have 3,800 rupees.", "मेरे पास ३८०० रुपये हैं।"]) == 0
    assert "PASS  numbers" in capsys.readouterr().out

    code = main(
        ["check", "She will come.", "वह आएगा।", "--expect", "{FUT_F}", "--forbid", "{FUT_M}"]
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL  forbid:{FUT_M}  (matched 'आएगा')" in out


def test_check_bad_pattern_is_an_error(capsys):
    assert main(["check", "a", "अ", "--expect", "{NOPE}"]) == 2
    assert "unknown macro" in capsys.readouterr().err


def test_validate(cases_dir, capsys):
    assert main(["validate", str(cases_dir)]) == 0
    out = capsys.readouterr().out
    assert "3 cases OK (1 minimal pairs)" in out
    assert "gender" in out

    write_yaml(cases_dir, "bad.yaml", "- {id: x, category: poetry, source: y}")
    assert main(["validate", str(cases_dir)]) == 1
    assert "unknown category 'poetry'" in capsys.readouterr().err


def test_stress_writes_results_and_uses_cache(cases_dir, tmp_path, capsys):
    out = tmp_path / "echo.json"
    cache = tmp_path / "cache"
    args = ["stress", "-s", "echo", "--cases", str(cases_dir), "--out", str(out)]
    assert main([*args, "--cache-dir", str(cache)]) == 0
    assert "echo: 0/3 cases passed" in capsys.readouterr().out

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["system"] == "echo"
    assert payload["summary"]["cases"] == 3
    assert payload["meta"]["cache"] == {"hits": 0, "misses": 3}
    assert len(list(cache.glob("echo-*.jsonl"))) == 1

    assert main([*args, "--cache-dir", str(cache)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["meta"]["cache"] == {"hits": 3, "misses": 0}


def test_stress_without_cache(cases_dir, tmp_path):
    out = tmp_path / "r.json"
    assert (
        main(["stress", "-s", "echo", "--cases", str(cases_dir), "--out", str(out), "--no-cache"])
        == 0
    )
    assert "cache" not in json.loads(out.read_text(encoding="utf-8"))["meta"]


def test_options_must_be_key_value_and_accepted_by_the_system(capsys):
    assert main(["translate", "-s", "echo", "-o", "beams", "Hi"]) == 2
    assert "KEY=VALUE" in capsys.readouterr().err
    assert main(["translate", "-s", "echo", "-o", "num_beams=4", "Hi"]) == 2
    assert "does not accept" in capsys.readouterr().err


def test_options_are_typed_and_labelled():
    from argparse import Namespace

    from hindimt.cli import _label, _system_options

    args = Namespace(
        system="scratch-transformer",
        prompt=None,
        temperature=None,
        option=["num_beams=4", "source=user/repo", "device=cpu"],
    )
    assert _system_options(args) == {"num_beams": 4, "source": "user/repo", "device": "cpu"}
    assert _label(args) == "scratch-transformer-num_beams4"

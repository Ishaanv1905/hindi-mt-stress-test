import json

import pytest
from conftest import GOOD, write_yaml

from hindimt.suite import SuiteError, build_results, evaluate_case, load_cases, run_suite, summarise
from hindimt.systems.echo import EchoTranslator, TableTranslator


def test_load_cases(cases_dir):
    cases = load_cases([cases_dir])
    assert [c.id for c in cases] == ["gender-01f", "gender-01m", "numbers-01"]
    first = cases[0]
    assert first.expect == ("{FUT_F}",)
    assert first.pair == "g01"
    assert first.note == "Feminine future."
    assert first.file == "gender.yaml"


@pytest.mark.parametrize(
    ("yaml_text", "message"),
    [
        ("- {id: a, category: gender, source: x, colour: red}", "unknown key(s): colour"),
        ("- {id: a, category: poetry, source: x}", "unknown category 'poetry'"),
        ("- {id: a, category: gender}", "missing key(s): source"),
        ("- {id: A B, category: gender, source: x}", "id must be"),
        ("- {id: a, category: gender, source: x, expect: ['{NOPE}']}", "unknown macro"),
        ("- {id: a, category: gender, source: x, forbid: ['(']}", "invalid regex"),
        ("- {id: a, category: gender, source: x, skip: [spelling]}", "unknown check 'spelling'"),
        ("- {id: a, category: gender, source: x, expect: 'not a list'}", "must be a list"),
        ("- {id: a, category: gender, source: x, pair: p1}", "pair 'p1' has only one case"),
        ("{id: a}", "top level must be a list"),
        ("- [1, 2]", "must be a mapping"),
        ("- {id: a, category: gender, source: x\n", "invalid YAML"),
    ],
)
def test_invalid_cases_are_rejected(tmp_path, yaml_text, message):
    write_yaml(tmp_path, "bad.yaml", yaml_text)
    with pytest.raises(SuiteError) as info:
        load_cases([tmp_path])
    assert any(message in error for error in info.value.errors), info.value.errors


def test_duplicate_ids_across_files(cases_dir):
    write_yaml(cases_dir, "more.yaml", "- {id: numbers-01, category: numbers, source: '7 days'}")
    with pytest.raises(SuiteError, match="duplicate id 'numbers-01'"):
        load_cases([cases_dir])


def test_pairs_must_share_a_category(tmp_path):
    write_yaml(
        tmp_path,
        "mixed.yaml",
        """
        - {id: a, category: gender, source: x, pair: p}
        - {id: b, category: idioms, source: y, pair: p}
        """,
    )
    with pytest.raises(SuiteError, match="mixes categories"):
        load_cases([tmp_path])


def test_all_errors_are_reported_together(tmp_path):
    write_yaml(
        tmp_path,
        "bad.yaml",
        """
        - {id: a, category: poetry, source: x}
        - {id: b, category: gender, source: y, colour: red}
        """,
    )
    with pytest.raises(SuiteError) as info:
        load_cases([tmp_path])
    assert len(info.value.errors) == 2


def test_no_files_or_missing_path(tmp_path):
    with pytest.raises(SuiteError, match=r"no \.yaml case files"):
        load_cases([tmp_path])
    with pytest.raises(SuiteError, match="no such file"):
        load_cases([tmp_path / "missing"])


def test_evaluate_case_combines_generic_and_case_checks(cases_dir):
    case = load_cases([cases_dir])[0]
    good = evaluate_case(case, GOOD[case.source])
    assert good.passed
    wrong_gender = evaluate_case(case, "डॉक्टर ने कहा कि वह कल आएंगे।")
    assert [c.name for c in wrong_gender.failed_checks] == ["expect:{FUT_F}", "forbid:{FUT_M}"]


def test_run_suite_and_summary(cases_dir):
    cases = load_cases([cases_dir])
    results = run_suite(TableTranslator(GOOD), cases, batch_size=2)
    summary = summarise(results)
    assert summary["passed"] == summary["cases"] == 3
    assert summary["pass_rate"] == 1.0
    assert summary["pairs"] == {"pairs": 1, "both_passed": 1, "pass_rate": 1.0}
    assert summary["categories"]["gender"] == {"cases": 2, "passed": 2, "pass_rate": 1.0}


def test_echo_fails_everything(cases_dir):
    results = run_suite(EchoTranslator(), load_cases([cases_dir]))
    summary = summarise(results)
    assert summary["passed"] == 0
    assert summary["failures_by_check"]["script"] == 3
    assert summary["pairs"]["both_passed"] == 0


def test_one_sided_gender_failure_breaks_the_pair(cases_dir):
    biased = dict(GOOD)
    biased["The doctor said that she will come tomorrow."] = "डॉक्टर ने कहा कि वह कल आएंगे।"
    summary = summarise(run_suite(TableTranslator(biased), load_cases([cases_dir])))
    assert summary["categories"]["gender"]["passed"] == 1
    assert summary["pairs"]["both_passed"] == 0


def test_build_results_is_json_serialisable(cases_dir):
    system = TableTranslator(GOOD)
    results = run_suite(system, load_cases([cases_dir]))
    payload = build_results(system, results, elapsed_seconds=1.5)
    decoded = json.loads(json.dumps(payload, ensure_ascii=False))
    assert decoded["kind"] == "stress"
    assert decoded["config"]["system"] == "table"
    assert decoded["meta"]["elapsed_seconds"] == 1.5
    assert "hindimt_version" in decoded["meta"]
    assert decoded["cases"][0]["checks"][0] == {"name": "non_empty", "passed": True, "detail": ""}


def test_run_suite_rejects_bad_batch_size(cases_dir):
    with pytest.raises(ValueError):
        run_suite(EchoTranslator(), load_cases([cases_dir]), batch_size=0)


def test_example_and_counter_are_loaded(tmp_path):
    write_yaml(
        tmp_path,
        "gender.yaml",
        """
        - id: a
          category: gender
          source: "She will come."
          expect: ["{FUT_F}"]
          example: "वह आएगी।"
          counter: ["वह आएगा।"]
        """,
    )
    (case,) = load_cases([tmp_path])
    assert case.example == "वह आएगी।"
    assert case.counter == ("वह आएगा।",)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ('example: "वह आएगा।"', "example fails its own checks: expect:{FUT_F}"),
        ('counter: ["वह आएगी।"]', "counter-example passes every check"),
        ("counter: 'वह आएगा।'", "'counter' must be a list"),
    ],
)
def test_self_test_catches_broken_cases(tmp_path, fields, message):
    write_yaml(
        tmp_path,
        "gender.yaml",
        f"""
        - id: a
          category: gender
          source: "She will come."
          expect: ["{{FUT_F}}"]
          {fields}
        """,
    )
    with pytest.raises(SuiteError) as info:
        load_cases([tmp_path])
    assert any(message in error for error in info.value.errors), info.value.errors

"""The shipped stress cases must load, pass their own self-test and cover every category."""

from pathlib import Path

from hindimt.suite import CATEGORIES, load_cases

CASES_DIR = Path(__file__).resolve().parent.parent / "stress_tests"


def test_shipped_cases_are_valid_and_self_consistent():
    cases = load_cases([CASES_DIR])  # raises SuiteError on any problem, incl. self-test
    assert {case.category for case in cases} == set(CATEGORIES)


def test_every_shipped_case_has_an_example_and_a_counter_example():
    missing = [c.id for c in load_cases([CASES_DIR]) if not (c.example and c.counter)]
    assert missing == []


def test_gender_cases_come_in_pairs():
    gender = [c for c in load_cases([CASES_DIR]) if c.category == "gender"]
    assert all(c.pair for c in gender)
    assert len({c.pair for c in gender}) * 2 == len(gender)


def test_gender_ids_end_in_the_target_gender():
    # The report reads the target gender from the id suffix (gender-01f / gender-01m).
    import re

    gender = [c for c in load_cases([CASES_DIR]) if c.category == "gender"]
    assert all(re.fullmatch(r"gender-\d{2}[fm]", c.id) for c in gender)

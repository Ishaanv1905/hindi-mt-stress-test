import json

import pytest
from conftest import GOOD

from hindimt.report import (
    README_END,
    README_START,
    _params,
    gender_breakdown,
    write_report,
)
from hindimt.suite import build_results, load_cases, run_suite
from hindimt.systems.echo import TableTranslator


def write_stress_run(results_dir, label, table, cases_dir):
    system = TableTranslator(table, name=label)
    payload = {"label": label, **build_results(system, run_suite(system, load_cases([cases_dir])))}
    path = results_dir / "stress" / f"{label}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


@pytest.fixture
def results_dir(tmp_path, cases_dir):
    results = tmp_path / "results"
    write_stress_run(results, "careful", GOOD, cases_dir)
    biased = dict(GOOD)
    biased["The doctor said that she will come tomorrow."] = "डॉक्टर ने कहा कि वह कल आएंगे।"
    write_stress_run(results, "biased", biased, cases_dir)
    return results


def test_gender_breakdown_counts_swaps_by_direction(results_dir):
    biased = json.loads((results_dir / "stress" / "biased.json").read_text(encoding="utf-8"))
    g = gender_breakdown(biased)
    assert g["f"] == {"cases": 1, "passed": 0, "swapped": 1}
    assert g["m"] == {"cases": 1, "passed": 1, "swapped": 0}


def test_report_writes_summary_and_charts(results_dir):
    written = write_report(results_dir)
    names = {p.name for p in written}
    assert names == {"summary.md", "stress_heatmap.png", "gender_bias.png"}
    summary = (results_dir / "summary.md").read_text(encoding="utf-8")
    assert "`careful` | 100% (3/3)" in summary
    assert "`biased` | 67% (2/3) | 0% (0/1)" in summary
    assert "No corpus results yet." in summary
    assert "](plots/stress_heatmap.png)" in summary
    assert (results_dir / "plots" / "stress_heatmap.png").read_bytes()[:4] == b"\x89PNG"


def test_report_is_deterministic(results_dir):
    write_report(results_dir)
    first = (
        (results_dir / "summary.md").read_bytes(),
        (results_dir / "plots" / "gender_bias.png").read_bytes(),
    )
    write_report(results_dir)
    second = (
        (results_dir / "summary.md").read_bytes(),
        (results_dir / "plots" / "gender_bias.png").read_bytes(),
    )
    assert first == second


def test_update_readme_replaces_only_the_marked_section(results_dir, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        f"# Title\n\n{README_START}\nold\n{README_END}\n\n## After\n", encoding="utf-8"
    )
    write_report(results_dir, readme=readme)
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("# Title\n\n" + README_START)
    assert "old" not in text
    assert text.endswith(README_END + "\n\n## After\n")
    assert "](results/plots/stress_heatmap.png)" in text


def test_update_readme_needs_markers(results_dir, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# No markers\n", encoding="utf-8")
    with pytest.raises(ValueError, match="markers"):
        write_report(results_dir, readme=readme)


def test_empty_results_dir(tmp_path):
    write_report(tmp_path)
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "No stress-suite results yet." in summary


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (None, "–"),
        (60_524_544, "61M"),
        (615_073_792, "615M"),
        (999_885_952, "1.00B"),
        (1_543_714_304, "1.54B"),
    ],
)
def test_params_formatting(n, expected):
    assert _params(n) == expected

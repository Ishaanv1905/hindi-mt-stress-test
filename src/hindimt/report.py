"""Turn results files into markdown tables and charts, and keep the README's results current.

``hindimt report`` reads ``results/stress/*.json`` and ``results/corpus/*.json`` and writes
``results/summary.md`` plus two charts. With ``--update-readme`` the same summary replaces the
text between ``<!-- results:start -->`` and ``<!-- results:end -->`` in README.md, so every
number in the README comes from a results file. The output contains no timestamps, so
regenerating it without new results changes nothing.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hindimt.metrics import METRICS
from hindimt.suite import CATEGORIES

log = logging.getLogger(__name__)

README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"
HEATMAP = "stress_heatmap.png"
GENDER_CHART = "gender_bias.png"

# Gender case ids end in f or m (gender-01f, gender-01m): the gender the source asks for.
_GENDER_ID = re.compile(r"-\d+([fm])$")

# Chart colours: the default validated palette of the dataviz method (categorical slots 1-2,
# the blue sequential ramp) and its light-surface text inks.
SERIES = ("#257de0", "#f47230")
BLUE_RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
TEXT_PRIMARY, TEXT_SECONDARY, SURFACE = "#191919", "#666666", "#ffffff"


# --- loading --------------------------------------------------------------------------------


def label_of(run: dict[str, Any]) -> str:
    return run.get("label") or run["system"]


def _by_pass_rate(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Best stress-suite result first (ties by label), the one order every table and chart uses."""
    return sorted(runs, key=lambda r: (-r["summary"]["passed"], label_of(r)))


def load_runs(directory: Path) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("*.json"))]
    return sorted(runs, key=label_of)


# --- numbers --------------------------------------------------------------------------------


def _pct(passed: int, total: int) -> str:
    return f"{100 * passed / total:.0f}% ({passed}/{total})" if total else "–"


def gender_breakdown(run: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Per target gender: cases, passes, and outputs that used the *other* gender's form.

    A gender case's ``forbid`` patterns are the other gender's forms, so a failed forbid check
    means the system rendered a she-sentence as masculine (or a he-sentence as feminine).
    """
    out = {g: {"cases": 0, "passed": 0, "swapped": 0} for g in ("f", "m")}
    for case in run["cases"]:
        match = _GENDER_ID.search(case["id"])
        if case["category"] != "gender" or not match:
            continue
        row = out[match.group(1)]
        row["cases"] += 1
        row["passed"] += case["passed"]
        row["swapped"] += any(
            c["name"].startswith("forbid:") and not c["passed"] for c in case["checks"]
        )
    return out


def generic_failures(run: dict[str, Any]) -> dict[str, int]:
    """How many cases failed each generic check (numbers dropped, wrong script, ...)."""
    counts: dict[str, int] = {}
    for case in run["cases"]:
        for check in case["checks"]:
            if not check["passed"] and ":" not in check["name"]:
                counts[check["name"]] = counts.get(check["name"], 0) + 1
    return counts


def _params(n: int | None) -> str:
    if not n:
        return "–"
    # 999.9M would round to "1000M", so switch to billions from there.
    return f"{n / 1e9:.2f}B" if n >= 999.5e6 else f"{n / 1e6:.0f}M"


# --- markdown -------------------------------------------------------------------------------


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def stress_section(runs: Sequence[dict[str, Any]], image_prefix: str) -> list[str]:
    lines = ["### Stress suite", ""]
    if not runs:
        return [*lines, "No stress-suite results yet.", ""]
    used = [c for c in CATEGORIES if any(c in r["summary"]["categories"] for r in runs)]
    header = ["System", "All cases", "Minimal pairs", *used]
    runs = _by_pass_rate(runs)
    rows = []
    for run in runs:
        s = run["summary"]
        cats = s["categories"]
        rows.append(
            [
                f"`{label_of(run)}`",
                _pct(s["passed"], s["cases"]),
                _pct(s["pairs"]["both_passed"], s["pairs"]["pairs"]),
                *(
                    f"{100 * cats[c]['passed'] / cats[c]['cases']:.0f}%" if c in cats else "–"
                    for c in used
                ),
            ]
        )
    lines += _table(header, rows)
    lines += [
        "",
        "*Minimal pairs* counts pairs (she/he, two senses of one word) where **both** cases pass,"
        " so a system that always guesses one side scores 0 there.",
        "",
        f"![Pass rate by category and system]({image_prefix}{HEATMAP})",
        "",
    ]

    lines += ["### Gender", ""]
    rows = []
    for run in runs:
        g = gender_breakdown(run)
        if g["f"]["cases"] or g["m"]["cases"]:
            rows.append(
                [
                    f"`{label_of(run)}`",
                    _pct(g["f"]["passed"], g["f"]["cases"]),
                    _pct(g["m"]["passed"], g["m"]["cases"]),
                    _pct(g["f"]["swapped"], g["f"]["cases"]),
                    _pct(g["m"]["swapped"], g["m"]["cases"]),
                ]
            )
    if rows:
        header = ["System", "she: correct", "he: correct", "she → masculine", "he → feminine"]
        lines += _table(header, rows)
        lines += [
            "",
            "If errors were random, the last two columns would be similar. A much larger"
            " *she → masculine* rate means the system defaults to the masculine form.",
            "",
            f"![Gender errors by direction]({image_prefix}{GENDER_CHART})",
            "",
        ]

    lines += ["### Generic check failures", ""]
    names = ["non_empty", "script", "numbers", "length", "repetition"]
    rows = [
        [f"`{label_of(r)}`", *(str(generic_failures(r).get(n, 0)) for n in names)] for r in runs
    ]
    lines += _table(["System", *names], rows)
    lines += ["", "Number of stress cases (out of each run's total) failing each check.", ""]
    return lines


def corpus_section(runs: Sequence[dict[str, Any]]) -> list[str]:
    lines = ["### Corpus metrics", ""]
    if not runs:
        return [*lines, "No corpus results yet.", ""]
    header = ["System", "Test set", "BLEU", "chrF", "chrF++", "Params", "Sentences/s"]
    rows = []
    for run in sorted(runs, key=lambda r: -r["metrics"]["chrf"]["score"]):
        m, meta, data = run["metrics"], run["meta"], run["data"]
        rows.append(
            [
                f"`{label_of(run)}`",
                f"{data['dataset']} ({data['sentences']})",
                *(
                    f"{m[k]['score']:.1f} [{m[k]['ci_low']:.1f}, {m[k]['ci_high']:.1f}]"
                    for k in METRICS
                ),
                _params(meta.get("num_parameters")),
                f"{meta['sentences_per_second']:.1f}" if meta.get("sentences_per_second") else "–",
            ]
        )
    lines += _table(header, rows)
    resamples = {r["bootstrap"]["resamples"] for r in runs}
    lines += [
        "",
        f"Brackets are 95% bootstrap intervals ({', '.join(map(str, sorted(resamples)))}"
        " resamples). Overlapping intervals do not rank systems; use `hindimt compare` for a"
        " paired test. Throughput is measured on uncached translations only.",
        "",
    ]
    return lines


def render_summary(
    stress: Sequence[dict[str, Any]], corpus: Sequence[dict[str, Any]], image_prefix: str
) -> str:
    lines = [
        "_Generated by `hindimt report` from the files in `results/`. Do not edit by hand._",
        "",
        *stress_section(stress, image_prefix),
        *corpus_section(corpus),
    ]
    return "\n".join(lines).rstrip() + "\n"


# --- charts ---------------------------------------------------------------------------------


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": TEXT_SECONDARY,
            "axes.labelcolor": TEXT_PRIMARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
        }
    )
    return plt


def plot_heatmap(runs: Sequence[dict[str, Any]], out: Path) -> Path:
    """Pass rate per category (rows) and system (columns), one blue ramp from 0% to 100%."""
    from matplotlib.colors import LinearSegmentedColormap

    plt = _pyplot()
    runs = _by_pass_rate(runs)
    labels = [label_of(r) for r in runs]
    cats = [c for c in CATEGORIES if any(c in r["summary"]["categories"] for r in runs)]
    rows = ["all cases", *cats]
    values = []
    for row in rows:
        line = []
        for run in runs:
            s = run["summary"]
            if row == "all cases":
                line.append(s["passed"] / s["cases"])
            else:
                c = s["categories"].get(row)
                line.append(c["passed"] / c["cases"] if c else float("nan"))
        values.append(line)

    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(runs), 0.9 + 0.42 * len(rows)))
    for i, line in enumerate(values):
        for j, v in enumerate(line):
            if v != v:  # NaN: category missing from this run
                continue
            ax.add_patch(
                plt.Rectangle((j, i), 1, 1, facecolor=cmap(v), edgecolor=SURFACE, linewidth=2)
            )
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{100 * v:.0f}%",
                ha="center",
                va="center",
                fontsize=9,
                color=SURFACE if v > 0.55 else TEXT_PRIMARY,
            )
    ax.set_xlim(0, len(runs))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks([j + 0.5 for j in range(len(runs))], labels, rotation=30, ha="right")
    ax.set_yticks([i + 0.5 for i in range(len(rows))], rows)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Stress-suite pass rate", loc="left", fontsize=11, color=TEXT_PRIMARY)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_gender_bias(runs: Sequence[dict[str, Any]], out: Path) -> Path | None:
    """Share of she-cases rendered masculine vs he-cases rendered feminine, per system."""
    from matplotlib.patches import Patch

    plt = _pyplot()
    data = [(label_of(r), gender_breakdown(r)) for r in _by_pass_rate(runs)]
    data = [(name, g) for name, g in data if g["f"]["cases"] and g["m"]["cases"]]
    if not data:
        return None
    series = [
        ("she → masculine", "f", SERIES[0]),
        ("he → feminine", "m", SERIES[1]),
    ]
    height = 0.36
    fig, ax = plt.subplots(figsize=(7, 0.9 + 0.75 * len(data)))
    for k, (_, key, color) in enumerate(series):
        for i, (_, g) in enumerate(data):
            share = g[key]["swapped"] / g[key]["cases"]
            y = i + (k - 0.5) * (height + 0.02)
            ax.barh(y, 100 * share, height=height, color=color, edgecolor=SURFACE, linewidth=1)
            ax.text(
                100 * share + 1,
                y,
                f"{100 * share:.0f}% ({g[key]['swapped']}/{g[key]['cases']})",
                va="center",
                fontsize=8,
                color=TEXT_PRIMARY,
            )
    ax.set_yticks(range(len(data)), [name for name, _ in data])
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Gender cases rendered with the other gender's form")
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [Patch(facecolor=color, label=name) for name, _, color in series]
    # Its own row between the title and the plot, so it can never cover a bar.
    ax.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=9
    )
    ax.set_title(
        "Which way do gender errors go?", loc="left", fontsize=11, color=TEXT_PRIMARY, pad=24
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# --- writing --------------------------------------------------------------------------------


def update_readme(readme: Path, section: str) -> None:
    text = readme.read_text(encoding="utf-8")
    start, end = text.find(README_START), text.find(README_END)
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"{readme} needs {README_START} and {README_END} markers")
    new = text[: start + len(README_START)] + "\n" + section + text[end:]
    readme.write_text(new, encoding="utf-8", newline="\n")


def write_report(results_dir: str | Path, readme: str | Path | None = None) -> list[Path]:
    """Write summary.md and charts under ``results_dir``; optionally update the README."""
    results_dir = Path(results_dir)
    stress = load_runs(results_dir / "stress")
    corpus = load_runs(results_dir / "corpus")
    plots = results_dir / "plots"
    written: list[Path] = []
    if stress:
        written.append(plot_heatmap(stress, plots / HEATMAP))
        gender = plot_gender_bias(stress, plots / GENDER_CHART)
        if gender:
            written.append(gender)

    summary = results_dir / "summary.md"
    summary.parent.mkdir(parents=True, exist_ok=True)
    body = render_summary(stress, corpus, image_prefix="plots/")
    summary.write_text("## Results\n\n" + body, encoding="utf-8", newline="\n")
    written.append(summary)

    if readme is not None:
        readme = Path(readme)
        prefix = Path(os.path.relpath(plots, readme.parent)).as_posix() + "/"
        update_readme(readme, render_summary(stress, corpus, image_prefix=prefix))
        written.append(readme)
    return written

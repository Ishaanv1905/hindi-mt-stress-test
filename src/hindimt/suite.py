"""Stress-test cases: load and validate YAML, run a translator over them, score and summarise.

A case file is a YAML list of mappings::

    - id: gender-01f
      category: gender
      pair: g01            # minimal pairs share a pair id
      source: "The doctor said that she will come tomorrow."
      expect: ["{FUT_F}"]  # every pattern must match
      forbid: ["{FUT_M}"]  # no pattern may match
      skip: []             # generic checks to skip for this case
      note: "Feminine future: आएगी/आएंगी."
      example: "डॉक्टर ने कहा कि वह कल आएंगी।"   # a correct translation: must pass
      counter: ["डॉक्टर ने कहा कि वह कल आएंगे।"]  # wrong translations: each must fail

``example`` and ``counter`` make every case test itself: loading fails if the example does not
pass the case's checks or a counter-example passes them, which catches broken regexes early.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from hindimt.checks import (
    GENERIC_CHECKS,
    CheckResult,
    PatternError,
    compile_pattern,
    run_case_checks,
    run_generic_checks,
)
from hindimt.meta import run_metadata
from hindimt.systems.base import Translator

log = logging.getLogger(__name__)

CATEGORIES = (
    "gender",
    "formality",
    "numbers",
    "negation",
    "entities",
    "idioms",
    "word_sense",
    "code_mixed",
    "questions",
    "robustness",
)
REQUIRED_KEYS = frozenset({"id", "category", "source"})
ALLOWED_KEYS = REQUIRED_KEYS | {"pair", "expect", "forbid", "skip", "note", "example", "counter"}
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
RESULTS_SCHEMA_VERSION = 1


class SuiteError(Exception):
    """One or more case files are invalid. ``errors`` holds every problem found."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__(f"{len(self.errors)} problem(s) in stress cases:\n" + "\n".join(errors))


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    source: str
    expect: tuple[str, ...] = ()
    forbid: tuple[str, ...] = ()
    skip: tuple[str, ...] = ()
    pair: str | None = None
    note: str = ""
    example: str = ""
    counter: tuple[str, ...] = ()
    file: str = ""


# --- loading and validation -----------------------------------------------------------------


def find_case_files(paths: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for path in map(Path, paths):
        if path.is_dir():
            files.extend(sorted(p for p in path.iterdir() if p.suffix in {".yaml", ".yml"}))
        elif path.is_file():
            files.append(path)
        else:
            raise SuiteError([f"{path}: no such file or directory"])
    return files


def _string_list(value: Any, where: str, key: str, errors: list[str]) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        errors.append(f"{where}: '{key}' must be a list of non-empty strings")
        return ()
    return tuple(value)


def _parse_case(raw: Any, where: str, filename: str, errors: list[str]) -> Case | None:
    if not isinstance(raw, dict):
        errors.append(f"{where}: each case must be a mapping")
        return None
    case_id = raw.get("id")
    if isinstance(case_id, str):
        where = f"{filename}:{case_id}"
    n_errors = len(errors)

    missing = REQUIRED_KEYS - raw.keys()
    if missing:
        errors.append(f"{where}: missing key(s): {', '.join(sorted(missing))}")
    unknown = raw.keys() - ALLOWED_KEYS
    if unknown:
        errors.append(f"{where}: unknown key(s): {', '.join(sorted(map(str, unknown)))}")
    if "id" in raw and not (isinstance(case_id, str) and _ID_RE.match(case_id)):
        errors.append(f"{where}: id must be lower-case letters, digits, '-' or '_'")
    category = raw.get("category")
    if "category" in raw and category not in CATEGORIES:
        errors.append(f"{where}: unknown category {category!r}")
    source = raw.get("source")
    if "source" in raw and not (isinstance(source, str) and source.strip()):
        errors.append(f"{where}: source must be a non-empty string")
    for key in ("pair", "note", "example"):
        if raw.get(key) is not None and not isinstance(raw[key], str):
            errors.append(f"{where}: '{key}' must be a string")

    expect = _string_list(raw.get("expect"), where, "expect", errors)
    forbid = _string_list(raw.get("forbid"), where, "forbid", errors)
    skip = _string_list(raw.get("skip"), where, "skip", errors)
    counter = _string_list(raw.get("counter"), where, "counter", errors)
    for pattern in expect + forbid:
        try:
            compile_pattern(pattern)
        except PatternError as exc:
            errors.append(f"{where}: {exc}")
    for name in skip:
        if name not in GENERIC_CHECKS:
            errors.append(f"{where}: cannot skip unknown check {name!r}")

    if len(errors) > n_errors:
        return None
    case = Case(
        id=case_id,
        category=category,
        source=source.strip(),
        expect=expect,
        forbid=forbid,
        skip=skip,
        pair=raw.get("pair"),
        note=raw.get("note") or "",
        example=(raw.get("example") or "").strip(),
        counter=counter,
        file=filename,
    )
    errors.extend(f"{where}: {problem}" for problem in self_test(case))
    return case if len(errors) == n_errors else None


def self_test(case: Case) -> list[str]:
    """Problems with a case's own example (must pass) and counter-examples (must fail)."""
    problems = []
    if case.example:
        failed = evaluate_case(case, case.example).failed_checks
        if failed:
            names = ", ".join(f"{c.name} ({c.detail})" if c.detail else c.name for c in failed)
            problems.append(f"example fails its own checks: {names}")
    for bad in case.counter:
        if evaluate_case(case, bad).passed:
            problems.append(f"counter-example passes every check: {bad!r}")
    return problems


def load_cases(paths: Iterable[str | Path]) -> list[Case]:
    """Load and validate every case in the given files or directories.

    Raises :class:`SuiteError` listing all problems: unknown keys, duplicate ids, unknown
    categories or macros, invalid regexes, unknown skipped checks, pairs with one case, and
    examples or counter-examples that disagree with their own case.
    """
    files = find_case_files(paths)
    if not files:
        raise SuiteError(["no .yaml case files found"])
    errors: list[str] = []
    cases: list[Case] = []
    for path in files:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            errors.append(f"{path.name}: invalid YAML: {exc}")
            continue
        if data is None:
            continue
        if not isinstance(data, list):
            errors.append(f"{path.name}: top level must be a list of cases")
            continue
        for index, raw in enumerate(data):
            case = _parse_case(raw, f"{path.name}[{index}]", path.name, errors)
            if case is not None:
                cases.append(case)

    for case_id, n in Counter(c.id for c in cases).items():
        if n > 1:
            errors.append(f"duplicate id {case_id!r} ({n} cases)")
    pairs: dict[str, list[Case]] = defaultdict(list)
    for case in cases:
        if case.pair is not None:
            pairs[case.pair].append(case)
    for pair, members in pairs.items():
        if len(members) < 2:
            errors.append(f"pair {pair!r} has only one case ({members[0].id})")
        if len({c.category for c in members}) > 1:
            errors.append(f"pair {pair!r} mixes categories")
    if errors:
        raise SuiteError(errors)
    if not cases:
        raise SuiteError(["the case files contain no cases"])
    return cases


# --- running and scoring --------------------------------------------------------------------


@dataclass
class CaseResult:
    case: Case
    output: str
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [check for check in self.checks if not check.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.case.id,
            "category": self.case.category,
            "pair": self.case.pair,
            "source": self.case.source,
            "output": self.output,
            "passed": self.passed,
            "checks": [check.to_dict() for check in self.checks],
        }


def evaluate_case(case: Case, output: str) -> CaseResult:
    checks = run_generic_checks(case.source, output, skip=case.skip)
    checks += run_case_checks(output, case.expect, case.forbid)
    return CaseResult(case, output, checks)


def run_suite(
    translator: Translator, cases: Sequence[Case], batch_size: int = 16
) -> list[CaseResult]:
    """Translate every case source in batches and score the outputs."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    outputs: list[str] = []
    for start in range(0, len(cases), batch_size):
        batch = [case.source for case in cases[start : start + batch_size]]
        translated = translator.translate(batch)
        if len(translated) != len(batch):
            raise RuntimeError(
                f"{translator.name} returned {len(translated)} outputs for {len(batch)} inputs"
            )
        outputs.extend(translated)
        log.info("%s: translated %d/%d cases", translator.name, len(outputs), len(cases))
    return [evaluate_case(case, output) for case, output in zip(cases, outputs, strict=True)]


def _rate(passed: int, total: int) -> float | None:
    return round(passed / total, 4) if total else None


def _check_kind(name: str) -> str:
    """'expect:{FUT_F}' → 'expect'; generic check names stay as they are."""
    return name.split(":", 1)[0]


def summarise(results: Sequence[CaseResult]) -> dict[str, Any]:
    """Pass rates overall, per category and per minimal pair, plus failure counts per check."""
    n_passed = sum(r.passed for r in results)
    categories: dict[str, dict[str, Any]] = {}
    for category in CATEGORIES:
        subset = [r for r in results if r.case.category == category]
        if subset:
            k = sum(r.passed for r in subset)
            categories[category] = {
                "cases": len(subset),
                "passed": k,
                "pass_rate": _rate(k, len(subset)),
            }

    by_pair: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        if r.case.pair is not None:
            by_pair[r.case.pair].append(r)
    both = sum(all(r.passed for r in members) for members in by_pair.values())

    failures: Counter[str] = Counter()
    for r in results:
        failures.update({_check_kind(c.name) for c in r.failed_checks})

    return {
        "cases": len(results),
        "passed": n_passed,
        "pass_rate": _rate(n_passed, len(results)),
        "categories": categories,
        "pairs": {
            "pairs": len(by_pair),
            "both_passed": both,
            "pass_rate": _rate(both, len(by_pair)),
        },
        "failures_by_check": dict(sorted(failures.items())),
    }


def build_results(
    translator: Translator, results: Sequence[CaseResult], **extra: Any
) -> dict[str, Any]:
    """The JSON document written by ``hindimt stress``."""
    return {
        "schema": RESULTS_SCHEMA_VERSION,
        "kind": "stress",
        "system": translator.name,
        "config": translator.config,
        "meta": {**run_metadata(), **extra},
        "summary": summarise(results),
        "cases": [r.to_dict() for r in results],
    }

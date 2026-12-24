"""The ``hindimt`` command-line interface."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import hindimt
from hindimt.checks import run_case_checks, run_generic_checks
from hindimt.suite import CATEGORIES, SuiteError, build_results, load_cases, run_suite
from hindimt.systems import CachedTranslator, Translator, available_systems, get_system

DEFAULT_CASES = Path("stress_tests")
DEFAULT_CACHE = Path(".cache/translations")
DEFAULT_STRESS_DIR = Path("results/stress")
PROMPTS = ("basic", "guided")


def _system_options(args: argparse.Namespace) -> dict[str, Any]:
    return {"prompt": args.prompt} if getattr(args, "prompt", None) else {}


def _build_system(args: argparse.Namespace, *, cache: bool) -> Translator:
    system = get_system(args.system, **_system_options(args))
    return CachedTranslator(system, args.cache_dir) if cache else system


def _print_checks(results) -> None:
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"{status}  {r.name}" + (f"  ({r.detail})" if r.detail else ""))


# --- commands -------------------------------------------------------------------------------


def cmd_systems(args: argparse.Namespace) -> int:
    for spec in available_systems():
        print(f"{spec.name:<20} {spec.description}")
    return 0


def cmd_translate(args: argparse.Namespace) -> int:
    system = _build_system(args, cache=False)
    for output in system.translate(args.text):
        print(output)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    results = run_generic_checks(args.source, args.translation, skip=args.skip)
    results += run_case_checks(args.translation, args.expect, args.forbid)
    _print_checks(results)
    return 0 if all(r.passed for r in results) else 1


def cmd_validate(args: argparse.Namespace) -> int:
    cases = load_cases(args.paths)
    counts = {c: sum(case.category == c for case in cases) for c in CATEGORIES}
    pairs = {case.pair for case in cases if case.pair}
    examples = sum(bool(case.example) for case in cases)
    counters = sum(len(case.counter) for case in cases)
    print(f"{len(cases)} cases OK ({len(pairs)} minimal pairs)")
    print(f"self-test: {examples} examples pass, {counters} counter-examples caught")
    for category, n in counts.items():
        if n:
            print(f"  {category:<12} {n}")
    return 0


def _default_out(args: argparse.Namespace) -> Path:
    stem = args.system + (f"-{args.prompt}" if args.prompt else "")
    return DEFAULT_STRESS_DIR / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', stem)}.json"


def cmd_stress(args: argparse.Namespace) -> int:
    cases = load_cases(args.cases)
    system = _build_system(args, cache=not args.no_cache)
    started = time.perf_counter()
    results = run_suite(system, cases, batch_size=args.batch_size)
    elapsed = time.perf_counter() - started

    extra: dict[str, Any] = {"elapsed_seconds": round(elapsed, 3), "batch_size": args.batch_size}
    if isinstance(system, CachedTranslator):
        extra["cache"] = {"hits": system.hits, "misses": system.misses}
    payload = build_results(system, results, **extra)
    out = Path(args.out) if args.out else _default_out(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = payload["summary"]
    print(f"{system.name}: {summary['passed']}/{summary['cases']} cases passed")
    for category, row in summary["categories"].items():
        print(f"  {category:<12} {row['passed']:>3}/{row['cases']:<3}")
    pairs = summary["pairs"]
    if pairs["pairs"]:
        print(f"  minimal pairs where both pass: {pairs['both_passed']}/{pairs['pairs']}")
    print(f"wrote {out}")
    return 0


# --- parser ---------------------------------------------------------------------------------


def _add_system_args(parser: argparse.ArgumentParser, *, prompt: bool = True) -> None:
    parser.add_argument("--system", "-s", required=True, help="registered system name")
    if prompt:
        parser.add_argument("--prompt", choices=PROMPTS, help="prompt variant (LLM systems)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hindimt", description="Behavioural stress tests for English→Hindi translation."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {hindimt.__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("systems", help="list registered translation systems")
    p.set_defaults(func=cmd_systems)

    p = sub.add_parser("translate", help="translate one or more sentences")
    _add_system_args(p)
    p.add_argument("text", nargs="+", help="English text")
    p.set_defaults(func=cmd_translate)

    p = sub.add_parser("check", help="run the checks on one source/translation pair")
    p.add_argument("source")
    p.add_argument("translation")
    p.add_argument("--expect", action="append", default=[], help="regex that must match")
    p.add_argument("--forbid", action="append", default=[], help="regex that must not match")
    p.add_argument("--skip", action="append", default=[], help="generic check to skip")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("validate", help="lint stress-case YAML files")
    p.add_argument("paths", nargs="*", default=[DEFAULT_CASES], type=Path)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("stress", help="run the stress suite against a system")
    _add_system_args(p)
    p.add_argument("--cases", nargs="+", default=[DEFAULT_CASES], type=Path)
    p.add_argument("--out", type=Path, help="results JSON (default: results/stress/<system>.json)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--no-cache", action="store_true", help="always call the system")
    p.set_defaults(func=cmd_stress)
    return parser


def _use_utf8_output() -> None:
    """Windows consoles default to a legacy code page that cannot print Devanagari."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    _use_utf8_output()
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.func(args)
    except SuiteError as exc:
        for error in exc.errors:
            print(f"error: {error}", file=sys.stderr)
        return 1
    except ValueError as exc:  # includes PatternError
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

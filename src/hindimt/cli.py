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
from hindimt.corpus import build_corpus_results, compare_runs, translate_pairs, write_outputs
from hindimt.data import load_pairs, sample_pairs
from hindimt.metrics import DEFAULT_RESAMPLES, DEFAULT_SEED, METRICS
from hindimt.prompts import PROMPTS
from hindimt.suite import CATEGORIES, SuiteError, build_results, load_cases, run_suite
from hindimt.systems import (
    CachedTranslator,
    TimedTranslator,
    Translator,
    available_systems,
    get_system,
    num_parameters,
)
from hindimt.systems.base import run_stats

DEFAULT_CASES = Path("stress_tests")
DEFAULT_CACHE = Path(".cache/translations")
DEFAULT_RESULTS = Path("results")
DEFAULT_DATA = "iitb-test"


def _system_options(args: argparse.Namespace) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if getattr(args, "prompt", None):
        options["prompt"] = args.prompt
    if getattr(args, "temperature", None) is not None:
        options["temperature"] = args.temperature
    for item in getattr(args, "option", None) or []:
        key, value = _parse_option(item)
        options[key] = value
    return options


# Options that change where a model comes from or runs, not what it outputs: kept out of labels.
_UNLABELLED_OPTIONS = {"source", "device"}


def _parse_option(item: str) -> tuple[str, Any]:
    """``num_beams=4`` → ("num_beams", 4); numbers become int/float, anything else stays text."""
    key, sep, raw = item.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"--option expects KEY=VALUE, got {item!r}")
    value: Any = raw
    for kind in (int, float):
        try:
            value = kind(raw)
            break
        except ValueError:
            continue
    return key.strip(), value


def _build_system(args: argparse.Namespace, *, cache: bool) -> tuple[Translator, TimedTranslator]:
    """The system to run, plus the timer around the model itself (inside any cache)."""
    timed = TimedTranslator(get_system(args.system, **_system_options(args)))
    return (CachedTranslator(timed, args.cache_dir) if cache else timed), timed


def _label(args: argparse.Namespace) -> str:
    """Run label: system, prompt and temperature, e.g. ``qwen2.5-1.5b-guided-t0.7``."""
    stem = args.system + (f"-{args.prompt}" if getattr(args, "prompt", None) else "")
    if getattr(args, "temperature", None) is not None:
        stem += f"-t{args.temperature:g}"
    for item in getattr(args, "option", None) or []:
        key, value = _parse_option(item)
        if key not in _UNLABELLED_OPTIONS:
            stem += f"-{key}{value}"
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", stem)


def _run_extra(system: Translator, timed: TimedTranslator, batch_size: int) -> dict[str, Any]:
    extra: dict[str, Any] = {"batch_size": batch_size, **timed.timing()}
    params = num_parameters(system)
    if params is not None:
        extra["num_parameters"] = params
    extra.update(run_stats(system))
    if isinstance(system, CachedTranslator):
        extra["cache"] = {"hits": system.hits, "misses": system.misses}
    return extra


def _write_json(payload: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")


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
    system, _ = _build_system(args, cache=False)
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


def cmd_stress(args: argparse.Namespace) -> int:
    cases = load_cases(args.cases)
    system, timed = _build_system(args, cache=not args.no_cache)
    started = time.perf_counter()
    results = run_suite(system, cases, batch_size=args.batch_size)
    extra = _run_extra(system, timed, args.batch_size)
    extra["elapsed_seconds"] = round(time.perf_counter() - started, 3)

    payload = {"label": _label(args), **build_results(system, results, **extra)}
    out = args.out or DEFAULT_RESULTS / "stress" / f"{_label(args)}.json"
    _write_json(payload, out)

    summary = payload["summary"]
    print(f"{system.name}: {summary['passed']}/{summary['cases']} cases passed")
    for category, row in summary["categories"].items():
        print(f"  {category:<12} {row['passed']:>3}/{row['cases']:<3}")
    pairs = summary["pairs"]
    if pairs["pairs"]:
        print(f"  minimal pairs where both pass: {pairs['both_passed']}/{pairs['pairs']}")
    print(f"wrote {out}")
    return 0


def _fmt_ci(row: dict[str, float]) -> str:
    return f"{row['score']:6.2f}  [{row['ci_low']:.2f}, {row['ci_high']:.2f}]"


def cmd_corpus(args: argparse.Namespace) -> int:
    pairs = sample_pairs(load_pairs(args.data), args.limit, seed=args.seed)
    system, timed = _build_system(args, cache=not args.no_cache)
    started = time.perf_counter()
    hyps = translate_pairs(system, pairs, batch_size=args.batch_size)
    extra = _run_extra(system, timed, args.batch_size)
    extra["elapsed_seconds"] = round(time.perf_counter() - started, 3)

    payload = build_corpus_results(
        system,
        pairs,
        hyps,
        dataset=str(args.data),
        limit=args.limit,
        seed=args.seed,
        resamples=args.resamples,
        **extra,
    )
    payload = {"label": _label(args), **payload}
    out = args.out or DEFAULT_RESULTS / "corpus" / f"{_label(args)}.json"
    _write_json(payload, out)
    outputs = write_outputs(out, pairs, hyps)

    print(f"{system.name} on {len(pairs)} sentences of {args.data} (95% bootstrap CI):")
    for name in METRICS:
        print(f"  {name:<7} {_fmt_ci(payload['metrics'][name])}")
    print(f"wrote {out} and {outputs}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    result = compare_runs(args.a, args.b, args.data, resamples=args.resamples, seed=args.seed)
    label_a, label_b = result["a"], result["b"]
    print(
        f"{label_b} minus {label_a} on {result['sentences']} sentences (paired bootstrap, 95% CI):"
    )
    for name, row in result["metrics"].items():
        verdict = "significant" if row["significant"] else "not significant"
        print(
            f"  {name:<7} {row['a']:6.2f} -> {row['b']:6.2f}  delta {row['delta']:+.2f}"
            f"  [{row['ci_low']:+.2f}, {row['ci_high']:+.2f}]  {verdict}"
        )
    if args.out:
        _write_json(result, args.out)
        print(f"wrote {args.out}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from hindimt.report import write_report  # matplotlib is only needed here

    written = write_report(args.results_dir, readme=args.readme if args.update_readme else None)
    for path in written:
        print(f"wrote {path}")
    return 0


# --- parser ---------------------------------------------------------------------------------


def _add_system_args(parser: argparse.ArgumentParser, *, prompt: bool = True) -> None:
    parser.add_argument("--system", "-s", required=True, help="registered system name")
    if prompt:
        parser.add_argument("--prompt", choices=PROMPTS, help="prompt variant (LLM systems)")
        parser.add_argument(
            "--temperature",
            type=float,
            help="sample at this temperature (default: greedy decoding)",
        )
    parser.add_argument(
        "--option",
        "-o",
        action="append",
        metavar="KEY=VALUE",
        help="extra system option, e.g. -o num_beams=4 or -o source=user/repo (repeatable)",
    )


def _add_run_args(parser: argparse.ArgumentParser, kind: str) -> None:
    parser.add_argument(
        "--out", type=Path, help=f"results JSON (default: results/{kind}/<label>.json)"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--no-cache", action="store_true", help="always call the system")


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
    _add_run_args(p, "stress")
    p.set_defaults(func=cmd_stress)

    p = sub.add_parser("corpus", help="BLEU/chrF/chrF++ with bootstrap CIs on a parallel test set")
    _add_system_args(p)
    p.add_argument("--data", default=DEFAULT_DATA, help="dataset name or JSONL path")
    p.add_argument("--limit", type=int, help="score a seeded random subset of this size")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="subset and bootstrap seed")
    p.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    _add_run_args(p, "corpus")
    p.set_defaults(func=cmd_corpus)

    p = sub.add_parser("compare", help="paired bootstrap between two corpus runs (b minus a)")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--data", default=DEFAULT_DATA, help="dataset the runs were scored on")
    p.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out", type=Path, help="also write the comparison as JSON")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("report", help="tables and charts from results/; optionally update README")
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--update-readme", action="store_true")
    p.add_argument("--readme", type=Path, default=Path("README.md"))
    p.set_defaults(func=cmd_report)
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
    except (ValueError, FileNotFoundError) as exc:  # ValueError includes PatternError
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:  # an optional dependency a system needs is not installed
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

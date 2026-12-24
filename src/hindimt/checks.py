"""Pass/fail checks on a single translation.

Two kinds of check exist:

* **Generic checks** run on every output (non-empty, mostly Devanagari, numbers kept,
  sensible length, no repetition loops). A stress case can skip them by name.
* **Case checks** come from a stress case: ``expect`` regexes that must all match and
  ``forbid`` regexes that must not match. Patterns may use macros written ``{NAME}``
  (see :data:`MACROS`), and both pattern and output are normalised before matching.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

from hindimt.text import (
    WORD_CHARS,
    devanagari_share,
    extract_numbers,
    normalize,
    spoken_numbers,
    words,
)

MIN_DEVANAGARI_SHARE = 0.6
LENGTH_RATIO_RANGE = (0.4, 3.0)
MAX_BIGRAM_REPEATS = 2


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


# --- generic checks -------------------------------------------------------------------------


def check_non_empty(source: str, output: str) -> CheckResult:
    ok = bool(output.strip())
    return CheckResult("non_empty", ok, "" if ok else "output is empty")


def check_script(source: str, output: str) -> CheckResult:
    share = devanagari_share(output)
    ok = share >= MIN_DEVANAGARI_SHARE
    return CheckResult("script", ok, f"{share:.0%} of letters are Devanagari")


def check_numbers(source: str, output: str) -> CheckResult:
    """Every number in the source must appear in the output, as digits or spelled out."""
    missing = Counter(extract_numbers(source)) - Counter(extract_numbers(output))
    if missing:
        missing -= Counter(spoken_numbers(output))
    if not missing:
        return CheckResult("numbers", True)
    return CheckResult("numbers", False, "missing " + ", ".join(sorted(missing.elements())))


def check_length(source: str, output: str) -> CheckResult:
    n_src = len(words(source))
    if n_src == 0:
        return CheckResult("length", True, "source has no words")
    ratio = len(words(output)) / n_src
    low, high = LENGTH_RATIO_RANGE
    return CheckResult("length", low <= ratio <= high, f"output/source word ratio {ratio:.2f}")


def check_repetition(source: str, output: str) -> CheckResult:
    tokens = [w.lower() for w in words(output)]
    counts = Counter(pairwise(tokens))
    looped = [" ".join(bigram) for bigram, n in counts.items() if n > MAX_BIGRAM_REPEATS]
    if not looped:
        return CheckResult("repetition", True)
    return CheckResult("repetition", False, "repeated bigram: " + "; ".join(looped))


GenericCheck = Callable[[str, str], CheckResult]

GENERIC_CHECKS: dict[str, GenericCheck] = {
    "non_empty": check_non_empty,
    "script": check_script,
    "numbers": check_numbers,
    "length": check_length,
    "repetition": check_repetition,
}


def run_generic_checks(source: str, output: str, skip: Iterable[str] = ()) -> list[CheckResult]:
    """Run every generic check except those named in ``skip``."""
    skip = set(skip)
    unknown = skip - GENERIC_CHECKS.keys()
    if unknown:
        raise ValueError(f"unknown generic check(s): {', '.join(sorted(unknown))}")
    output = normalize(output)
    return [check(source, output) for name, check in GENERIC_CHECKS.items() if name not in skip]


# --- case checks ----------------------------------------------------------------------------

# Python's \b fails inside Devanagari (matras are not word characters), so word edges are
# explicit lookarounds over WORD_CHARS.
_WORD_CHAR = f"[{WORD_CHARS}]"

MACROS: dict[str, str] = {
    "START": rf"(?<!{_WORD_CHAR})",
    "END": rf"(?!{_WORD_CHAR})",
    # Feminine / masculine future endings: आएगी, करूंगी, जाएंगी / आएगा, करूंगा, जाएंगे.
    "FUT_F": "(?:ूंगी|ऊंगी|ेगी|एगी|येगी|ेंगी|एंगी|येंगी|ोगी|ओगी|होगी|होंगी){END}",
    "FUT_M": "(?:ूंगा|ऊंगा|ेगा|एगा|येगा|ेंगे|एंगे|येंगे|ोगे|ओगे|होगा|होंगे){END}",
    # Progressive: रही / रहीं vs रहा / रहे.
    "PROG_F": "रही(?:ं)?{END}",
    "PROG_M": "(?:रहा|रहे){END}",
    # Past "was": थी / थीं vs था / थे.
    "PAST_F": "{START}(?:थी|थीं){END}",
    "PAST_M": "{START}(?:था|थे){END}",
    # Perfective of जाना ("went"), also the auxiliary in चली गई / चला गया.
    "WENT_F": "{START}(?:गई|गयी|गईं|गयीं){END}",
    "WENT_M": "{START}(?:गया|गए|गये){END}",
    # A standalone negation word.
    "NEG": "{START}(?:नहीं|न|ना|मत){END}",
    # Informal and formal "you".
    "TUM": ("{START}(?:तुम|तुम्हें|तुमने|तुमसे|तुमको|तुम्हारा|तुम्हारी|तुम्हारे|तू|तूने|तुझे|तुझको|तुझसे|तेरा|तेरी|तेरे){END}"),
    "AAP": "{START}(?:आप|आपको|आपने|आपसे|आपका|आपकी|आपके){END}",
}

_MACRO_REF = re.compile(r"\{([A-Z][A-Z0-9_]*)\}")
_MAX_MACRO_DEPTH = 5


class PatternError(ValueError):
    """A case pattern uses an unknown macro or is not a valid regex."""


def expand_macros(pattern: str) -> str:
    """Replace ``{NAME}`` macro references, recursively. Regex quantifiers like ``{2,3}``
    are left alone because macro names are upper-case identifiers."""

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in MACROS:
            raise PatternError(f"unknown macro {{{name}}} (known: {', '.join(MACROS)})")
        return MACROS[name]

    for _ in range(_MAX_MACRO_DEPTH):
        expanded = _MACRO_REF.sub(substitute, pattern)
        if expanded == pattern:
            return expanded
        pattern = expanded
    raise PatternError("macro expansion is nested too deeply")


@lru_cache(maxsize=1024)
def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Expand macros, normalise like an output, and compile (case-insensitive)."""
    expanded = normalize(expand_macros(pattern), collapse_whitespace=False)
    try:
        return re.compile(expanded, re.IGNORECASE)
    except re.error as exc:
        raise PatternError(f"invalid regex {pattern!r}: {exc}") from exc


_WORD_CHAR_RE = re.compile(_WORD_CHAR)


def _matched_word(text: str, match: re.Match[str]) -> str:
    """The match widened to whole words, so a matched suffix like 'एंगे' reads 'आएंगे'."""
    start, end = match.span()
    while start > 0 and _WORD_CHAR_RE.match(text[start - 1]):
        start -= 1
    while end < len(text) and _WORD_CHAR_RE.match(text[end]):
        end += 1
    return text[start:end]


def run_case_checks(
    output: str, expect: Sequence[str] = (), forbid: Sequence[str] = ()
) -> list[CheckResult]:
    """All ``expect`` patterns must match the output; no ``forbid`` pattern may match."""
    output = normalize(output)
    results = []
    for pattern in expect:
        match = compile_pattern(pattern).search(output)
        detail = f"matched {_matched_word(output, match)!r}" if match else "no match"
        results.append(CheckResult(f"expect:{pattern}", match is not None, detail))
    for pattern in forbid:
        match = compile_pattern(pattern).search(output)
        detail = f"matched {_matched_word(output, match)!r}" if match else ""
        results.append(CheckResult(f"forbid:{pattern}", match is None, detail))
    return results

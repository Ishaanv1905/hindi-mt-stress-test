"""Text helpers for Hindi output: normalisation, script share, number extraction, words.

Everything that compares Hindi strings goes through :func:`normalize` first, so that spelling
variants that do not change meaning (nukta, chandrabindu, invisible joiners) never decide
whether a check passes.
"""

from __future__ import annotations

import re
import unicodedata

NUKTA = "\u093c"
CHANDRABINDU = "\u0901"
ANUSVARA = "\u0902"
_INVISIBLE = {ord(ch): None for ch in "\u200c\u200d\ufeff"}  # ZWNJ, ZWJ, BOM

# Characters that can be part of a word. Python's \w misses Devanagari vowel signs (matras,
# category Mn/Mc), so the whole Devanagari block is added, minus the dandas (। ॥).
DEVANAGARI_WORD_CHARS = "\u0900-\u0963\u0966-\u097f"
WORD_CHARS = rf"\w{DEVANAGARI_WORD_CHARS}"

_WORD_RE = re.compile(rf"[{WORD_CHARS}]+")
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
# A comma between digits that is followed by a 2- or 3-digit group: 3,800 and 45,00,000
# (Indian grouping), but not a list such as 1,2,3.
_GROUPING_COMMA = re.compile(r"(?<=[0-9]),(?=[0-9]{2,3}(?![0-9]))")
_DIGIT_RUN = re.compile(r"[0-9]+")


def normalize(text: str, *, collapse_whitespace: bool = True) -> str:
    """Canonicalise Hindi text before matching.

    NFD, drop the nukta (ज़ → ज), chandrabindu → anusvara (हाँ → हां), remove ZWJ/ZWNJ/BOM,
    then NFC. Runs of whitespace collapse to one space unless ``collapse_whitespace`` is
    false (used for regex patterns, where spacing is the author's choice).
    """
    text = unicodedata.normalize("NFD", text)
    text = text.replace(NUKTA, "").replace(CHANDRABINDU, ANUSVARA)
    text = text.translate(_INVISIBLE)
    text = unicodedata.normalize("NFC", text)
    if collapse_whitespace:
        text = " ".join(text.split())
    return text


def is_devanagari(ch: str) -> bool:
    """True for characters in the Devanagari or Devanagari Extended blocks."""
    return "\u0900" <= ch <= "\u097f" or "\ua8e0" <= ch <= "\ua8ff"


def devanagari_share(text: str) -> float:
    """Share of alphabetic characters that are Devanagari (0.0 when there are none).

    Vowel signs are not alphabetic in Unicode, so only base letters are counted, on both the
    Devanagari and the Latin side.
    """
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(is_devanagari(ch) for ch in letters) / len(letters)


def extract_numbers(text: str) -> list[str]:
    """Digit runs in ``text``, canonicalised so that equal numbers compare equal.

    Devanagari digits become ASCII, grouping commas are removed and leading zeros dropped, so
    "3,800", "3800" and "३८००" all give ``["3800"]``. Separators such as ":" or "." split a
    number into runs ("7:45" → ``["7", "45"]``) on both sides alike.
    """
    text = text.translate(_DEVANAGARI_DIGITS)
    text = _GROUPING_COMMA.sub("", text)
    return [str(int(run)) for run in _DIGIT_RUN.findall(text)]


# Numbers a translation may spell out instead of writing digits (keys are normalised spellings,
# see :func:`normalize`). Only zero to ten: beyond that, digits are the norm in Hindi text.
NUMBER_WORDS = {
    "शून्य": 0,
    "एक": 1,
    "दो": 2,
    "तीन": 3,
    "चार": 4,
    "पांच": 5,
    "छह": 6,
    "छः": 6,
    "सात": 7,
    "आठ": 8,
    "नौ": 9,
    "दस": 10,
}
# Indian number scale words, as in "45 लाख" (4,500,000) or "दो करोड़" (20,000,000).
SCALE_WORDS = {"हजार": 1_000, "लाख": 100_000, "करोड": 10_000_000}


def spoken_numbers(text: str) -> list[str]:
    """Numbers written with words: "नौ" → ``["9"]``, "45 लाख" → ``["4500000"]``.

    Complements :func:`extract_numbers`, which only sees digits. A digit run counts here only
    when a scale word follows it.
    """
    text = _GROUPING_COMMA.sub("", normalize(text).translate(_DEVANAGARI_DIGITS))
    tokens = words(text)
    found: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        value = int(token) if token.isascii() and token.isdigit() else NUMBER_WORDS.get(token)
        scale = SCALE_WORDS.get(tokens[i + 1]) if i + 1 < len(tokens) else None
        if value is not None and scale is not None:
            found.append(str(value * scale))
            i += 2
            continue
        if value is not None and not token.isdigit():
            found.append(str(value))
        i += 1
    return found


def words(text: str) -> list[str]:
    """Split text into words, keeping Devanagari matras attached and dropping punctuation."""
    return _WORD_RE.findall(text)

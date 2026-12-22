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


def words(text: str) -> list[str]:
    """Split text into words, keeping Devanagari matras attached and dropping punctuation."""
    return _WORD_RE.findall(text)

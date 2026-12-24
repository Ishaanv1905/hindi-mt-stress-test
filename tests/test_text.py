import pytest

from hindimt.text import devanagari_share, extract_numbers, normalize, spoken_numbers, words


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ज़िंदगी", "जिंदगी"),  # nukta as a combining mark
        ("\u095b", "ज"),  # precomposed ज़ (U+095B)
        ("हाँ", "हां"),  # chandrabindu → anusvara
        ("क्\u200dष", "क्ष"),  # zero-width joiner removed
        ("\ufeffनमस्ते", "नमस्ते"),  # byte-order mark removed
        ("  वह   कल\nआएगी ", "वह कल आएगी"),  # whitespace collapsed
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_normalize_can_keep_whitespace():
    assert normalize("a  b", collapse_whitespace=False) == "a  b"


@pytest.mark.parametrize(
    ("text", "share"),
    [
        ("नमस्ते दुनिया", 1.0),
        ("hello world", 0.0),
        ("", 0.0),
        ("123 ...", 0.0),
    ],
)
def test_devanagari_share(text, share):
    assert devanagari_share(text) == share


def test_devanagari_share_mixed():
    # 2 Devanagari letters (क, ल) and 2 Latin letters; the matra is not counted.
    assert devanagari_share("कल ok") == 0.5


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("3,800 rupees", ["3800"]),
        ("३८०० रुपये", ["3800"]),
        ("45,00,000", ["4500000"]),
        ("12,345,678", ["12345678"]),
        ("1,2,3", ["1", "2", "3"]),
        ("The train leaves at 7:45 pm on 12 March.", ["7", "45", "12"]),
        ("007", ["7"]),
        ("no digits", []),
    ],
)
def test_extract_numbers(text, numbers):
    assert extract_numbers(text) == numbers


def test_words_keep_matras_and_drop_punctuation():
    assert words("वह कल आएगी। क्या?") == ["वह", "कल", "आएगी", "क्या"]
    assert words("Hello, world!") == ["Hello", "world"]


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("सुबह नौ बजे से शाम छह बजे", ["9", "6"]),
        ("पाँच किताबें", ["5"]),  # chandrabindu spelling
        ("45 लाख रुपये", ["4500000"]),
        ("दो करोड़", ["20000000"]),
        ("१२ हज़ार", ["12000"]),
        ("कमरा 12 में", []),  # plain digits are extract_numbers' job
    ],
)
def test_spoken_numbers(text, numbers):
    assert spoken_numbers(text) == numbers

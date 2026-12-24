import textwrap

import pytest

GENDER_YAML = """
- id: gender-01f
  category: gender
  pair: g01
  source: "The doctor said that she will come tomorrow."
  expect: ["{FUT_F}"]
  forbid: ["{FUT_M}"]
  note: "Feminine future."
- id: gender-01m
  category: gender
  pair: g01
  source: "The doctor said that he will come tomorrow."
  expect: ["{FUT_M}"]
  forbid: ["{FUT_F}"]
"""

NUMBERS_YAML = """
- id: numbers-01
  category: numbers
  source: "I need 500 grams of sugar, not 50."
"""

# Translations a careful system would produce, keyed by source.
GOOD = {
    "The doctor said that she will come tomorrow.": "डॉक्टर ने कहा कि वह कल आएंगी।",
    "The doctor said that he will come tomorrow.": "डॉक्टर ने कहा कि वह कल आएंगे।",
    "I need 500 grams of sugar, not 50.": "मुझे 500 ग्राम चीनी चाहिए, 50 नहीं।",
}


def write_yaml(directory, name, text):
    path = directory / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


@pytest.fixture
def cases_dir(tmp_path):
    directory = tmp_path / "stress_tests"
    directory.mkdir()
    write_yaml(directory, "gender.yaml", GENDER_YAML)
    write_yaml(directory, "numbers.yaml", NUMBERS_YAML)
    return directory

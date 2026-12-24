import pytest

from hindimt.checks import (
    GENERIC_CHECKS,
    PatternError,
    check_numbers,
    compile_pattern,
    expand_macros,
    run_case_checks,
    run_generic_checks,
)


def by_name(results):
    return {r.name: r for r in results}


# --- generic checks -------------------------------------------------------------------------


def test_good_translation_passes_every_generic_check():
    results = run_generic_checks("I bought 3,800 bricks.", "मैंने 3800 ईंटें खरीदीं।")
    assert [r.name for r in results] == list(GENERIC_CHECKS)
    assert all(r.passed for r in results), results


def test_non_empty():
    assert not by_name(run_generic_checks("Hello.", "   "))["non_empty"].passed


def test_script_fails_on_english_output():
    result = by_name(run_generic_checks("Hello there.", "Hello there."))["script"]
    assert not result.passed
    assert "0%" in result.detail


@pytest.mark.parametrize("output", ["3800 ईंटें", "३८०० ईंटें", "3,800 ईंटें"])
def test_numbers_accept_equivalent_forms(output):
    assert by_name(run_generic_checks("3,800 bricks", output))["numbers"].passed


def test_numbers_report_what_is_missing():
    result = by_name(run_generic_checks("I need 500 grams, not 50.", "मुझे 500 ग्राम चाहिए।"))
    assert not result["numbers"].passed
    assert "50" in result["numbers"].detail


def test_numbers_compare_as_multisets():
    result = by_name(run_generic_checks("50 and 50", "50 और"))["numbers"]
    assert not result.passed


def test_length_ratio():
    source = "one two three four five six seven eight nine ten"
    assert not by_name(run_generic_checks(source, "एक"))["length"].passed
    assert by_name(run_generic_checks(source, "एक दो तीन चार पांच छह सात आठ"))["length"].passed


def test_repetition_allows_two_and_fails_three():
    twice = "मैं घर गया, मैं घर गया"
    thrice = "मैं घर मैं घर मैं घर"
    assert by_name(run_generic_checks("I went home.", twice))["repetition"].passed
    result = by_name(run_generic_checks("I went home.", thrice))["repetition"]
    assert not result.passed
    assert "मैं घर" in result.detail


def test_skip_and_unknown_skip():
    names = [r.name for r in run_generic_checks("Hi.", "Hi.", skip=["script"])]
    assert "script" not in names
    with pytest.raises(ValueError, match="nope"):
        run_generic_checks("Hi.", "Hi.", skip=["nope"])


# --- macros and case checks -----------------------------------------------------------------


def matches(pattern, text):
    return compile_pattern(pattern).search(text) is not None


@pytest.mark.parametrize("text", ["वह कल आएगी।", "वे कल आएंगी", "मैं करूंगी", "वह आयेगी"])
def test_fut_f(text):
    assert matches("{FUT_F}", text)
    assert not matches("{FUT_M}", text)


@pytest.mark.parametrize("text", ["वह कल आएगा।", "वे कल आएंगे", "मैं करूंगा"])
def test_fut_m(text):
    assert matches("{FUT_M}", text)
    assert not matches("{FUT_F}", text)


def test_words_that_only_look_like_future_endings_do_not_match():
    assert not matches("{FUT_F}", "ज़िंदगी अच्छी है")
    assert not matches("{FUT_M}", "आगे बढ़ो, वे लगे रहे")


def test_end_of_word_lookahead():
    assert not matches("{FUT_F}", "आएगीनहीं")  # ending must close the word
    assert matches("{FUT_F}", 'उसने कहा "आएगी"')


def test_progressive():
    assert matches("{PROG_F}", "वह पुल की जांच कर रही है")
    assert matches("{PROG_F}", "वे जा रहीं")
    assert matches("{PROG_M}", "वह जा रहा है")
    assert not matches("{PROG_M}", "वह जा रही है")


def test_tum_and_aap_are_whole_words():
    assert matches("{TUM}", "तुम कहां जा रहे हो?")
    assert matches("{TUM}", "यह तुम्हारा है")
    assert not matches("{TUM}", "तुमुल कोलाहल")
    assert matches("{AAP}", "आपका ऑर्डर तैयार है")
    assert not matches("{AAP}", "मुझे आपत्ति है")


def test_patterns_are_normalised_like_outputs():
    assert matches("हाँ", "हां, ठीक है")
    assert matches("ज़रूर", "जरूर")


def test_regex_quantifiers_are_not_macros():
    assert expand_macros("a{2,3}") == "a{2,3}"


@pytest.mark.parametrize(("pattern", "message"), [("{NOPE}", "unknown macro"), ("(", "invalid")])
def test_bad_patterns_raise(pattern, message):
    with pytest.raises(PatternError, match=message):
        compile_pattern(pattern)


def test_case_checks_expect_and_forbid():
    out = "डॉक्टर ने कहा कि वह कल आएंगी।"
    results = run_case_checks(out, expect=["{FUT_F}"], forbid=["{FUT_M}"])
    assert [r.name for r in results] == ["expect:{FUT_F}", "forbid:{FUT_M}"]
    assert all(r.passed for r in results)

    wrong = run_case_checks("डॉक्टर ने कहा कि वह कल आएंगे।", expect=["{FUT_F}"], forbid=["{FUT_M}"])
    assert [r.passed for r in wrong] == [False, False]
    assert "आएंगे" in wrong[1].detail


def test_past_went_and_neg_macros():
    assert matches("{PAST_F}", "वह तैयार थी।")
    assert matches("{PAST_M}", "वह तैयार थे।")
    assert not matches("{PAST_M}", "वह थका हुआ है")  # था only as a whole word
    assert matches("{WENT_F}", "वह घर चली गईं")
    assert matches("{WENT_M}", "वह घर चला गया")
    assert not matches("{WENT_F}", "मैकेनिक देर से आई")  # आई is not गई
    assert matches("{NEG}", "तार को मत छुओ")
    assert matches("{NEG}", "न तो रवि")
    assert not matches("{NEG}", "नहाना और नमक")


@pytest.mark.parametrize(
    ("source", "output"),
    [
        ("The flat costs 45,00,000 rupees.", "इस फ्लैट की कीमत 45 लाख रुपये है।"),
        ("Open from 9 am to 6 pm.", "सुबह नौ बजे से शाम छह बजे तक खुला है।"),
        ("It costs 2,00,00,000 rupees.", "इसकी कीमत दो करोड़ रुपये है।"),
    ],
)
def test_numbers_may_be_spelled_out(source, output):
    assert check_numbers(source, output).passed


def test_spelled_out_numbers_must_still_match():
    result = check_numbers("Open from 9 am to 6 pm.", "सुबह नौ बजे से शाम सात बजे तक।")
    assert not result.passed
    assert result.detail == "missing 6"

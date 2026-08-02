"""Uses the real bundled wordlist (resources/dictionaries/urdu_words.txt) -
not a fixture/mock - since the whole point is to catch real encoding or
lookup problems against the actual shipped file."""

from app.core.urdu_dictionary import is_known_word, load_wordlist, split_word, suggest_corrections


def test_wordlist_loads_and_has_real_content():
    words = load_wordlist()
    assert len(words) > 100_000


def test_common_word_is_known():
    assert is_known_word("اور") is True  # "and" - about as common as Urdu gets


def test_gibberish_is_not_known():
    assert is_known_word("ऴिज़्ठक़ॴ") is False


def test_trailing_urdu_punctuation_is_stripped_before_lookup():
    assert is_known_word("اور۔") is True
    assert is_known_word("اور،") is True
    assert is_known_word("اور؟") is True


def test_extra_words_are_treated_as_known():
    assert is_known_word("فلاںخانقاہی", extra_words=frozenset()) is False
    assert is_known_word("فلاںخانقاہی", extra_words=frozenset({"فلاںخانقاہی"})) is True


def test_pure_punctuation_token_is_not_flagged():
    assert is_known_word("۔") is True
    assert is_known_word("") is True


# --- split_word ---


def test_split_word_separates_trailing_punctuation():
    assert split_word("اور۔") == ("", "اور", "۔")


def test_split_word_separates_leading_and_trailing_punctuation():
    assert split_word("«اور»") == ("«", "اور", "»")


def test_split_word_pure_punctuation_has_empty_core():
    assert split_word("۔") == ("۔", "", "")


def test_split_word_plain_word_has_no_punctuation():
    assert split_word("اور") == ("", "اور", "")


# --- suggest_corrections ---


def test_suggest_corrections_finds_close_match_for_typo():
    # "اوور" - a plausible one-letter typo of the common word "اور" (and).
    assert "اور" in suggest_corrections("اوور")


def test_suggest_corrections_includes_matching_extra_word():
    # Devanagari, not Urdu script at all - shares no characters with anything
    # in the base wordlist, so it can only show up via extra_words.
    word = "ऴिज़्ठक़ॴ"
    assert suggest_corrections(word, extra_words=frozenset()) == []
    assert suggest_corrections(word, extra_words=frozenset({word})) == [word]


def test_suggest_corrections_empty_for_pure_punctuation():
    assert suggest_corrections("۔") == []


def test_suggest_corrections_strips_punctuation_before_matching():
    with_punct = suggest_corrections("اور۔")
    without_punct = suggest_corrections("اور")
    assert with_punct == without_punct

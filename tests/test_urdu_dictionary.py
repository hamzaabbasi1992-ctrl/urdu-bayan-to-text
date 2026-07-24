"""Uses the real bundled wordlist (resources/dictionaries/urdu_words.txt) -
not a fixture/mock - since the whole point is to catch real encoding or
lookup problems against the actual shipped file."""

from app.core.urdu_dictionary import is_known_word, load_wordlist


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

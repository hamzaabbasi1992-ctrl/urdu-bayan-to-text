"""Uses the real bundled wordlist (resources/dictionaries/urdu_words.txt) -
not a fixture/mock - since the whole point is to catch real encoding or
lookup problems against the actual shipped file."""

import difflib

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


def test_suggest_corrections_catches_multiple_homophone_substitutions(monkeypatch):
    """Regression test for a real gap: plain spelling-similarity (difflib on
    raw characters) alone can miss a word with more than one homophone-class
    letter substitution (see _PHONETIC_NORMALIZE) - each swap only costs a
    little individually, but the total can drop below the 0.6 cutoff even
    though the word is a phonetically exact match. "حضرت" (hazrat, ح+ض) vs a
    simulated mishearing "ہزرت" (ہ+ز) scores only 0.5 on raw spelling -
    verified via codepoints (not trusted on sight - hand-typing/transcribing
    RTL text has already caused real bugs in this codebase): ح=U+062D,
    ض=U+0636, ر=U+0631, ت=U+062A vs ہ=U+06C1, ز=U+0632, ر=U+0631, ت=U+062A.

    Uses a small monkeypatched wordlist rather than the real ~150k-word one:
    the real dictionary contains many other words in this exact phonetic
    neighborhood (every combination of ح/ہ, ض/ذ/ض/ظ, ط/ت that happens to be a
    real word), which would make this test's outcome depend on how crowded
    that neighborhood happens to be rather than on the behavior actually
    under test.
    """
    correct = "حضرت"
    misheard = "ہزرت"
    monkeypatch.setattr("app.core.urdu_dictionary.load_wordlist", lambda: frozenset({correct}))

    assert difflib.get_close_matches(misheard, [correct], cutoff=0.6) == []  # proves the raw-spelling gap exists
    assert suggest_corrections(misheard) == [correct]


def test_suggest_corrections_keeps_every_word_sharing_a_phonetic_key(monkeypatch):
    """Regression test for a bug caught while writing the test above: an
    earlier version of the phonetic pass built a plain {key: word} dict,
    which silently dropped every word but one whenever two real dictionary
    words collapsed to the same phonetic key - common, since several real
    spellings can share one phonetic form (see _PHONETIC_NORMALIZE). Two
    words that both phonetically collapse to "ہزرت" must both still be
    offered, not just whichever happened to win the dict collision."""
    word_a = "حضرت"  # ح+ض -> ہ+ز
    word_b = "ہزرط"  # ط -> ت, already-canonical ہ+ز
    monkeypatch.setattr("app.core.urdu_dictionary.load_wordlist", lambda: frozenset())

    result = suggest_corrections("ہزرت", extra_words=frozenset({word_a, word_b}))

    assert word_a in result
    assert word_b in result

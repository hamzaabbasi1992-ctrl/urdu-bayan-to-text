"""Uses the real bundled Quran text (resources/quran/) - not a fixture/mock,
same reasoning as test_urdu_dictionary.py: the whole point is to catch real
encoding/lookup problems against the actual shipped file, and to guard
against a wrong verse count or corrupted text ever being bundled since this
one deals with sacred text where an error is worse than most bugs.
"""

from __future__ import annotations

from app.core.quran_reference import (
    _candidate_tally,
    find_quran_match,
    load_surah_names,
    load_verses,
    normalize_arabic,
)


def test_verse_count_matches_the_standard_universally_agreed_count():
    assert len(load_verses()) == 6236


def test_surah_names_has_all_114_surahs():
    names = load_surah_names()
    assert len(names) == 114
    assert names[1] == "al-Fatihah"
    assert names[114] == "an-Nas"


def test_al_baqarah_282_is_the_longest_verse():
    """Well-known fact about the Quran, checkable without hand-typing any
    Arabic text into this test (unreliable - see quran_reference.py's own
    comment on the same risk for the diacritics regex): the "verse of debt"
    (al-Baqarah 2:282) is famously the single longest ayah in word count -
    not to be confused with Ayat al-Kursi (2:255), which is well-known for
    its virtue, not its length."""
    verses = load_verses()
    longest = max(verses, key=lambda v: len(v.normalized_words))
    assert (longest.surah, longest.ayah) == (2, 282)


def test_an_nas_has_six_verses():
    an_nas_verses = [v.ayah for v in load_verses() if v.surah == 114]
    assert an_nas_verses == [1, 2, 3, 4, 5, 6]


def test_every_surah_has_at_least_one_verse():
    surahs_present = {v.surah for v in load_verses()}
    assert surahs_present == set(range(1, 115))


# --- normalize_arabic ---


def test_normalize_arabic_strips_diacritics():
    diacritized = "بِسْمِ ٱللَّهِ"
    assert "ً" not in normalize_arabic(diacritized)  # no fatha etc. left
    assert "ِ" not in normalize_arabic(diacritized)  # no kasra left


def test_normalize_arabic_unifies_urdu_heh_goal_with_arabic_heh():
    """Regression test for a real false positive found via a live-transcript
    audit: Urdu conventionally spells Allah's final letter with U+06C1
    (heh goal) while the Quran reference text uses standard Arabic U+0647
    (heh) - without this mapping, a perfectly correct Bismillah got flagged
    as a Quran mismatch on every single occurrence throughout a real
    ~1300-segment lecture transcript. The two strings below were verified
    character-by-character (hex codepoints) after writing them, not trusted
    on sight - hand-typing RTL text has already caused real bugs in this
    codebase, precisely the kind this test exists to catch."""
    urdu_spelling = "اللہ"  # الله with U+06C1 heh goal
    arabic_spelling = "الله"  # الله with U+0647 standard heh
    assert normalize_arabic(urdu_spelling) == normalize_arabic(arabic_spelling)


def test_normalize_arabic_unifies_alef_variants():
    assert normalize_arabic("آأإٱ") == "اااا"


def test_normalize_arabic_unifies_yeh_variants():
    assert normalize_arabic("ی") == normalize_arabic("ي")


def test_normalize_arabic_is_idempotent_on_already_plain_text():
    plain = "الحمد لله رب العالمين"
    assert normalize_arabic(plain) == plain


# --- find_quran_match ---


def _plain(text: str) -> str:
    return normalize_arabic(text)


def test_detects_single_wrong_word_in_a_long_verse():
    verse = next(v for v in load_verses() if v.surah == 2 and v.ayah == 255)
    words = _plain(verse.text).split()
    words[5] = "غلط"  # corrupt one word, simulating a misrecognition
    match = find_quran_match(" ".join(words))

    assert match is not None
    assert (match.surah, match.ayah) == (2, 255)
    assert match.score > 0.9


def test_exact_correct_quote_is_not_flagged():
    verse = next(v for v in load_verses() if v.surah == 2 and v.ayah == 255)
    assert find_quran_match(_plain(verse.text)) is None


def test_exact_quote_with_original_diacritics_and_pause_marks_is_not_flagged():
    """Regression test: the fully-diacritized reference text itself (as
    would end up in a segment right after accepting this exact fix once)
    contains standalone pause-mark tokens (e.g. a lone "ۚ") that
    normalize to an empty string - these must be excluded consistently on
    both sides of the no-op comparison, or a segment that's already exactly
    correct would get flagged forever after being fixed once."""
    verse = next(v for v in load_verses() if v.surah == 2 and v.ayah == 255)
    assert find_quran_match(verse.text) is None


def test_unrelated_urdu_sentence_is_not_flagged():
    generic = "آج موسم بہت اچھا ہے اور ہم سب خوش ہیں"
    assert find_quran_match(generic) is None


def test_short_text_below_word_threshold_is_not_flagged():
    assert find_quran_match("الحمد للہ") is None


def test_empty_text_is_not_flagged():
    assert find_quran_match("") is None


def test_candidate_tally_counts_a_repeated_word_only_once():
    """Regression test for an audit finding: a distinctive word repeated in
    the line (e.g. dhikr-style repetition) used to count multiple times
    toward the same verse's tally, inflating it - _MIN_SHARED_WORDS is meant
    to gate on distinct shared words, not raw token count."""
    verse = next(v for v in load_verses() if v.surah == 1 and v.ayah == 2)
    distinctive_word = next(w for w in verse.normalized_words if len(w) >= 5)

    tally_once = _candidate_tally([distinctive_word])
    tally_repeated = _candidate_tally([distinctive_word] * 5)

    assert tally_once == tally_repeated


def test_match_span_can_be_used_to_replace_only_the_quoted_words():
    """The right-click quick-fix (TranscriptView._apply_quran_correction)
    depends on start/end indexing into the same text.split() the caller
    used - verify that contract directly."""
    verse = next(v for v in load_verses() if v.surah == 2 and v.ayah == 255)
    words = _plain(verse.text).split()
    words[3] = "غلط"
    prefixed = ["اردو", "تبصرہ"] + words  # simulate Urdu commentary before the quote
    match = find_quran_match(" ".join(prefixed))

    assert match is not None
    assert match.start >= 2  # doesn't swallow the Urdu commentary words
    assert match.end - match.start >= len(words) - 2  # covers essentially the whole verse

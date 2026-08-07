"""Base Urdu vocabulary check: a real, bundled wordlist used purely as an
advisory "not found in the dictionary" signal - never as a correctness
verdict, and never touches the transcript itself.

Source: github.com/urduhack/urdu-words (words.txt, MIT licensed, ~150,000
words credited to the Center for Language Engineering). Some entries in
that file are underscore-joined compound phrases (e.g. "عرش_علا") rather
than single words - those simply never match a single recognized token, so
effective single-word coverage is somewhat less than the raw line count
implies. Not a bug, just a known limitation worth knowing about.

Deliberately NOT part of Settings.decoding_fingerprint(): this is a
display-time signal computed after decoding, not a decoding parameter -
adding it there would invalidate every existing real checkpoint's stored
hash for no reason (see the near-miss this session that this exact
distinction was written to prevent).
"""

from __future__ import annotations

import difflib
import functools

from app.bootstrap import app_root

# Stripped from each token's edges before dictionary lookup - Whisper's own
# output punctuation (Urdu/Arabic sentence marks) plus common Latin/ASCII
# punctuation, so "لفظ۔" is checked as "لفظ".
_PUNCTUATION = "۔،؟!.,?;:\"'()[]{}«»…"

# Letter groups that are spelled differently but pronounced identically (or
# near-identically) in standard Urdu - inherited from Arabic/Persian, where
# each letter had a distinct sound Urdu doesn't preserve. This is a classic,
# well-documented source of Urdu spelling mistakes even for native speakers,
# and exactly where Whisper's *acoustic* misrecognitions land too - it hears
# the right sound but the wrong letter is the one that ends up on the page.
# Used only to *rank suggestions* below, never to decide is_known_word() -
# collapsing these could turn a genuinely wrong word into a false "known"
# match, which is a correctness risk this dictionary check must not take.
# ح/ق are included for suggestion purposes even though careful Arabic-
# influenced pronunciation (relevant in this app's Islamic-lecture context)
# does distinguish them from ہ/ک - a wrong extra suggestion is harmless and
# dismissible, a missed one isn't.
_PHONETIC_NORMALIZE = str.maketrans(
    {
        "ص": "س",  # suad -> seen
        "ث": "س",  # se -> seen
        "ذ": "ز",  # zaal -> ze
        "ض": "ز",  # zuad -> ze
        "ظ": "ز",  # zoe -> ze
        "ط": "ت",  # toe -> te
        "ح": "ہ",  # bari he -> choti he
        "ق": "ک",  # qaf -> kaf
    }
)


def _phonetic_key(word: str) -> str:
    return word.translate(_PHONETIC_NORMALIZE)


def _wordlist_path():
    return app_root() / "resources" / "dictionaries" / "urdu_words.txt"


@functools.lru_cache(maxsize=1)
def load_wordlist() -> frozenset[str]:
    """The base wordlist, loaded once and cached for the process lifetime.

    A single-entry lru_cache rather than ModelManager's lock+key class:
    there's only ever one file (no varying cache key), and this is only
    ever called from the GUI thread (TranscriptView rendering), unlike the
    model cache which the transcription worker thread also hits.
    """
    path = _wordlist_path()
    if not path.exists():
        return frozenset()
    with path.open(encoding="utf-8") as f:
        return frozenset(line.strip() for line in f if line.strip())


def split_word(word: str) -> tuple[str, str, str]:
    """Split into (leading punctuation, core, trailing punctuation), e.g.
    "لفظ۔" -> ("", "لفظ", "۔"). Used both for dictionary lookup (which only
    cares about the core) and for word replacement (which needs to keep the
    surrounding punctuation the model attached to the token)."""
    core = word.strip(_PUNCTUATION).strip()
    if not core:
        return word, "", ""
    start = word.index(core)
    return word[:start], core, word[start + len(core):]


def _normalize(word: str) -> str:
    return split_word(word)[1]


def is_known_word(word: str, extra_words: frozenset[str] = frozenset()) -> bool:
    """True if `word` (after stripping edge punctuation) is in the base
    wordlist or in `extra_words` (a caller-supplied whitelist - see
    Settings.effective_dictionary_extra_words, which folds in the user's
    own Islamic-terms and custom-dictionary entries so those are never
    flagged just for not being in the base file).
    """
    normalized = _normalize(word)
    if not normalized:
        return True  # nothing left to check (pure punctuation/whitespace) - not a word to flag
    return normalized in load_wordlist() or normalized in extra_words


def suggest_corrections(word: str, extra_words: frozenset[str] = frozenset(), limit: int = 5) -> list[str]:
    """Best-effort spelling suggestions for `word`, ranked by similarity,
    drawn from the base wordlist plus the user's own extra words. Purely a
    convenience for the review UI's right-click "replace with" menu - like
    the rest of this module, advisory only; nothing is ever applied without
    the user explicitly picking a suggestion.

    Two passes: a plain spelling-similarity pass (as before), plus a
    phonetic pass that compares homophone-collapsed forms (see
    _PHONETIC_NORMALIZE) - this catches/ranks-higher the specific case a
    single-letter difflib comparison can miss or under-rank: a word with
    more than one homophone-letter substitution, where each individual swap
    only costs a little spelling-similarity but the total can drop the raw
    ratio below the cutoff even though the word is phonetically an exact
    match. Spelling matches are listed first (unchanged ranking from
    before), phonetic-only matches appended after.
    """
    core = _normalize(word)
    if not core:
        return []
    candidates = load_wordlist() | extra_words
    # Cheap length pre-filter before difflib's SequenceMatcher, so a
    # right-click doesn't score all ~150k dictionary entries every time.
    nearby = [c for c in candidates if abs(len(c) - len(core)) <= 2]

    spelling_matches = difflib.get_close_matches(core, nearby, n=limit, cutoff=0.6)

    # A dict keyed by phonetic form would silently drop every candidate but
    # one whenever two real dictionary words collapse to the same phonetic
    # key (common - see _PHONETIC_NORMALIZE's letter groups) - a list per
    # key keeps every original spelling in play instead of losing all but
    # an arbitrary survivor.
    phonetic_index: dict[str, list[str]] = {}
    for c in nearby:
        phonetic_index.setdefault(_phonetic_key(c), []).append(c)
    phonetic_hits = difflib.get_close_matches(_phonetic_key(core), list(phonetic_index), n=limit, cutoff=0.6)

    merged = list(spelling_matches)
    for key in phonetic_hits:
        for candidate in phonetic_index[key]:
            if candidate not in merged:
                merged.append(candidate)
    return merged[:limit]

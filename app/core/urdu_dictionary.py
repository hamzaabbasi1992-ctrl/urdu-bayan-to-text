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
    """
    core = _normalize(word)
    if not core:
        return []
    candidates = load_wordlist() | extra_words
    # Cheap length pre-filter before difflib's SequenceMatcher, so a
    # right-click doesn't score all ~150k dictionary entries every time.
    nearby = [c for c in candidates if abs(len(c) - len(core)) <= 2]
    return difflib.get_close_matches(core, nearby, n=limit, cutoff=0.6)

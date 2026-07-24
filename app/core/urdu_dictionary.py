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


def _normalize(word: str) -> str:
    return word.strip(_PUNCTUATION).strip()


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

"""Advisory Quran-quotation check: fuzzy-matches a segment's text against
the Quran's actual text to catch a specific, common class of transcription
error - a single misrecognized word inside an otherwise-correct Quranic
ayat, which a generic dictionary/confidence check can miss entirely (every
individual word in a misquoted ayat can still be a real Urdu/Arabic word,
just not the *right* one for that verse).

Unlike the dictionary check (app.core.urdu_dictionary), this one has a real
ground truth to compare against: the Quran's text is fixed, so - unlike
free-form speech - we know exactly what a given ayat is supposed to say.
Still advisory only, same as every other signal in this app: a plain-text
transcript will naturally lack the diacritics/pause marks of the reference
text (normalized away below before comparing, see normalize_arabic), and a
partial or paraphrased quote can legitimately differ from the full verse -
a "mismatch" is a prompt to double-check against the audio, never a
verdict, and nothing here ever rewrites the transcript on its own.

Scoped to a single segment's text at a time - a Quranic quote split across
two consecutive Whisper segments (segmentation isn't verse-aware) won't be
caught. A known limitation, not a bug: segments are usually a full
sentence/phrase already (same scope the dictionary and confidence checks
work at), and stitching neighboring segments together reliably would need
segment-boundary heuristics this module deliberately stays out of.

Also weakest on very short ayat (a handful of words, e.g. Surah al-Ikhlas'
"قل هو الله احد"): the candidate lookup requires several shared distinctive
words as signal (see _MIN_SHARED_WORDS) to avoid false-flagging any generic
Urdu sentence that happens to share a common religious word, and a short
verse simply may not have enough words left once the misrecognized one is
excluded. Deliberately left this way rather than lowering the threshold -
that would trade rarer real misses on short verses for frequent false
positives on ordinary Islamic phrasing throughout the transcript.

Quran text source: github.com/semarketir/quranjson (MIT licensed), itself
derived from Tanzil.net's Uthmani text - 6236 verses across 114 surahs,
matching the standard, universally-agreed verse count (spot-checked here
against Ayat al-Kursi 2:255 and other well-known verses before bundling).
"""

from __future__ import annotations

import dataclasses
import difflib
import functools
import re

from app.bootstrap import app_root

# Arabic diacritics (harakat), the superscript alef, and the Quranic
# annotation/pause marks (e.g. ۖ ۗ ۚ) used in Uthmani-script text - none of
# these ever appear in a plain ASR transcript, so they must be stripped
# before comparing rather than treated as a real difference.
_DIACRITICS_RE = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ࣓-ࣿ]")
_TATWEEL_RE = re.compile(r"ـ")
_PUNCTUATION_RE = re.compile(r"[،؛؟٪-٬۔.,!?;:\"'()\[\]{}«»…]")

# Letterform variants that are orthographically different but represent the
# same sound and are routinely typed/recognized interchangeably between
# Arabic and Urdu conventions (e.g. Farsi/Urdu yeh vs Arabic yeh) - mapped
# to one canonical form purely for comparison, never shown to the user.
_CHAR_NORMALIZE = str.maketrans(
    {
        "آ": "ا",  # آ -> ا
        "أ": "ا",  # أ -> ا
        "إ": "ا",  # إ -> ا
        "ٱ": "ا",  # ٱ (alef wasla) -> ا
        "ی": "ي",  # ی -> ي
        "ة": "ه",  # ة -> ه
        "ؤ": "و",  # ؤ -> و
        "ئ": "ي",  # ئ -> ي
        "ء": "",  # bare hamza ء -> dropped
        "ہ": "ه",  # Urdu "heh goal" ہ (used for the final letter of Allah/اللہ in Urdu orthography) -> Arabic heh ه
    }
)

# Below this length, an Arabic word (mostly connectors: من, في, لا, ...) is
# common to nearly every verse and useless as a signal for narrowing down
# candidates - a precision/performance filter for the index below, not a
# judgment about the word itself.
_MIN_INDEX_WORD_LEN = 3
_MIN_SHARED_WORDS = 3
_MIN_MATCH_RATIO = 0.72
_MAX_CANDIDATES = 8


def _quran_path():
    return app_root() / "resources" / "quran" / "quran_reference.txt"


def _surah_names_path():
    return app_root() / "resources" / "quran" / "surah_names.txt"


def normalize_arabic(text: str) -> str:
    """Strip diacritics/pause marks and unify letterform variants so a
    plain-text ASR transcript and the fully-diacritized reference text can
    be compared fairly. Never used to alter anything shown to the user -
    comparison only."""
    text = _DIACRITICS_RE.sub("", text)
    text = _TATWEEL_RE.sub("", text)
    return text.translate(_CHAR_NORMALIZE)


def _normalize_word(word: str) -> str:
    return _PUNCTUATION_RE.sub("", normalize_arabic(word))


@dataclasses.dataclass(frozen=True, slots=True)
class Verse:
    surah: int
    ayah: int
    text: str  # original, fully diacritized reference text
    normalized_words: tuple[str, ...]


@functools.lru_cache(maxsize=1)
def load_verses() -> tuple[Verse, ...]:
    """The bundled Quran text, loaded once and cached for the process
    lifetime - same lru_cache pattern as urdu_dictionary.load_wordlist(),
    for the same reason (a single fixed file, no varying cache key, only
    ever called from the GUI thread)."""
    path = _quran_path()
    if not path.exists():
        return ()
    verses = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            surah_s, ayah_s, text = line.split("|", 2)
            words = tuple(w for w in (_normalize_word(w) for w in text.split()) if w)
            verses.append(Verse(int(surah_s), int(ayah_s), text, words))
    return tuple(verses)


@functools.lru_cache(maxsize=1)
def load_surah_names() -> dict[int, str]:
    path = _surah_names_path()
    if not path.exists():
        return {}
    names: dict[int, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            num_s, name = line.split("|", 1)
            names[int(num_s)] = name
    return names


@functools.lru_cache(maxsize=1)
def _word_index() -> dict[str, tuple[int, ...]]:
    """word -> verse indices (into load_verses()) containing it - a cheap
    prefilter so a segment only gets compared against a handful of
    plausible candidate verses instead of all 6236, every time. Same
    reasoning as urdu_dictionary.suggest_corrections()'s length prefilter
    before difflib."""
    index: dict[str, list[int]] = {}
    for verse_idx, verse in enumerate(load_verses()):
        seen: set[str] = set()
        for word in verse.normalized_words:
            if len(word) < _MIN_INDEX_WORD_LEN or word in seen:
                continue
            seen.add(word)
            index.setdefault(word, []).append(verse_idx)
    return {word: tuple(indices) for word, indices in index.items()}


@dataclasses.dataclass(frozen=True, slots=True)
class QuranMatch:
    start: int  # index into text.split() - inclusive
    end: int  # index into text.split() - exclusive
    surah: int
    ayah: int
    reference_text: str
    score: float


def _best_alignment(normalized_words: list[str], verse: Verse) -> tuple[int, int, float] | None:
    """Where in `normalized_words` this verse most plausibly appears, and
    how well it matches there. Anchors on the words shared with the verse,
    then tries a few small trims around that anchor range - absorbing a
    little Urdu commentary bleeding into the edges - and keeps whichever
    span scores highest against the verse via difflib's ratio."""
    verse_word_set = set(verse.normalized_words)
    anchor_positions = [i for i, w in enumerate(normalized_words) if w in verse_word_set]
    if not anchor_positions:
        return None

    window_start = max(0, min(anchor_positions) - 2)
    window_end = min(len(normalized_words), max(anchor_positions) + 3)

    spans = {(window_start, window_end)}
    for trim in (1, 2):
        spans.add((min(window_start + trim, window_end), window_end))
        spans.add((window_start, max(window_end - trim, window_start)))

    best_score = 0.0
    best_span: tuple[int, int] | None = None
    for start, end in spans:
        if end <= start:
            continue
        # Drop empty tokens (a word that was pure diacritics/a pause mark,
        # e.g. a standalone "ۚ" - see find_quran_match's no-op check for why
        # these must be excluded here too) before scoring, so they don't
        # count as spurious mismatches against the verse's own word list,
        # which never contains them (load_verses() filters them at load time).
        span_words = [w for w in normalized_words[start:end] if w]
        ratio = difflib.SequenceMatcher(a=verse.normalized_words, b=span_words).ratio()
        if ratio > best_score:
            best_score = ratio
            best_span = (start, end)

    if best_span is None:
        return None
    return best_span[0], best_span[1], best_score


def _candidate_tally(normalized_words: list[str]) -> dict[int, int]:
    """How many distinct shared words each verse has in common with
    `normalized_words` - a precision/performance filter for narrowing 6236
    verses down to a handful worth actually scoring (see _best_alignment).

    set(), not the raw list: _MIN_SHARED_WORDS means "this many distinct
    words in common", not "this many word tokens" - without this, a word
    repeated in the line (dhikr-style repetition, e.g. "سبحان اللہ سبحان
    اللہ") would count multiple times toward the same verse's tally,
    potentially pulling in a candidate on an inflated count rather than a
    genuine number of shared distinct words.
    """
    index = _word_index()
    tally: dict[int, int] = {}
    for word in set(normalized_words):
        if len(word) < _MIN_INDEX_WORD_LEN:
            continue
        for verse_idx in index.get(word, ()):
            tally[verse_idx] = tally.get(verse_idx, 0) + 1
    return tally


def find_quran_match(text: str) -> QuranMatch | None:
    """Best-effort check for whether `text` contains a Quranic quotation
    that doesn't quite match the real verse - e.g. one misrecognized word
    in an otherwise-correct ayat. Returns None if nothing resembles a verse
    closely enough, or if the closest match is already identical once
    normalized (nothing to flag) - same "don't flag a no-op" philosophy as
    app.core.ai_review.
    """
    words = text.split()
    if len(words) < _MIN_SHARED_WORDS:
        return None
    normalized_words = [_normalize_word(w) for w in words]

    tally = _candidate_tally(normalized_words)
    candidates = sorted(
        (idx for idx, count in tally.items() if count >= _MIN_SHARED_WORDS),
        key=lambda idx: tally[idx],
        reverse=True,
    )[:_MAX_CANDIDATES]
    if not candidates:
        return None

    verses = load_verses()
    best: tuple[int, int, float, Verse] | None = None
    for verse_idx in candidates:
        verse = verses[verse_idx]
        alignment = _best_alignment(normalized_words, verse)
        if alignment is None:
            continue
        start, end, score = alignment
        if best is None or score > best[2]:
            best = (start, end, score, verse)

    if best is None or best[2] < _MIN_MATCH_RATIO:
        return None
    start, end, score, verse = best
    # Empty tokens (pure diacritics/pause marks - see _best_alignment)
    # filtered out here too: verse.normalized_words never has them, so
    # comparing without filtering would never call an exact quote a match,
    # even one pasted in with its original harakat still attached (e.g. the
    # result of already accepting this exact fix once).
    span_normalized = tuple(w for w in normalized_words[start:end] if w)
    if span_normalized == verse.normalized_words:
        return None  # already correct once normalized - nothing to flag

    return QuranMatch(start, end, verse.surah, verse.ayah, verse.text, score)

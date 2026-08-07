"""Confidence classification for a recognized segment.

Purely a display aid - it never changes what gets written to a transcript.
Based on `avg_logprob`, the average per-token log-probability Whisper itself
reports for a segment (the same signal openai-whisper and faster-whisper use
internally to flag likely-bad decodes). Roughly: closer to 0 is confident,
more negative is not.
"""

from __future__ import annotations

import math
from enum import Enum

from app.core.models import Segment, Word

# A segment at or above this is treated as a normal, confident recognition.
NORMAL_THRESHOLD = -0.35
# A segment at or above this (but below NORMAL_THRESHOLD) is "low confidence".
# Anything below it is "very low confidence".
LOW_THRESHOLD = -0.70


class ConfidenceLevel(str, Enum):
    NORMAL = "normal"
    LOW = "low"
    VERY_LOW = "very_low"


def classify(avg_logprob: float) -> ConfidenceLevel:
    if avg_logprob >= NORMAL_THRESHOLD:
        return ConfidenceLevel.NORMAL
    if avg_logprob >= LOW_THRESHOLD:
        return ConfidenceLevel.LOW
    return ConfidenceLevel.VERY_LOW


def is_reviewable(avg_logprob: float) -> bool:
    """True for anything Review Mode should surface (low or very low)."""
    return classify(avg_logprob) != ConfidenceLevel.NORMAL


def classify_word(probability: float) -> ConfidenceLevel:
    """Classify a per-word probability (faster-whisper's Word.probability -
    a *linear* value in [0, 1], unlike avg_logprob above).

    avg_logprob is itself the mean of per-token log-probabilities, so
    converting a word's linear probability to log-space first and reusing
    the same NORMAL_THRESHOLD/LOW_THRESHOLD keeps both signals on one
    evidence-backed scale, rather than inventing a second, unproven set of
    thresholds in probability-space.
    """
    if probability <= 0.0:
        return ConfidenceLevel.VERY_LOW
    return classify(math.log(probability))


def low_confidence_words(segment: Segment) -> list[Word]:
    """Individual words worth double-checking, even if the segment's own
    avg_logprob (an average across the whole segment) looks fine - one bad
    word can be diluted by an otherwise-confident segment. Empty for older/
    resumed transcripts or when word_timestamps was off (segment.words == ()),
    which is not an error, just nothing to flag at word granularity.

    Shared between the transcript view (the 🔎 marker/tooltip and the
    right-click "Play"/"Replace" menu) and app.core.recheck (which words to
    spend a re-decode pass on) - both need exactly the same definition of
    "worth a second look."
    """
    return [w for w in segment.words if classify_word(w.probability) != ConfidenceLevel.NORMAL]

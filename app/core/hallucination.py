"""Post-hoc detection of likely decoder hallucination loops.

A "loop" is a short phrase the decoder gets stuck repeating many times in a
row (e.g. "گلگے گلگے گلگے..."). This is a distinct failure mode from low
confidence: a stuck loop often has a deceptively HIGH avg_logprob, because
once the decoder locks onto repeating a token sequence it can be very
"sure" about continuing to repeat it. So confidence coloring alone
(app.core.confidence) will not reliably catch this - it needs its own
signal.

This module only detects and reports; it never removes, merges, or
rewrites anything. The distinction from genuine repetition (dhikr like
"اللہ اللہ", or ordinary Urdu reduplication like "بار بار") is the repeat
*count*: real repeated speech is almost always 2-3 repetitions, while a
decoder stuck in a loop typically repeats many more times before VAD or a
segment boundary cuts it off. MIN_REPEATS is set above the normal range to
keep genuine repetition untouched.
"""

from __future__ import annotations

# A phrase of 1-6 words repeating at least this many times in a row is
# flagged. Real Urdu reduplication/dhikr is almost always exactly 2x (rarely
# 3x); this is deliberately set to catch 3x+ rather than higher, because a
# false positive here just costs a human a one-line glance in Review Mode,
# while a false negative means a real hallucination loop goes unnoticed -
# for this specific check, that trade-off favors sensitivity.
MIN_REPEATS = 3
MAX_PHRASE_WORDS = 6


def detect_repetition_loop(text: str) -> str | None:
    """Return the repeated phrase if `text` looks like a stuck decode loop,
    otherwise None. Case-sensitive, whitespace-tokenized - deliberately
    simple and predictable rather than linguistically clever, since a false
    negative here just means a human reviews it in Review Mode anyway (via
    confidence coloring), while a false positive would waste attention.
    """
    words = text.split()
    n = len(words)
    if n < MIN_REPEATS:
        return None

    max_phrase_len = min(MAX_PHRASE_WORDS, n // MIN_REPEATS)
    for phrase_len in range(1, max_phrase_len + 1):
        i = 0
        while i + phrase_len * MIN_REPEATS <= n:
            phrase = words[i : i + phrase_len]
            repeats = 1
            j = i + phrase_len
            while words[j : j + phrase_len] == phrase:
                repeats += 1
                j += phrase_len
            if repeats >= MIN_REPEATS:
                return " ".join(phrase)
            i += 1
    return None

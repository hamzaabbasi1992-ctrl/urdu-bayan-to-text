"""Persistent memory of corrections the user has explicitly accepted -
manual edits, a right-click quick fix, "Ask AI", "AI Review Transcript", or
"Re-check Low-Confidence Words" all funnel through the same choke point
(TranscriptView._apply_text_correction), which is where this gets recorded.

Two uses, both purely advisory - same "never applied automatically"
philosophy as every other signal in this app:
1. A word previously corrected once is offered again as the *first*
   suggestion if the exact same wrong word ever recurs (see
   TranscriptView._build_context_menu) - a lecture's recurring names/terms
   tend to get misheard the same way every time, so this closes the loop
   with one click instead of retyping the same fix repeatedly.
2. A handful of the most-recently-used corrections are included as examples
   in the "AI Review Transcript" prompt (see app.core.ai_review), nudging
   the model toward vocabulary already established as correct for this
   project rather than guessing fresh each time.

Keyed by the *punctuation-stripped core* of the wrong word (see
app.core.urdu_dictionary.split_word) so "لفظ" and "لفظ۔" share one entry.
Capped at _MAX_ENTRIES, evicting the least-recently-used entry - this is a
convenience aid, not a permanent audit log, and an unbounded file would
both grow forever and dilute the few-shot examples with stale entries.
"""

from __future__ import annotations

import dataclasses
import logging

import orjson

from app.core.atomic_file import read_bytes_with_retry, write_bytes_atomic
from app.core.paths import correction_memory_file
from app.core.urdu_dictionary import split_word

_MAX_ENTRIES = 500
_LOGGER = logging.getLogger("urdu_bayan_transcriber.correction_memory")


@dataclasses.dataclass(slots=True)
class CorrectionEntry:
    right: str
    count: int
    last_used: int  # monotonically increasing "use counter", not a timestamp - simplest possible LRU order


def _load_raw() -> dict[str, CorrectionEntry]:
    path = correction_memory_file()
    if not path.exists():
        return {}
    try:
        raw = orjson.loads(read_bytes_with_retry(path))
        return {
            wrong: CorrectionEntry(right=entry["right"], count=entry["count"], last_used=entry["last_used"])
            for wrong, entry in raw.items()
        }
    except (orjson.JSONDecodeError, KeyError, TypeError) as exc:
        _LOGGER.warning("correction_memory.json is invalid (%s) - starting fresh", exc)
        return {}


def _save_raw(entries: dict[str, CorrectionEntry]) -> None:
    payload = {wrong: dataclasses.asdict(entry) for wrong, entry in entries.items()}
    write_bytes_atomic(correction_memory_file(), orjson.dumps(payload, option=orjson.OPT_INDENT_2))


def record_correction(wrong: str, right: str) -> None:
    """Remember that `wrong` was corrected to `right` - called once per
    word-level change any accepted correction implies. A no-op if the two
    are the same once punctuation-stripped (nothing was actually learned)."""
    _, wrong_core, _ = split_word(wrong)
    _, right_core, _ = split_word(right)
    if not wrong_core or wrong_core == right_core:
        return

    entries = _load_raw()
    existing = entries.get(wrong_core)
    next_use = max((e.last_used for e in entries.values()), default=0) + 1
    entries[wrong_core] = CorrectionEntry(
        right=right_core, count=(existing.count if existing else 0) + 1, last_used=next_use
    )

    if len(entries) > _MAX_ENTRIES:
        lru_key = min(entries, key=lambda k: entries[k].last_used)
        del entries[lru_key]

    _save_raw(entries)


def known_correction(word: str) -> str | None:
    """The previously-learned right word for `word`'s core, if any - None
    if this exact wrong word has never been corrected before."""
    _, core, _ = split_word(word)
    if not core:
        return None
    entry = _load_raw().get(core)
    return entry.right if entry else None


def recent_examples(limit: int = 20) -> list[tuple[str, str]]:
    """The most recently-used (wrong, right) pairs, most recent first - for
    feeding into an AI Review prompt as few-shot examples."""
    entries = _load_raw()
    ordered = sorted(entries.items(), key=lambda item: item[1].last_used, reverse=True)
    return [(wrong, entry.right) for wrong, entry in ordered[:limit]]

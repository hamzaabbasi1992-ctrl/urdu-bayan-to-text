"""Full structured export: every segment, word, timestamp, and the exact
engine parameters used - the source of truth for anything downstream
(future subtitle editing, diarization, re-export, etc.) needs.

Also the round-trip path back in: `load_json` reconstructs a TranscriptResult
from a previously exported file, so a transcript can be reopened for review
(confidence colors, Review Mode, click-to-seek) after the app was closed,
without re-running Whisper.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import orjson

from app.core.models import Segment, TranscriptionParams, TranscriptResult, Word


def export_json(result: TranscriptResult, output_path: Path) -> None:
    payload = {
        "source_path": result.source_path,
        "duration_seconds": result.duration_seconds,
        "detected_language": result.detected_language,
        "language_probability": result.language_probability,
        "full_text": result.full_text,
        "segments": result.segments,  # orjson serializes dataclasses (incl. nested tuples) natively
        "params": result.params,
    }
    # OPT_SERIALIZE_NUMPY is a defense-in-depth backstop: the engine already
    # casts every numeric field to a plain Python float, but this ensures a
    # stray numpy scalar from a future faster-whisper version can never
    # crash the export instead of just writing the value.
    output_path.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY))


def _filtered(cls, raw: dict):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in known})


def load_json(json_path: Path) -> TranscriptResult:
    """Reconstruct a TranscriptResult from a file written by `export_json`.

    Unknown/missing fields are tolerated (filtered against the current
    dataclasses) so a transcript exported by an older version of the app
    still loads.
    """
    raw = orjson.loads(json_path.read_bytes())

    segments = []
    for seg in raw.get("segments", []):
        words = tuple(_filtered(Word, w) for w in seg.get("words", []))
        segment_data = {**seg, "words": words}
        segments.append(_filtered(Segment, segment_data))

    params = _filtered(TranscriptionParams, raw.get("params", {}))

    return TranscriptResult(
        source_path=raw["source_path"],
        duration_seconds=raw["duration_seconds"],
        detected_language=raw.get("detected_language"),
        language_probability=raw.get("language_probability"),
        segments=tuple(segments),
        params=params,
    )

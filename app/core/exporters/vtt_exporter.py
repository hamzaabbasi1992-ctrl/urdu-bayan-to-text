"""WebVTT subtitle export, one cue per recognized segment."""

from __future__ import annotations

from pathlib import Path

from app.core.exporters.timecode import format_vtt_timestamp
from app.core.models import TranscriptResult


def export_vtt(result: TranscriptResult, output_path: Path) -> None:
    lines = ["WEBVTT", ""]
    for segment in result.segments:
        if not segment.display_text:
            continue
        start = format_vtt_timestamp(segment.start)
        end = format_vtt_timestamp(segment.end)
        lines.append(f"{start} --> {end}")
        lines.append(segment.display_text)
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")

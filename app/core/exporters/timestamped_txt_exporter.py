"""Timestamped transcript: one [HH:MM:SS] line per segment, text verbatim."""

from __future__ import annotations

from pathlib import Path

from app.core.exporters.timecode import format_hms
from app.core.models import TranscriptResult


def export_timestamped_txt(result: TranscriptResult, output_path: Path) -> None:
    lines = [
        f"[{format_hms(segment.start)}] {segment.display_text}"
        for segment in result.segments
        if segment.display_text
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")

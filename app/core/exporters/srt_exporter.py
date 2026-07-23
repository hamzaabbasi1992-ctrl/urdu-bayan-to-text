"""Standard SubRip (.srt) subtitle export, one block per recognized segment."""

from __future__ import annotations

from pathlib import Path

from app.core.exporters.timecode import format_srt_timestamp
from app.core.models import TranscriptResult


def export_srt(result: TranscriptResult, output_path: Path) -> None:
    blocks: list[str] = []
    counter = 1

    for segment in result.segments:
        if not segment.display_text:
            continue
        start = format_srt_timestamp(segment.start)
        end = format_srt_timestamp(segment.end)
        blocks.append(f"{counter}\n{start} --> {end}\n{segment.display_text}\n")
        counter += 1

    output_path.write_text("\n".join(blocks), encoding="utf-8")

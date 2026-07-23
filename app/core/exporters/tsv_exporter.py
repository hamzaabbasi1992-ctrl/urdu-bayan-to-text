"""Tab-separated export: start_ms, end_ms, text - one row per segment.

Matches the column convention used by OpenAI Whisper's own TSV output, for
compatibility with tools that already expect it.
"""

from __future__ import annotations

from pathlib import Path

from app.core.models import TranscriptResult


def export_tsv(result: TranscriptResult, output_path: Path) -> None:
    lines = ["start\tend\ttext"]
    for segment in result.segments:
        if not segment.display_text:
            continue
        start_ms = round(segment.start * 1000)
        end_ms = round(segment.end * 1000)
        text = segment.display_text.replace("\t", " ")
        lines.append(f"{start_ms}\t{end_ms}\t{text}")

    output_path.write_text("\n".join(lines), encoding="utf-8")

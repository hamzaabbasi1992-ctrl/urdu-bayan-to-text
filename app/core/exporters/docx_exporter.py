"""Word (.docx) export: one timestamped paragraph per segment, text verbatim."""

from __future__ import annotations

from pathlib import Path

from docx import Document

from app.core.exporters.base import PAUSE_THRESHOLD_SECONDS
from app.core.exporters.timecode import format_hms
from app.core.models import TranscriptResult


def export_docx(result: TranscriptResult, output_path: Path) -> None:
    document = Document()
    document.add_heading(Path(result.source_path).stem, level=1)

    previous_end: float | None = None
    for segment in result.segments:
        if not segment.display_text:
            continue
        if previous_end is not None and (segment.start - previous_end) >= PAUSE_THRESHOLD_SECONDS:
            document.add_paragraph("")

        paragraph = document.add_paragraph()
        timestamp_run = paragraph.add_run(f"[{format_hms(segment.start)}] ")
        timestamp_run.italic = True
        paragraph.add_run(segment.display_text)

        previous_end = segment.end

    document.save(str(output_path))

"""Formatted transcript: paragraph spacing and line breaks for readability.

Only layout is added - one recognized segment per line, with a blank line
where the gap between segments is long enough to be a real spoken pause
(see PAUSE_THRESHOLD_SECONDS). Wording, spelling, and punctuation are exactly
as recognized (or as manually corrected in Review Mode - see
Segment.display_text); nothing is auto-rewritten.
"""

from __future__ import annotations

from pathlib import Path

from app.core.exporters.base import PAUSE_THRESHOLD_SECONDS
from app.core.models import TranscriptResult


def export_formatted_txt(result: TranscriptResult, output_path: Path) -> None:
    lines: list[str] = []
    previous_end: float | None = None

    for segment in result.segments:
        if not segment.display_text:
            continue
        if previous_end is not None and (segment.start - previous_end) >= PAUSE_THRESHOLD_SECONDS:
            lines.append("")
        lines.append(segment.display_text)
        previous_end = segment.end

    output_path.write_text("\n".join(lines), encoding="utf-8")

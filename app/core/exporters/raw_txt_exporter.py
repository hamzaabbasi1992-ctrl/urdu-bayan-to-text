"""Raw transcript: the exact Whisper output, concatenated, with nothing added.

No line breaks, no paragraph spacing, no punctuation changes, no spelling
correction, no normalization, and - unlike every other export - never
reflects manual corrections made in Review Mode either. This file is the
permanent, unmodified record of what the model actually recognized.
"""

from __future__ import annotations

from pathlib import Path

from app.core.models import TranscriptResult


def export_raw_txt(result: TranscriptResult, output_path: Path) -> None:
    output_path.write_text(result.raw_full_text, encoding="utf-8")

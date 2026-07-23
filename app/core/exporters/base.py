"""Shared contract for output writers, so a future format is a drop-in addition."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from app.core.models import TranscriptResult

# A gap between two segments at or above this is treated as a real pause and
# preserved as a blank line/paragraph in TXT and DOCX output.
PAUSE_THRESHOLD_SECONDS = 2.0


class Exporter(Protocol):
    def __call__(self, result: TranscriptResult, output_path: Path) -> None: ...

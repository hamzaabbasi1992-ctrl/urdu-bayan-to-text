"""A single file's place in a batch: its status, timing, and eventual result."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from app.core.models import TranscriptResult


class JobStatus(Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class TranscriptionJob:
    source_path: Path
    status: JobStatus = JobStatus.QUEUED
    duration_seconds: float | None = None
    processed_seconds: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    error_message: str | None = None
    output_folder: Path | None = None
    result: TranscriptResult | None = None
    # Transient UI state only - never persisted (see queue_store.save_queue,
    # which whitelists which fields get written) and meaningless once status
    # moves off RUNNING. Set by MainWindow's pause/resume handlers so the
    # queue list can show "Paused" instead of leaving "Transcribing..." up
    # while nothing is actually happening.
    is_paused: bool = False
    # A user-chosen name (see FileQueuePanel's right-click Rename action),
    # used for the output folder/filenames instead of the source file's own
    # name. Set before a run to change what gets auto-generated, or after a
    # run (which also renames the already-written files on disk) - see
    # app.core.exporters.output_layout.write_all_outputs/rename_output_folder.
    output_name_override: str | None = None

    @property
    def elapsed_seconds(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return end - self.started_at

    @property
    def progress_fraction(self) -> float:
        if not self.duration_seconds:
            return 0.0
        return min(1.0, self.processed_seconds / self.duration_seconds)

    @property
    def estimated_remaining_seconds(self) -> float | None:
        """Extrapolate remaining wall-clock time from progress so far."""
        if self.status != JobStatus.RUNNING or self.processed_seconds <= 0 or not self.duration_seconds:
            return None
        rate = self.elapsed_seconds / self.processed_seconds  # wall-clock seconds per audio-second
        remaining_audio = max(0.0, self.duration_seconds - self.processed_seconds)
        return rate * remaining_audio

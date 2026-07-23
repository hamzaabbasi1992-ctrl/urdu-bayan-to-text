"""QThread that drives the JobQueue and re-publishes its progress as Qt signals.

This is the only place the core pipeline and Qt meet: everything in
`app.core` is plain Python with no Qt dependency, and everything in
`app.gui` only reacts to signals from here.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from app.core.checkpoint_store import CheckpointStore
from app.core.config import Settings
from app.core.control import JobControl
from app.core.job import TranscriptionJob
from app.core.job_queue import JobQueue
from app.core.logging_setup import create_batch_log
from app.core.model_manager import ModelManager
from app.core.transcription_engine import TranscriptionEngine


class TranscriptionWorker(QThread):
    job_updated = Signal(object)  # TranscriptionJob
    segment_recognized = Signal(object, object)  # TranscriptionJob, Segment
    stage_changed = Signal(object, str, bool)  # TranscriptionJob, message, indeterminate
    batch_finished = Signal()
    batch_failed = Signal(str)

    def __init__(self, model_manager: ModelManager, checkpoints: CheckpointStore, parent=None) -> None:
        super().__init__(parent)
        self._engine = TranscriptionEngine(model_manager)
        self._queue = JobQueue(self._engine, checkpoints)
        self._control = JobControl()
        self._jobs: list[TranscriptionJob] = []
        self._settings: Settings | None = None

    def start_batch(self, jobs: list[TranscriptionJob], settings: Settings) -> None:
        self._jobs = jobs
        self._settings = settings
        self.start()

    def pause(self) -> None:
        self._control.pause()

    def resume(self) -> None:
        self._control.resume()

    def cancel(self) -> None:
        self._control.cancel()

    def is_paused(self) -> bool:
        return self._control.is_paused()

    def run(self) -> None:
        settings = self._settings
        if settings is None:
            return

        batch_logger, log_path = create_batch_log(Path(settings.output_folder))
        batch_logger.info(
            "Batch started: %d file(s), model=%s, compute_type=%s",
            len(self._jobs),
            settings.model_name,
            settings.compute_type,
        )
        try:
            self._queue.run(
                self._jobs,
                settings,
                self._control,
                batch_logger,
                on_job_update=self.job_updated.emit,
                on_segment=self.segment_recognized.emit,
                on_stage=self.stage_changed.emit,
            )
            batch_logger.info("Batch finished. Log written to %s", log_path)
            self.batch_finished.emit()
        except Exception as exc:  # noqa: BLE001 - surface unexpected failures to the GUI, don't crash silently
            batch_logger.error("Batch failed unexpectedly: %s", exc, exc_info=True)
            self.batch_failed.emit(str(exc))

"""Sequential batch runner: pause/resume/cancel, continue-after-error,
crash-safe auto-save/resume, output writing.

Sequential by design - a large-v3-class model transcribing an 8-hour
recording is already CPU/memory heavy, so files are processed one at a
time against a single loaded model rather than in parallel. Multi-threading
(spec: "Multi-threaded") is used *within* a single file's transcription
(WhisperModel's cpu_threads / internal beam search), not across files.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path

from app.core.audio_probe import probe_audio
from app.core.checkpoint_store import CheckpointStore
from app.core.config import Settings
from app.core.control import Cancelled, JobControl
from app.core.exporters.output_layout import write_all_outputs
from app.core.job import JobStatus, TranscriptionJob
from app.core.models import Segment
from app.core.transcription_engine import TranscriptionEngine

_LOGGER = logging.getLogger("urdu_bayan_transcriber.job_queue")

JobCallback = Callable[[TranscriptionJob], None]
SegmentCallback = Callable[[TranscriptionJob, Segment], None]
StageCallback = Callable[[TranscriptionJob, str, bool], None]


class JobQueue:
    def __init__(self, engine: TranscriptionEngine, checkpoints: CheckpointStore | None = None) -> None:
        self._engine = engine
        self._checkpoints = checkpoints or CheckpointStore()

    def run(
        self,
        jobs: list[TranscriptionJob],
        settings: Settings,
        control: JobControl,
        batch_logger: logging.Logger,
        on_job_update: JobCallback | None = None,
        on_segment: SegmentCallback | None = None,
        on_stage: StageCallback | None = None,
    ) -> None:
        control.reset()
        output_root = Path(settings.output_folder)

        for job in jobs:
            if control.is_cancelled():
                job.status = JobStatus.CANCELLED
                if on_job_update:
                    on_job_update(job)
                continue

            job.status = JobStatus.RUNNING
            job.started_at = time.monotonic()
            if on_job_update:
                on_job_update(job)
            batch_logger.info("Starting %s", job.source_path)

            try:
                fingerprint = self._checkpoints.compute_fingerprint(job.source_path, settings.decoding_fingerprint())
                # Advisory only, not a hard block: refusing to process would be
                # worse than the narrow race it guards against (e.g. this exact
                # file legitimately being resumed seconds after a manual
                # restart). See CheckpointStore.is_actively_claimed.
                if self._checkpoints.is_actively_claimed(job.source_path, within_seconds=60):
                    batch_logger.warning(
                        "%s has a very recent checkpoint update - if another instance of this app is "
                        "also processing this exact file right now, stop one of them to avoid corrupting "
                        "the resume data.",
                        job.source_path,
                    )
                prior_segments, resume_from = self._checkpoints.get_resume_point(job.source_path, fingerprint)
            except OSError as exc:  # e.g. file missing - let the real error surface below instead
                _LOGGER.warning("Could not compute checkpoint fingerprint for %s: %s", job.source_path, exc)
                fingerprint, prior_segments, resume_from = "", [], 0.0

            def _segment_hook(
                segment: Segment, total_duration: float, _job: TranscriptionJob = job, _fp: str = fingerprint
            ) -> None:
                _job.duration_seconds = total_duration
                _job.processed_seconds = segment.end
                if _fp:
                    self._checkpoints.save_segment(_job.source_path, _fp, segment)
                if on_segment:
                    on_segment(_job, segment)
                if on_job_update:
                    on_job_update(_job)

            def _stage_hook(message: str, indeterminate: bool, _job: TranscriptionJob = job) -> None:
                if on_stage:
                    on_stage(_job, message, indeterminate)

            try:
                audio_info = probe_audio(job.source_path)

                if prior_segments:
                    batch_logger.info(
                        "Resuming %s from %.1fs (%d segment(s) already saved)",
                        job.source_path, resume_from, len(prior_segments),
                    )
                    approx_duration = audio_info.duration_seconds if audio_info else prior_segments[-1].end
                    for prior in prior_segments:
                        _segment_hook(prior, approx_duration)

                result = self._engine.transcribe_file(
                    str(job.source_path),
                    settings,
                    control,
                    on_segment=_segment_hook,
                    on_stage=_stage_hook,
                    resume_from_seconds=resume_from,
                    prior_segments=tuple(prior_segments),
                )
                job.result = result
                job.output_folder = write_all_outputs(result, output_root)
                job.status = JobStatus.DONE
                job.finished_at = time.monotonic()
                if fingerprint:
                    self._checkpoints.clear(job.source_path)

                speed = result.duration_seconds / job.elapsed_seconds if job.elapsed_seconds > 0 else 0.0
                batch_logger.info(
                    "Finished %s in %.1fs (audio duration %.1fs, %.2fx real-time) -> %s",
                    job.source_path,
                    job.elapsed_seconds,
                    result.duration_seconds,
                    speed,
                    job.output_folder,
                )
            except Cancelled:
                job.status = JobStatus.CANCELLED
                job.finished_at = time.monotonic()
                batch_logger.warning("Cancelled %s (checkpoint kept for resume)", job.source_path)
            except Exception as exc:  # noqa: BLE001 - one bad file must not abort the batch
                job.status = JobStatus.ERROR
                job.error_message = str(exc)
                job.finished_at = time.monotonic()
                batch_logger.error("Error processing %s: %s", job.source_path, exc, exc_info=True)

            if on_job_update:
                on_job_update(job)

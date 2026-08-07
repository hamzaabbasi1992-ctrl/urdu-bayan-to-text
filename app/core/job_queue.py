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
from app.core.models import Segment, TranscriptResult
from app.core.system_check import memory_warning
from app.core.transcription_engine import TranscriptionEngine, build_params

_LOGGER = logging.getLogger("urdu_bayan_transcriber.job_queue")

# Stopping a file already this far in throws away real, substantial work if
# treated as a plain cancel - past this point it's finalized as Done with
# whatever was transcribed so far (via the same incremental checkpoint that
# already backs resume) instead. Below it, a full re-run from scratch next
# time is cheap enough that a resumable Cancelled is the better default.
_STOP_KEEP_THRESHOLD = 0.5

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
                if fingerprint:
                    conflicting_pid = self._checkpoints.find_conflicting_process(job.source_path)
                    if conflicting_pid is not None:
                        raise RuntimeError(
                            f"Another running instance of this app (process {conflicting_pid}) is already "
                            f"processing this exact file - skipping to avoid corrupting its progress. Wait "
                            f"for it to finish, or stop it and start this file again."
                        )
                    self._checkpoints.claim(job.source_path, fingerprint)

                audio_info = probe_audio(job.source_path)
                if audio_info is not None:
                    warning = memory_warning(audio_info.duration_seconds)
                    if warning:
                        batch_logger.warning("%s: %s", job.source_path, warning)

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
                job.output_folder = write_all_outputs(result, output_root, job.output_name_override)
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
                job.finished_at = time.monotonic()
                stopped_segments = self._checkpoints.get_resume_point(job.source_path, fingerprint)[0] if fingerprint else []
                if job.progress_fraction >= _STOP_KEEP_THRESHOLD and stopped_segments:
                    result = TranscriptResult(
                        source_path=str(job.source_path),
                        duration_seconds=job.duration_seconds or stopped_segments[-1].end,
                        # Only known once transcribe_file returns normally -
                        # not available here since it was interrupted before
                        # that. Optional metadata, not needed to use the
                        # (real, already-transcribed) text itself.
                        detected_language=None,
                        language_probability=None,
                        segments=tuple(stopped_segments),
                        params=build_params(settings),
                    )
                    job.result = result
                    job.output_folder = write_all_outputs(result, output_root, job.output_name_override)
                    job.status = JobStatus.DONE
                    if fingerprint:
                        self._checkpoints.clear(job.source_path)
                    batch_logger.info(
                        "Stopped %s at %.0f%% - finalized as Done with %d segment(s) transcribed so far -> %s",
                        job.source_path, job.progress_fraction * 100, len(stopped_segments), job.output_folder,
                    )
                else:
                    job.status = JobStatus.CANCELLED
                    batch_logger.warning(
                        "Stopped %s at %.0f%% - cancelled, checkpoint kept for resume",
                        job.source_path, job.progress_fraction * 100,
                    )
            except Exception as exc:  # noqa: BLE001 - one bad file must not abort the batch
                job.status = JobStatus.ERROR
                job.error_message = str(exc)
                job.finished_at = time.monotonic()
                batch_logger.error("Error processing %s: %s", job.source_path, exc, exc_info=True)

            if on_job_update:
                on_job_update(job)

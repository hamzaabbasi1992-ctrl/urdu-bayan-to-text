"""Headless batch runner: the exact same core pipeline the GUI uses, without Qt.

Lets a batch be started unattended (a script, a scheduled task, an overnight
run) instead of only from the desktop app. Reuses ModelManager,
TranscriptionEngine, JobQueue, and CheckpointStore precisely as app.gui does -
this is not a separate transcription code path, just a different front end.
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.bootstrap import ensure_bundled_ffmpeg_on_path, ensure_cuda_dll_directories

ensure_bundled_ffmpeg_on_path()
ensure_cuda_dll_directories()

from app.core.checkpoint_store import CheckpointStore  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.core.control import JobControl  # noqa: E402
from app.core.job import JobStatus, TranscriptionJob  # noqa: E402
from app.core.job_queue import JobQueue  # noqa: E402
from app.core.logging_setup import create_batch_log, setup_app_logging  # noqa: E402
from app.core.model_manager import ModelManager  # noqa: E402
from app.core.transcription_engine import TranscriptionEngine  # noqa: E402


def run_files(paths: list[Path], settings: Settings | None = None) -> list[TranscriptionJob]:
    """Transcribe `paths` sequentially with the user's saved Settings, in-process."""
    setup_app_logging()
    settings = settings or Settings.load()
    Path(settings.output_folder).mkdir(parents=True, exist_ok=True)

    jobs = [TranscriptionJob(source_path=p) for p in paths]
    control = JobControl()
    engine = TranscriptionEngine(ModelManager())
    queue = JobQueue(engine, CheckpointStore())
    batch_logger, log_path = create_batch_log(Path(settings.output_folder))

    print(f"Batch log: {log_path}")
    print(f"Model: {settings.model_name}  |  Files: {len(jobs)}")

    queue.run(jobs, settings, control, batch_logger)

    print("\n--- Batch summary ---")
    for job in jobs:
        detail = f" ({job.error_message})" if job.error_message else ""
        print(f"{job.source_path}: {job.status.value}{detail}")

    return jobs


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print("Usage: python -m app.cli <audio_file_1> [audio_file_2] ...")
        return 1

    paths = [Path(arg) for arg in args]
    missing = [p for p in paths if not p.exists()]
    if missing:
        for p in missing:
            print(f"File not found: {p}")
        return 1

    jobs = run_files(paths)
    return 0 if all(job.status == JobStatus.DONE for job in jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())

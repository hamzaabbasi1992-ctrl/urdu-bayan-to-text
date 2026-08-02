"""Persists the file queue (which files were added, in what order, and their
status) across restarts - separate from, and simpler than, the per-file
segment checkpoint in app.core.checkpoint_store.

Deliberately minimal: only source_path/status/error_message are saved, not
the full TranscriptResult or timing fields. MainWindow._start_batch()
already resets timing fields before (re)running a job, and a restored DONE
job without a `result` can still be reopened via File -> Open Transcript -
keeping this store minimal avoids a second, fragile place that has to stay
in sync with TranscriptResult's shape.
"""

from __future__ import annotations

import logging
from pathlib import Path

import orjson

from app.core.atomic_file import read_bytes_with_retry, write_bytes_atomic
from app.core.job import JobStatus, TranscriptionJob
from app.core.paths import queue_file

_LOGGER = logging.getLogger("urdu_bayan_transcriber.queue_store")


def save_queue(jobs: list[TranscriptionJob], path: Path | None = None) -> None:
    path = path or queue_file()
    payload = [
        {
            "source_path": str(job.source_path),
            "status": job.status.value,
            "error_message": job.error_message,
            "output_name_override": job.output_name_override,
        }
        for job in jobs
    ]
    write_bytes_atomic(path, orjson.dumps(payload, option=orjson.OPT_INDENT_2))


def load_queue(path: Path | None = None) -> list[TranscriptionJob]:
    """Restore the queue, defensively - a corrupt file or a malformed entry
    must never prevent the app from starting (same principle as
    Settings.load()'s fallback-to-defaults on a bad config.json).

    Any job that was RUNNING when the app last closed is normalized to
    QUEUED: nothing is actually running right after a fresh launch, and the
    per-file segment checkpoint (unaffected by this store) lets it resume
    mid-file once started again.
    """
    path = path or queue_file()
    if not path.exists():
        return []

    try:
        raw = orjson.loads(read_bytes_with_retry(path))
    except orjson.JSONDecodeError as exc:
        _LOGGER.error("queue.json is invalid (%s) - starting with an empty queue.", exc)
        return []

    jobs = []
    for entry in raw:
        try:
            status = JobStatus(entry["status"])
            if status == JobStatus.RUNNING:
                status = JobStatus.QUEUED
            jobs.append(
                TranscriptionJob(
                    source_path=Path(entry["source_path"]),
                    status=status,
                    error_message=entry.get("error_message"),
                    output_name_override=entry.get("output_name_override"),
                )
            )
        except (KeyError, ValueError) as exc:
            _LOGGER.warning("Skipping malformed queue entry %r (%s)", entry, exc)
    return jobs

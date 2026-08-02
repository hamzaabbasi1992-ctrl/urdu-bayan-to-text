"""save_queue()/load_queue() - the queue itself, separate from per-file
segment checkpoints. Real regression coverage for the reported bug: closing
the app (or crashing) lost the whole file queue, not just in-progress
transcription state.
"""

from __future__ import annotations

import threading
from pathlib import Path

import orjson

from app.core.job import JobStatus, TranscriptionJob
from app.core.queue_store import load_queue, save_queue


def test_round_trip_preserves_path_status_and_error(tmp_path):
    path = tmp_path / "queue.json"
    jobs = [
        TranscriptionJob(source_path=Path("a.mp3"), status=JobStatus.DONE),
        TranscriptionJob(source_path=Path("b.mp3"), status=JobStatus.ERROR, error_message="corrupt file"),
        TranscriptionJob(source_path=Path("c.mp3"), status=JobStatus.QUEUED),
    ]
    save_queue(jobs, path)

    loaded = load_queue(path)
    assert [j.source_path for j in loaded] == [Path("a.mp3"), Path("b.mp3"), Path("c.mp3")]
    assert [j.status for j in loaded] == [JobStatus.DONE, JobStatus.ERROR, JobStatus.QUEUED]
    assert loaded[1].error_message == "corrupt file"


def test_running_job_normalizes_to_queued_on_load(tmp_path):
    """Nothing is actually running right after a fresh launch - a job that
    was mid-transcription when the app last closed must come back as
    resumable (QUEUED), not stuck showing RUNNING forever."""
    path = tmp_path / "queue.json"
    save_queue([TranscriptionJob(source_path=Path("a.mp3"), status=JobStatus.RUNNING)], path)

    loaded = load_queue(path)
    assert loaded[0].status == JobStatus.QUEUED


def test_round_trip_preserves_output_name_override(tmp_path):
    path = tmp_path / "queue.json"
    save_queue([TranscriptionJob(source_path=Path("a.mp3"), output_name_override="My Renamed Lecture")], path)

    loaded = load_queue(path)
    assert loaded[0].output_name_override == "My Renamed Lecture"


def test_missing_output_name_override_key_defaults_to_none(tmp_path):
    """Every queue.json written before this feature existed has no such
    key at all - must load fine, not error, not misinterpret as ""."""
    path = tmp_path / "queue.json"
    path.write_bytes(orjson.dumps([{"source_path": "a.mp3", "status": "queued", "error_message": None}]))

    loaded = load_queue(path)
    assert loaded[0].output_name_override is None


def test_missing_file_returns_empty_list(tmp_path):
    assert load_queue(tmp_path / "does_not_exist.json") == []


def test_corrupt_json_returns_empty_list_instead_of_raising(tmp_path):
    path = tmp_path / "queue.json"
    path.write_bytes(b"not valid json{{{")
    assert load_queue(path) == []


def test_one_malformed_entry_is_skipped_not_fatal(tmp_path):
    path = tmp_path / "queue.json"
    path.write_bytes(
        orjson.dumps(
            [
                {"source_path": "good.mp3", "status": "queued", "error_message": None},
                {"source_path": "bad.mp3", "status": "not_a_real_status", "error_message": None},
                {"source_path": "also_good.mp3", "status": "done", "error_message": None},
            ]
        )
    )
    loaded = load_queue(path)
    assert [j.source_path for j in loaded] == [Path("good.mp3"), Path("also_good.mp3")]


def test_save_is_atomic_under_real_concurrent_writes(tmp_path):
    """Same real-thread-race proof already used for config.json
    (tests/test_config.py) - a new call site of the shared atomic primitive
    deserves its own proof, not just an inherited one."""
    path = tmp_path / "queue.json"
    save_queue([TranscriptionJob(source_path=Path("1.mp3"), status=JobStatus.QUEUED)], path)

    stop = threading.Event()
    corruption_seen = []

    def writer():
        n = 1
        while not stop.is_set():
            save_queue([TranscriptionJob(source_path=Path(f"{n}.mp3"), status=JobStatus.QUEUED)], path)
            n = 2 if n == 1 else 1

    def reader():
        for _ in range(300):
            try:
                loaded = load_queue(path)
                if len(loaded) != 1 or loaded[0].source_path not in (Path("1.mp3"), Path("2.mp3")):
                    corruption_seen.append(loaded)
            except Exception as exc:  # noqa: BLE001 - any exception here IS the bug
                corruption_seen.append(repr(exc))

    writer_thread = threading.Thread(target=writer)
    reader_thread = threading.Thread(target=reader)
    writer_thread.start()
    reader_thread.start()
    reader_thread.join()
    stop.set()
    writer_thread.join()

    assert corruption_seen == [], f"queue.json was corrupt or unreadable during concurrent writes: {corruption_seen}"

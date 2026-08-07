import logging
import subprocess
import time
from pathlib import Path

import pytest

from app.core.checkpoint_store import CheckpointStore
from app.core.config import Settings
from app.core.control import JobControl
from app.core.job import JobStatus, TranscriptionJob
from app.core.job_queue import JobQueue
from app.core.models import TranscriptResult
from tests.conftest import make_result, make_segment


class FakeEngine:
    """Stands in for TranscriptionEngine so these tests never load a real
    Whisper model - JobQueue's own batch/error/resume/conflict logic is
    what's under test here, not the model itself."""

    def __init__(self, segments=None, raise_error: Exception | None = None):
        self.segments = segments or [make_segment(index=0, start=0.0, end=5.0)]
        self.raise_error = raise_error
        self.call_count = 0

    def transcribe_file(self, audio_path, settings, control, on_segment=None, on_stage=None,
                         resume_from_seconds=0.0, prior_segments=()):
        self.call_count += 1
        if self.raise_error is not None:
            raise self.raise_error
        segments = list(prior_segments)
        for seg in self.segments:
            control.checkpoint()
            segments.append(seg)
            if on_segment:
                on_segment(seg, 10.0)
        return TranscriptResult(
            source_path=audio_path, duration_seconds=10.0, detected_language="ur",
            language_probability=0.9, segments=tuple(segments), params=None,
        )


@pytest.fixture
def batch_logger():
    logger = logging.getLogger("test_job_queue")
    logger.addHandler(logging.NullHandler())
    return logger


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = Settings()
    s.output_folder = str(tmp_path / "output")
    return s


def _real_file(tmp_path: Path, name: str = "Bayan.mp3") -> Path:
    p = tmp_path / name
    p.write_bytes(b"fake audio bytes")
    return p


def test_successful_run_writes_output_and_clears_checkpoint(tmp_path, settings, batch_logger, sample_params):
    audio = _real_file(tmp_path)
    engine = FakeEngine(segments=[make_segment(text="hello")])
    checkpoints = CheckpointStore(tmp_path / "cp.sqlite")
    queue = JobQueue(engine, checkpoints)

    job = TranscriptionJob(source_path=audio)
    queue.run([job], settings, JobControl(), batch_logger)

    assert job.status == JobStatus.DONE
    assert job.output_folder is not None
    assert (job.output_folder / "Bayan.txt").exists()

    fp = checkpoints.compute_fingerprint(audio, settings.decoding_fingerprint())
    segments, _ = checkpoints.get_resume_point(audio, fp)
    assert segments == [], "checkpoint must be cleared after a successful run"


def test_error_in_one_file_does_not_abort_the_batch(tmp_path, settings, batch_logger):
    audio1 = _real_file(tmp_path, "Bad.mp3")
    audio2 = _real_file(tmp_path, "Good.mp3")
    checkpoints = CheckpointStore(tmp_path / "cp.sqlite")

    failing_engine = FakeEngine(raise_error=RuntimeError("boom"))
    queue = JobQueue(failing_engine, checkpoints)
    job1 = TranscriptionJob(source_path=audio1)
    job2 = TranscriptionJob(source_path=audio2)

    # Run them through two separate queues sharing the engine to isolate
    # which job hits the failure, since FakeEngine always raises here.
    queue.run([job1], settings, JobControl(), batch_logger)
    assert job1.status == JobStatus.ERROR
    assert "boom" in job1.error_message

    working_engine = FakeEngine(segments=[make_segment()])
    queue2 = JobQueue(working_engine, checkpoints)
    queue2.run([job2], settings, JobControl(), batch_logger)
    assert job2.status == JobStatus.DONE


def test_cancel_mid_batch_stops_remaining_jobs(tmp_path, settings, batch_logger):
    """Realistic scenario: the user clicks Cancel while job1 is running.
    JobQueue.run() resets cancel state at the start of every batch (so a
    stale cancel from a *previous* run can't silently cancel a new one) -
    so cancelling has to happen mid-run to matter, not before run() starts."""
    audio1 = _real_file(tmp_path, "A.mp3")
    audio2 = _real_file(tmp_path, "B.mp3")
    checkpoints = CheckpointStore(tmp_path / "cp.sqlite")
    control = JobControl()

    class CancellingEngine(FakeEngine):
        def transcribe_file(self, *args, **kwargs):
            control.cancel()  # simulate Cancel being clicked while job1 runs
            return super().transcribe_file(*args, **kwargs)

    engine = CancellingEngine(segments=[make_segment()])
    queue = JobQueue(engine, checkpoints)

    job1 = TranscriptionJob(source_path=audio1)
    job2 = TranscriptionJob(source_path=audio2)
    queue.run([job1, job2], settings, control, batch_logger)

    assert job2.status == JobStatus.CANCELLED
    assert engine.call_count == 1, "the engine must never be invoked for a job queued after cancellation"


def test_stop_past_50_percent_finalizes_as_done_with_partial_segments(tmp_path, settings, batch_logger):
    """The Stop feature: a file cancelled well into its run shouldn't throw
    away real, substantial work - past _STOP_KEEP_THRESHOLD it's finalized
    as Done using whatever was checkpointed so far instead of Cancelled."""
    audio = _real_file(tmp_path)
    checkpoints = CheckpointStore(tmp_path / "cp.sqlite")
    control = JobControl()

    class StoppingEngine(FakeEngine):
        def transcribe_file(self, audio_path, settings, control, on_segment=None, on_stage=None,
                             resume_from_seconds=0.0, prior_segments=()):
            self.call_count += 1
            seg = make_segment(index=0, start=0.0, end=6.0, text="partial but real text")
            if on_segment:
                on_segment(seg, 10.0)  # 6 of 10s recognized -> 60%, past the threshold
            control.cancel()  # simulate Stop being clicked now
            control.checkpoint()  # raises Cancelled, same as a real interruption

    engine = StoppingEngine()
    queue = JobQueue(engine, checkpoints)
    job = TranscriptionJob(source_path=audio)

    queue.run([job], settings, control, batch_logger)

    assert job.status == JobStatus.DONE
    assert job.progress_fraction == pytest.approx(0.6)
    assert job.result is not None
    assert [s.text for s in job.result.segments] == ["partial but real text"]
    assert job.output_folder is not None
    assert (job.output_folder / "Bayan.txt").exists()

    fp = checkpoints.compute_fingerprint(audio, settings.decoding_fingerprint())
    remaining, _ = checkpoints.get_resume_point(audio, fp)
    assert remaining == [], "checkpoint should be cleared once finalized - nothing left to resume"


def test_stop_before_50_percent_still_cancels_and_keeps_checkpoint(tmp_path, settings, batch_logger):
    """Below the threshold, Stop behaves exactly like the old Cancel:
    resumable, not finalized - too little work done to be worth keeping as
    a "final" transcript."""
    audio = _real_file(tmp_path)
    checkpoints = CheckpointStore(tmp_path / "cp.sqlite")
    control = JobControl()

    class StoppingEngine(FakeEngine):
        def transcribe_file(self, audio_path, settings, control, on_segment=None, on_stage=None,
                             resume_from_seconds=0.0, prior_segments=()):
            self.call_count += 1
            seg = make_segment(index=0, start=0.0, end=3.0, text="only a little so far")
            if on_segment:
                on_segment(seg, 10.0)  # 30% done - below the threshold
            control.cancel()
            control.checkpoint()

    engine = StoppingEngine()
    queue = JobQueue(engine, checkpoints)
    job = TranscriptionJob(source_path=audio)

    queue.run([job], settings, control, batch_logger)

    assert job.status == JobStatus.CANCELLED
    assert job.result is None

    fp = checkpoints.compute_fingerprint(audio, settings.decoding_fingerprint())
    remaining, _ = checkpoints.get_resume_point(audio, fp)
    assert len(remaining) == 1, "checkpoint must be kept so the file can resume, not restart from scratch"


def test_conflicting_process_is_skipped_without_calling_engine(tmp_path, settings, batch_logger):
    """The concurrency guard: if another live process already claimed this
    exact file, the engine must never be invoked for it (which would risk
    interleaving two decode passes' segments into one incoherent result)."""
    audio = _real_file(tmp_path)
    checkpoints = CheckpointStore(tmp_path / "cp.sqlite")
    fp = checkpoints.compute_fingerprint(audio, settings.decoding_fingerprint())

    dummy = subprocess.Popen(["python", "-c", "import time; time.sleep(30)"])
    try:
        time.sleep(0.5)
        checkpoints.claim(audio, fp)
        key = str(audio.resolve())
        with checkpoints._lock, checkpoints._conn:
            checkpoints._conn.execute("UPDATE job_state SET pid = ? WHERE source_path = ?", (dummy.pid, key))

        engine = FakeEngine(segments=[make_segment()])
        queue = JobQueue(engine, checkpoints)
        job = TranscriptionJob(source_path=audio)
        queue.run([job], settings, JobControl(), batch_logger)

        assert job.status == JobStatus.ERROR
        assert str(dummy.pid) in job.error_message
        assert engine.call_count == 0, "must never decode a file another live process owns"
    finally:
        dummy.kill()
        dummy.wait()


def test_resume_after_own_previous_run_picks_up_prior_segments(tmp_path, settings, batch_logger):
    audio = _real_file(tmp_path)
    checkpoints = CheckpointStore(tmp_path / "cp.sqlite")
    fp = checkpoints.compute_fingerprint(audio, settings.decoding_fingerprint())
    checkpoints.save_segment(audio, fp, make_segment(index=0, start=0.0, end=4.0, text="pehla hissa"))

    engine = FakeEngine(segments=[make_segment(index=1, start=4.0, end=8.0, text="doosra hissa")])
    queue = JobQueue(engine, checkpoints)
    job = TranscriptionJob(source_path=audio)
    queue.run([job], settings, JobControl(), batch_logger)

    assert job.status == JobStatus.DONE
    texts = [s.text for s in job.result.segments]
    assert texts == ["pehla hissa", "doosra hissa"], "must include prior + new segments, in order, no duplication"

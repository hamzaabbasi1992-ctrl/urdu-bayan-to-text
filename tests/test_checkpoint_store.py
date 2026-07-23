import sqlite3
import subprocess
import time
from pathlib import Path

from tests.conftest import make_segment


def test_fresh_file_has_no_resume_point(checkpoint_store, fake_audio_file):
    fp = checkpoint_store.compute_fingerprint(fake_audio_file, "settings-a")
    segments, resume_from = checkpoint_store.get_resume_point(fake_audio_file, fp)
    assert segments == []
    assert resume_from == 0.0


def test_save_and_resume(checkpoint_store, fake_audio_file):
    fp = checkpoint_store.compute_fingerprint(fake_audio_file, "settings-a")
    checkpoint_store.save_segment(fake_audio_file, fp, make_segment(index=0, start=0.0, end=5.0))
    checkpoint_store.save_segment(fake_audio_file, fp, make_segment(index=1, start=5.0, end=10.0))

    segments, resume_from = checkpoint_store.get_resume_point(fake_audio_file, fp)
    assert len(segments) == 2
    assert resume_from == 10.0


def test_mismatched_fingerprint_wipes_stale_checkpoint(checkpoint_store, fake_audio_file):
    fp_old = checkpoint_store.compute_fingerprint(fake_audio_file, "old-settings")
    checkpoint_store.save_segment(fake_audio_file, fp_old, make_segment())

    fp_new = checkpoint_store.compute_fingerprint(fake_audio_file, "new-settings")
    segments, resume_from = checkpoint_store.get_resume_point(fake_audio_file, fp_new)
    assert segments == []
    assert resume_from == 0.0

    # the stale rows must actually be gone, not just ignored
    segments_again, _ = checkpoint_store.get_resume_point(fake_audio_file, fp_old)
    assert segments_again == []


def test_clear_removes_all_rows(checkpoint_store, fake_audio_file):
    fp = checkpoint_store.compute_fingerprint(fake_audio_file, "settings-a")
    checkpoint_store.save_segment(fake_audio_file, fp, make_segment())
    checkpoint_store.clear(fake_audio_file)

    segments, _ = checkpoint_store.get_resume_point(fake_audio_file, fp)
    assert segments == []


def test_hallucination_pattern_survives_round_trip(checkpoint_store, fake_audio_file):
    fp = checkpoint_store.compute_fingerprint(fake_audio_file, "settings-a")
    seg = make_segment(text="گلگے گلگے گلگے", hallucination_pattern="گلگے")
    checkpoint_store.save_segment(fake_audio_file, fp, seg)

    segments, _ = checkpoint_store.get_resume_point(fake_audio_file, fp)
    assert segments[0].hallucination_pattern == "گلگے"


def test_schema_migrates_from_pre_existing_database(tmp_path, fake_audio_file):
    """A checkpoints.sqlite created before hallucination_pattern/pid existed
    must not error - it should transparently gain the new columns."""
    old_db_path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(str(old_db_path))
    conn.executescript(
        """
        CREATE TABLE job_state (source_path TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, updated_at REAL NOT NULL);
        CREATE TABLE segments (
            source_path TEXT NOT NULL, seg_index INTEGER NOT NULL, start REAL NOT NULL, end REAL NOT NULL,
            text TEXT NOT NULL, avg_logprob REAL NOT NULL, no_speech_prob REAL NOT NULL, words_json TEXT,
            PRIMARY KEY (source_path, seg_index)
        );
        """
    )
    conn.commit()
    conn.close()

    from app.core.checkpoint_store import CheckpointStore

    store = CheckpointStore(old_db_path)  # must not raise
    fp = store.compute_fingerprint(fake_audio_file, "post-migration")
    store.save_segment(fake_audio_file, fp, make_segment(hallucination_pattern="گلگے"))
    segments, _ = store.get_resume_point(fake_audio_file, fp)
    assert segments[0].hallucination_pattern == "گلگے"


# --- concurrency: real spawned processes, not mocks - this is exactly what
# caught a real ctypes bug (OpenProcess succeeding for an already-exited
# process) that a mocked test would never have found. ---

def test_own_pid_never_self_conflicts(checkpoint_store, fake_audio_file):
    fp = checkpoint_store.compute_fingerprint(fake_audio_file, "settings-a")
    checkpoint_store.claim(fake_audio_file, fp)
    assert checkpoint_store.find_conflicting_process(fake_audio_file) is None


def test_detects_and_clears_conflict_with_real_process(checkpoint_store, fake_audio_file):
    fp = checkpoint_store.compute_fingerprint(fake_audio_file, "settings-a")
    checkpoint_store.claim(fake_audio_file, fp)

    dummy = subprocess.Popen(["python", "-c", "import time; time.sleep(30)"])
    try:
        time.sleep(0.5)
        key = str(fake_audio_file.resolve())
        with checkpoint_store._lock, checkpoint_store._conn:
            checkpoint_store._conn.execute("UPDATE job_state SET pid = ? WHERE source_path = ?", (dummy.pid, key))

        assert checkpoint_store.find_conflicting_process(fake_audio_file) == dummy.pid
    finally:
        dummy.kill()
        dummy.wait()

    time.sleep(0.5)
    assert checkpoint_store.find_conflicting_process(fake_audio_file) is None

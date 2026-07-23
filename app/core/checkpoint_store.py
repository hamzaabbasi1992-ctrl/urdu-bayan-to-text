"""Crash-safe auto-save: every recognized segment is written to SQLite as it
arrives, so an interrupted run (power loss, crash, or a deliberate cancel)
can resume from the last completed segment instead of starting over.

A checkpoint is only considered valid for resuming if it matches the exact
same file (by size and modified-time) and the same model - anything else is
treated as stale and discarded, and transcription starts fresh.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import hashlib
import os
import sqlite3
import threading
import time
from pathlib import Path

import orjson

from app.core.models import Segment, Word
from app.core.paths import app_data_dir

# ctypes assumes a 32-bit int return type unless told otherwise, which
# silently truncates/misreads OpenProcess's 64-bit HANDLE on 64-bit Windows -
# without these explicit signatures, a handle can read as truthy ("alive")
# even after the process has fully exited.
_kernel32 = ctypes.windll.kernel32
_kernel32.OpenProcess.restype = ctypes.wintypes.HANDLE
_kernel32.OpenProcess.argtypes = [ctypes.wintypes.DWORD, ctypes.wintypes.BOOL, ctypes.wintypes.DWORD]
_kernel32.CloseHandle.restype = ctypes.wintypes.BOOL
_kernel32.CloseHandle.argtypes = [ctypes.wintypes.HANDLE]
_kernel32.GetExitCodeProcess.restype = ctypes.wintypes.BOOL
_kernel32.GetExitCodeProcess.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(ctypes.wintypes.DWORD)]

_STILL_ACTIVE = 259

_SCHEMA = """
CREATE TABLE IF NOT EXISTS job_state (
    source_path TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS segments (
    source_path TEXT NOT NULL,
    seg_index INTEGER NOT NULL,
    start REAL NOT NULL,
    end REAL NOT NULL,
    text TEXT NOT NULL,
    avg_logprob REAL NOT NULL,
    no_speech_prob REAL NOT NULL,
    words_json TEXT,
    PRIMARY KEY (source_path, seg_index)
);
"""


def _pid_is_alive(pid: int) -> bool:
    """Windows-native liveness check - no extra dependency (e.g. psutil) needed.

    Used instead of a time-based "was this updated recently" guess: a PID
    either belongs to a running process or it doesn't, so this can tell
    "another instance is genuinely still working on this file" apart from
    "that instance already exited, safe to resume" with certainty, rather
    than picking an arbitrary timeout that's wrong in one direction or the
    other (too short: misses a real conflict; too long: blocks a
    legitimate quick restart, which happens often on this project).

    OpenProcess succeeding is *not* enough on its own: a process object can
    still be "openable" after it has terminated, as long as something
    somewhere holds a handle to it (verified empirically while testing this -
    even our own test harness's leftover subprocess.Popen handle was enough
    to make a killed process still look "alive"). GetExitCodeProcess's
    STILL_ACTIVE check is what actually distinguishes running from exited.
    """
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        exit_code = ctypes.wintypes.DWORD()
        if not _kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return False
        return exit_code.value == _STILL_ACTIVE
    finally:
        _kernel32.CloseHandle(handle)


def _row_to_segment(row: tuple) -> Segment:
    index, start, end, text, avg_logprob, no_speech_prob, words_json, hallucination_pattern = row
    words: tuple[Word, ...] = ()
    if words_json:
        words = tuple(Word(**w) for w in orjson.loads(words_json))
    return Segment(
        index=index,
        start=start,
        end=end,
        text=text,
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob,
        words=words,
        hallucination_pattern=hallucination_pattern,
    )


class CheckpointStore:
    """Thread-safe SQLite-backed auto-save/resume store, keyed by file path."""

    def __init__(self, db_path: Path | None = None) -> None:
        self._path = db_path or (app_data_dir() / "checkpoints.sqlite")
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after the table already existed.

        CREATE TABLE IF NOT EXISTS (in _SCHEMA) is a no-op against an
        existing table, so a new column needs its own explicit migration -
        this keeps older checkpoint databases (from before a given feature
        existed) working instead of erroring on the new column.
        """
        existing = {row[1] for row in self._conn.execute("PRAGMA table_info(segments)")}
        if "hallucination_pattern" not in existing:
            self._conn.execute("ALTER TABLE segments ADD COLUMN hallucination_pattern TEXT")

        job_state_columns = {row[1] for row in self._conn.execute("PRAGMA table_info(job_state)")}
        if "pid" not in job_state_columns:
            self._conn.execute("ALTER TABLE job_state ADD COLUMN pid INTEGER")

    @staticmethod
    def compute_fingerprint(path: Path, decoding_fingerprint: str) -> str:
        """`decoding_fingerprint` should cover every setting that affects
        recognition (see Settings.decoding_fingerprint), not just the model
        name - otherwise a resumed file could silently mix segments decoded
        under different settings (e.g. different beam_size) into one
        transcript.
        """
        stat = path.stat()
        raw = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime}|{decoding_fingerprint}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def find_conflicting_process(self, path: Path) -> int | None:
        """Return another process's PID if it's still alive and appears to
        own this file's checkpoint right now, else None.

        Guards against two processes both writing segments for the same
        source_path at once - seen for real on this machine, where multiple
        app instances have run concurrently more than once. Without this,
        two unrelated decode passes could interleave rows into one
        incoherent result. PID-based rather than time-based: deterministic
        ("is that process actually still running") instead of a guessed
        timeout that's either too short (misses a real conflict) or too
        long (blocks a legitimate quick restart, which happens often here).
        """
        key = str(path.resolve())
        with self._lock:
            row = self._conn.execute("SELECT pid FROM job_state WHERE source_path = ?", (key,)).fetchone()
        if row is None or row[0] is None:
            return None
        other_pid = row[0]
        if other_pid == os.getpid():
            return None
        return other_pid if _pid_is_alive(other_pid) else None

    def claim(self, path: Path, fingerprint: str) -> None:
        """Record that this process (by PID) now owns work on `path`.

        Call once at the start of processing a file, after confirming
        `find_conflicting_process` returns None - this is what a *later*
        conflict check (from another process) will see.
        """
        key = str(path.resolve())
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO job_state (source_path, fingerprint, updated_at, pid) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(source_path) DO UPDATE SET fingerprint = excluded.fingerprint, "
                "updated_at = excluded.updated_at, pid = excluded.pid",
                (key, fingerprint, time.time(), os.getpid()),
            )

    def get_resume_point(self, path: Path, fingerprint: str) -> tuple[list[Segment], float]:
        """Return (segments already saved, second to resume from).

        Returns ([], 0.0) if there's no usable checkpoint (none exists, or
        the file/model changed since it was written - in which case any
        stale rows for this path are discarded).
        """
        key = str(path.resolve())
        with self._lock:
            row = self._conn.execute(
                "SELECT fingerprint FROM job_state WHERE source_path = ?", (key,)
            ).fetchone()
            if row is None or row[0] != fingerprint:
                self._conn.execute("DELETE FROM job_state WHERE source_path = ?", (key,))
                self._conn.execute("DELETE FROM segments WHERE source_path = ?", (key,))
                self._conn.commit()
                return [], 0.0

            rows = self._conn.execute(
                "SELECT seg_index, start, end, text, avg_logprob, no_speech_prob, words_json, hallucination_pattern "
                "FROM segments WHERE source_path = ? ORDER BY seg_index",
                (key,),
            ).fetchall()

        segments = [_row_to_segment(r) for r in rows]
        resume_from = segments[-1].end if segments else 0.0
        return segments, resume_from

    def save_segment(self, path: Path, fingerprint: str, segment: Segment) -> None:
        key = str(path.resolve())
        words_json = (
            orjson.dumps(
                [{"text": w.text, "start": w.start, "end": w.end, "probability": w.probability} for w in segment.words]
            ).decode("utf-8")
            if segment.words
            else None
        )
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO job_state (source_path, fingerprint, updated_at, pid) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(source_path) DO UPDATE SET fingerprint = excluded.fingerprint, "
                "updated_at = excluded.updated_at, pid = excluded.pid",
                (key, fingerprint, time.time(), os.getpid()),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO segments "
                "(source_path, seg_index, start, end, text, avg_logprob, no_speech_prob, words_json, "
                "hallucination_pattern) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (key, segment.index, segment.start, segment.end, segment.text, segment.avg_logprob,
                 segment.no_speech_prob, words_json, segment.hallucination_pattern),
            )

    def clear(self, path: Path) -> None:
        """Drop all checkpoint data for a file - call once it finishes successfully."""
        key = str(path.resolve())
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM job_state WHERE source_path = ?", (key,))
            self._conn.execute("DELETE FROM segments WHERE source_path = ?", (key,))

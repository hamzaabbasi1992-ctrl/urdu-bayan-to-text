"""Crash-safe auto-save: every recognized segment is written to SQLite as it
arrives, so an interrupted run (power loss, crash, or a deliberate cancel)
can resume from the last completed segment instead of starting over.

A checkpoint is only considered valid for resuming if it matches the exact
same file (by size and modified-time) and the same model - anything else is
treated as stale and discarded, and transcription starts fresh.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from pathlib import Path

import orjson

from app.core.models import Segment, Word
from app.core.paths import app_data_dir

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

    def is_actively_claimed(self, path: Path, within_seconds: float = 300) -> bool:
        """True if another run appears to be actively transcribing this exact
        file right now (its checkpoint was updated within `within_seconds`).

        `updated_at` is refreshed on every `save_segment` call, which happens
        roughly once per recognized segment - so during genuinely active
        transcription it's typically seconds old, not minutes. This is a
        guard against two processes both claiming the same file at once
        (seen for real on this machine: multiple app instances have run
        concurrently more than once) - without it, two decode runs writing
        segments for the same source_path could interleave rows from two
        different, unrelated decode passes into one incoherent result.
        Nothing else in this app currently reaches this state, but the risk
        is real enough to guard against explicitly rather than assume away.
        """
        key = str(path.resolve())
        with self._lock:
            row = self._conn.execute(
                "SELECT updated_at FROM job_state WHERE source_path = ?", (key,)
            ).fetchone()
        if row is None:
            return False
        return (time.time() - row[0]) < within_seconds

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
                "INSERT INTO job_state (source_path, fingerprint, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(source_path) DO UPDATE SET fingerprint = excluded.fingerprint, "
                "updated_at = excluded.updated_at",
                (key, fingerprint, time.time()),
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

"""Regression test for a real reported bug: clicking Pause left the queue
row and progress panel both stuck showing "Transcribing.../Processing"
since job.status stays RUNNING throughout a pause (see
app.core.control.JobControl) - MainWindow now tracks which job is actually
running and flips its is_paused flag immediately on Pause/Resume, refreshing
both displays without waiting for a job_updated signal that won't arrive on
its own while genuinely paused. Same fixture/isolation pattern as
test_main_window_close.py.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QApplication

from app.core.config import Settings
from app.core.job import JobStatus, TranscriptionJob
from app.gui.main_window import MainWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def main_window(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: Settings(output_folder=str(tmp_path))))
    monkeypatch.setattr("app.core.config.config_file", lambda: tmp_path / "config.json")
    with patch("app.gui.main_window.CheckpointStore"), patch("app.gui.main_window.ModelManager"):
        window = MainWindow()
        yield window
        window.deleteLater()


def test_pause_marks_running_job_paused_and_refreshes_display(main_window):
    job = TranscriptionJob(source_path=Path("Bayan.mp3"), status=JobStatus.RUNNING)
    main_window._queue_panel.set_jobs([job])
    main_window._running_job = job
    main_window._worker = MagicMock()

    main_window._pause_batch()

    assert job.is_paused is True
    main_window._worker.pause.assert_called_once()
    assert "Paused" in main_window._queue_panel._list.item(0).text()
    assert "Paused" in main_window._progress_panel._current_label.text()


def test_resume_clears_paused_flag_and_refreshes_display(main_window):
    job = TranscriptionJob(source_path=Path("Bayan.mp3"), status=JobStatus.RUNNING, is_paused=True)
    main_window._running_job = job
    main_window._worker = MagicMock()

    main_window._resume_batch()

    assert job.is_paused is False
    main_window._worker.resume.assert_called_once()
    assert "Processing" in main_window._progress_panel._current_label.text()


def test_pause_with_no_running_job_does_not_crash(main_window):
    main_window._running_job = None
    main_window._worker = MagicMock()

    main_window._pause_batch()  # must not raise

    main_window._worker.pause.assert_called_once()


def test_job_updated_tracks_and_clears_running_job(main_window):
    job = TranscriptionJob(source_path=Path("Bayan.mp3"), status=JobStatus.RUNNING)

    main_window._on_job_updated(job)
    assert main_window._running_job is job

    job.status = JobStatus.DONE
    main_window._on_job_updated(job)
    assert main_window._running_job is None

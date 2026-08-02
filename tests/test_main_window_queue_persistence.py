"""Regression test for a real reported bug: after the app closed (or
crashed), the whole file queue was gone on reopen, not just in-progress
transcription state - the user had to re-add every file by hand.

Same isolation pattern as tests/test_main_window_close.py (monkeypatched
Settings.load, patched CheckpointStore/ModelManager), plus monkeypatching
app.core.queue_store.queue_file so queue.json lands in tmp_path instead of
the real %APPDATA%\\UrduBayanTranscriber.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication

from app.core.config import Settings
from app.core.job import JobStatus
from app.gui.main_window import MainWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def isolated(qapp, tmp_path, monkeypatch):
    """Redirects Settings and the queue file to tmp_path, and stubs out the
    heavy real-resource constructors - yields the queue.json path so tests
    can assert on it directly."""
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: Settings(output_folder=str(tmp_path))))
    monkeypatch.setattr("app.core.config.config_file", lambda: tmp_path / "config.json")
    queue_path = tmp_path / "queue.json"
    monkeypatch.setattr("app.core.queue_store.queue_file", lambda: queue_path)
    with patch("app.gui.main_window.CheckpointStore"), patch("app.gui.main_window.ModelManager"):
        yield queue_path


def test_adding_files_persists_the_queue(isolated, tmp_path):
    window = MainWindow()
    a = tmp_path / "a.mp3"
    b = tmp_path / "b.mp3"
    window._on_files_added([a, b])

    assert isolated.exists()
    reloaded_window_jobs_paths = {job.source_path for job in window._jobs}
    assert reloaded_window_jobs_paths == {a, b}
    window.deleteLater()


def test_a_fresh_window_restores_the_persisted_queue(isolated, tmp_path):
    a = tmp_path / "a.mp3"
    b = tmp_path / "b.mp3"

    first_window = MainWindow()
    first_window._on_files_added([a, b])
    first_window.deleteLater()

    second_window = MainWindow()
    assert {job.source_path for job in second_window._jobs} == {a, b}
    assert all(job.status == JobStatus.QUEUED for job in second_window._jobs)
    second_window.deleteLater()


def test_removing_a_file_persists_the_removal(isolated, tmp_path):
    a = tmp_path / "a.mp3"
    b = tmp_path / "b.mp3"

    first_window = MainWindow()
    first_window._on_files_added([a, b])
    first_window._on_remove_selected([0])  # removes whichever job ended up in row 0
    remaining_after_removal = {job.source_path for job in first_window._jobs}
    first_window.deleteLater()

    second_window = MainWindow()
    assert {job.source_path for job in second_window._jobs} == remaining_after_removal
    assert len(remaining_after_removal) == 1
    second_window.deleteLater()


def test_clear_all_persists_an_empty_queue(isolated, tmp_path):
    first_window = MainWindow()
    first_window._on_files_added([tmp_path / "a.mp3"])
    first_window._on_clear_all()
    first_window.deleteLater()

    second_window = MainWindow()
    assert second_window._jobs == []
    second_window.deleteLater()

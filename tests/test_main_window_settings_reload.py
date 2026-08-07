"""Regression test for a real reported bug: a setting changed outside the
running app (directly in config.json, or via a Settings dialog session that
somehow didn't reach this instance) had no effect until the whole app was
closed and reopened - because MainWindow only ever read Settings.load() once,
at __init__. _start_batch() now reloads from disk first, so a change takes
effect on the next Start click without needing a restart. Same fixture/
isolation pattern as test_main_window_close.py.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication

from app.core.config import Settings
from app.core.job import TranscriptionJob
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


def test_start_batch_reloads_settings_from_disk(main_window, tmp_path, monkeypatch):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"fake audio bytes")
    job = TranscriptionJob(source_path=audio)
    main_window._jobs = [job]
    main_window._queue_panel.set_jobs([job])

    reloaded_settings = Settings(output_folder=str(tmp_path), model_name="changed-model")
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: reloaded_settings))

    with patch("app.gui.main_window.TranscriptionWorker") as mock_worker_cls:
        mock_worker_cls.return_value.isRunning.return_value = False
        main_window._start_batch()

    assert main_window._settings is reloaded_settings
    assert main_window._settings.model_name == "changed-model"


def test_start_batch_reload_propagates_to_transcript_view(main_window, tmp_path, monkeypatch):
    """The transcript view's dictionary/Quran/AI settings must also refresh -
    not just self._settings - or a toggle changed externally would still
    look stale in the currently-open transcript view."""
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"fake audio bytes")
    job = TranscriptionJob(source_path=audio)
    main_window._jobs = [job]
    main_window._queue_panel.set_jobs([job])

    reloaded_settings = Settings(
        output_folder=str(tmp_path), enable_dictionary_check=True, enable_quran_check=True, ai_provider="google"
    )
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: reloaded_settings))

    with patch("app.gui.main_window.TranscriptionWorker") as mock_worker_cls:
        mock_worker_cls.return_value.isRunning.return_value = False
        main_window._start_batch()

    assert main_window._transcript_view._dictionary_check_enabled is True
    assert main_window._transcript_view._quran_check_enabled is True
    assert main_window._transcript_view._ai_provider == "google"

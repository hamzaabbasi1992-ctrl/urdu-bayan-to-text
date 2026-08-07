"""Regression coverage for a small but easy-to-silently-break wiring point:
MainWindow._on_file_selected() must propagate the selected job's audio path
(and Settings/ModelManager) to TranscriptView.set_recheck_context() so the
"Re-check Low-Confidence Words…" button knows what file/model to use -
added alongside that feature. Same fixture/isolation pattern as
test_main_window_pause_display.py.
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


def test_selecting_a_job_with_existing_audio_sets_recheck_context(main_window, tmp_path):
    audio = tmp_path / "bayan.mp3"
    audio.write_bytes(b"fake audio bytes")
    job = TranscriptionJob(source_path=audio)

    main_window._on_file_selected(job)

    assert main_window._transcript_view._recheck_source_path == audio
    assert main_window._transcript_view._recheck_settings is main_window._settings
    assert main_window._transcript_view._recheck_model_manager is main_window._model_manager
    assert main_window._transcript_view._recheck_btn.isEnabled()


def test_selecting_a_job_with_missing_audio_clears_recheck_context(main_window, tmp_path):
    missing_audio = tmp_path / "gone.mp3"  # never written
    job = TranscriptionJob(source_path=missing_audio)

    main_window._on_file_selected(job)

    assert main_window._transcript_view._recheck_source_path is None
    assert not main_window._transcript_view._recheck_btn.isEnabled()


def test_deselecting_clears_recheck_context(main_window, tmp_path):
    audio = tmp_path / "bayan.mp3"
    audio.write_bytes(b"fake audio bytes")
    main_window._on_file_selected(TranscriptionJob(source_path=audio))

    main_window._on_file_selected(None)

    assert main_window._transcript_view._recheck_source_path is None
    assert not main_window._transcript_view._recheck_btn.isEnabled()

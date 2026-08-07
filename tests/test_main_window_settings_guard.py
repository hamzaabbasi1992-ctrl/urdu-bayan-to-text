"""Regression test for an audit finding: _open_settings() applies the
dialog's changes straight onto self._settings in place, and that same
object is handed by reference to the background TranscriptionWorker/
JobQueue for the duration of a batch - nothing stopped opening Settings and
clicking OK mid-batch, which could hand the running (or next-queued) file
an inconsistent mix of old/new parameters. _open_settings() now refuses to
open the dialog at all while a batch is running. Same fixture/isolation
pattern as test_main_window_pause_display.py.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.core.config import Settings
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


def test_open_settings_is_blocked_while_a_batch_is_running(main_window):
    main_window._worker = MagicMock()
    main_window._worker.isRunning.return_value = True
    original_model_name = main_window._settings.model_name

    with (
        patch("app.gui.main_window.SettingsDialog") as mock_dialog_cls,
        patch.object(QMessageBox, "information") as mock_info,
    ):
        main_window._open_settings()

    mock_dialog_cls.assert_not_called()
    mock_info.assert_called_once()
    assert main_window._settings.model_name == original_model_name


def test_open_settings_opens_normally_when_no_batch_is_running(main_window):
    main_window._worker = None

    with patch("app.gui.main_window.SettingsDialog") as mock_dialog_cls:
        mock_dialog_cls.return_value.exec.return_value = False
        main_window._open_settings()

    mock_dialog_cls.assert_called_once()


def test_open_settings_opens_normally_after_worker_finishes(main_window):
    main_window._worker = MagicMock()
    main_window._worker.isRunning.return_value = False

    with patch("app.gui.main_window.SettingsDialog") as mock_dialog_cls:
        mock_dialog_cls.return_value.exec.return_value = False
        main_window._open_settings()

    mock_dialog_cls.assert_called_once()

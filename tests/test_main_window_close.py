"""Regression test for a real reported bug: closing the main window while a
transcription was running gave no confirmation at all, so an accidental
click on the window's X button silently cancelled real, in-progress work.

Settings.load()/CheckpointStore()/ModelManager() are monkeypatched to avoid
touching the real %APPDATA%\\UrduBayanTranscriber files MainWindow.__init__
would otherwise hit - same isolation principle as every other test in this
suite (see conftest.py), just applied here since MainWindow itself isn't
normally constructed in tests. config_file is *also* monkeypatched (not just
Settings.load) because closeEvent() calls self._settings.save() on a normal
close - without this, that write lands on the real config.json, silently
clobbering the user's actual output_folder/window size with this test's
tmp_path (a real incident this comment now prevents a repeat of).
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtGui import QCloseEvent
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


def _fake_running_worker():
    worker = MagicMock()
    worker.isRunning.return_value = True
    return worker


def test_close_with_running_job_asks_for_confirmation(main_window):
    main_window._worker = _fake_running_worker()
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as mock_question:
        main_window.closeEvent(QCloseEvent())
        assert mock_question.called


def test_answering_no_keeps_window_open_and_does_not_cancel(main_window):
    worker = _fake_running_worker()
    main_window._worker = worker
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
        event = QCloseEvent()
        main_window.closeEvent(event)

    assert event.isAccepted() is False
    worker.cancel.assert_not_called()


def test_answering_yes_proceeds_to_cancel(main_window):
    worker = _fake_running_worker()
    worker.wait.return_value = True
    worker.isRunning.side_effect = [True, False, False]  # running, then stopped after cancel
    main_window._worker = worker
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
        main_window.closeEvent(QCloseEvent())

    worker.cancel.assert_called_once()


def test_close_with_no_job_running_does_not_prompt(main_window):
    main_window._worker = None
    with patch.object(QMessageBox, "question") as mock_question:
        main_window.closeEvent(QCloseEvent())
        assert not mock_question.called

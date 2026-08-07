"""Regression test for a real reported bug: after a batch finished or was
cancelled, the progress panel's label correctly reset to "No file in
progress" but the progress bar/elapsed/remaining fields were left showing
stale values from the last real update (e.g. "80%", "Elapsed: 01:03:05") -
because _on_batch_finished/_on_batch_failed called
ProgressPanel.set_running_state(False) directly instead of the panel's own
reset() (which clears the bar/labels and the running state together). See
app/gui/widgets/progress_panel.py.

Same fixture/isolation pattern as test_main_window_close.py: Settings.load
and config_file are monkeypatched so MainWindow.__init__ never touches the
real %APPDATA%\\UrduBayanTranscriber files.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from unittest.mock import patch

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


def _simulate_stale_progress(window: MainWindow) -> None:
    """Put the progress panel into a state matching a run that was 80% done
    right before finishing/being cancelled - not yet reset."""
    panel = window._progress_panel
    panel.set_running_state(True)
    panel._progress_bar.setValue(80)
    panel._elapsed_label.setText("Elapsed: 01:03:05")
    panel._remaining_label.setText("Remaining: 00:14:53")


def test_batch_finished_clears_stale_progress_bar_and_times(main_window):
    _simulate_stale_progress(main_window)

    with patch.object(QMessageBox, "exec", return_value=0):
        main_window._on_batch_finished()

    panel = main_window._progress_panel
    assert panel._progress_bar.value() == 0
    assert panel._elapsed_label.text() == "Elapsed: 00:00:00"
    assert panel._remaining_label.text() == "Remaining: --:--:--"
    assert panel._current_label.text() == "No file in progress"


def test_batch_failed_clears_stale_progress_bar_and_times(main_window):
    _simulate_stale_progress(main_window)

    with patch.object(QMessageBox, "critical"):
        main_window._on_batch_failed("boom")

    panel = main_window._progress_panel
    assert panel._progress_bar.value() == 0
    assert panel._elapsed_label.text() == "Elapsed: 00:00:00"
    assert panel._remaining_label.text() == "Remaining: --:--:--"
    assert panel._current_label.text() == "No file in progress"

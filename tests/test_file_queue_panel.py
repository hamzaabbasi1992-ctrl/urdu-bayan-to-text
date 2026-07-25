"""FileQueuePanel's folder-memory logic, tested directly rather than through
the real (modal, blocking) QFileDialog - _remember_browse_folder is the
actual logic under test; the dialog itself is just a thin Qt call around it.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import pytest
from PySide6.QtWidgets import QApplication

from app.gui.widgets.file_queue_panel import FileQueuePanel


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


def test_set_browse_folder_sets_initial_state(qapp):
    panel = FileQueuePanel()
    panel.set_browse_folder(r"E:\KHANQAH\AITIKAAF BAYANAT")
    assert panel._browse_folder == r"E:\KHANQAH\AITIKAAF BAYANAT"


def test_remembering_a_folder_updates_state_and_emits_signal(qapp):
    panel = FileQueuePanel()
    received = []
    panel.browse_folder_changed.connect(received.append)

    panel._remember_browse_folder(r"E:\KHANQAH\JUMMAH BAYANS")

    assert panel._browse_folder == r"E:\KHANQAH\JUMMAH BAYANS"
    assert received == [r"E:\KHANQAH\JUMMAH BAYANS"]

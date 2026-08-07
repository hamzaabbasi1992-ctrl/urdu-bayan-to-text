"""FileQueuePanel's folder-memory logic, tested directly rather than through
the real (modal, blocking) QFileDialog - _remember_browse_folder is the
actual logic under test; the dialog itself is just a thin Qt call around it.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app.core.job import JobStatus, TranscriptionJob
from app.gui.widgets.file_queue_panel import FileQueuePanel, _rename_prefill, _row_text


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


# --- renaming ---


def test_rename_prefill_uses_output_folder_name_when_done():
    job = TranscriptionJob(source_path=Path("Bayan.mp3"), status=JobStatus.DONE, output_folder=Path("/out/Bayan"))
    assert _rename_prefill(job) == "Bayan"


def test_rename_prefill_prefers_existing_override_when_done():
    job = TranscriptionJob(
        source_path=Path("Bayan.mp3"),
        status=JobStatus.DONE,
        output_folder=Path("/out/Renamed"),
        output_name_override="Renamed",
    )
    assert _rename_prefill(job) == "Renamed"


def test_rename_prefill_uses_existing_override_before_run():
    job = TranscriptionJob(source_path=Path("Bayan.mp3"), output_name_override="Already Renamed")
    assert _rename_prefill(job) == "Already Renamed"


def test_rename_prefill_falls_back_to_auto_generated_name_before_run():
    job = TranscriptionJob(source_path=Path(r"E:\KHANQAH\Itikaf 2023\21st Shab\Bayan.mp3"))
    assert _rename_prefill(job) == "21st Shab - Bayan"


def test_row_text_shows_override_and_original_name():
    job = TranscriptionJob(source_path=Path("Bayan.mp3"), output_name_override="Lecture 07")
    text = _row_text(job)
    assert "Lecture 07" in text
    assert "Bayan.mp3" in text


def test_row_text_plain_without_override():
    job = TranscriptionJob(source_path=Path("Bayan.mp3"))
    assert _row_text(job) == "Bayan.mp3  —  Queued"


def test_row_text_shows_paused_instead_of_transcribing():
    """Regression test for a real reported bug: pausing left the row stuck
    on "Transcribing..." since job.status stays RUNNING throughout a pause
    (see app.core.control.JobControl - pausing blocks the worker thread, it
    doesn't change status) - is_paused is what the UI actually checks now."""
    job = TranscriptionJob(source_path=Path("Bayan.mp3"), status=JobStatus.RUNNING, is_paused=True)
    assert "Paused" in _row_text(job)
    assert "Transcribing" not in _row_text(job)


def test_row_text_shows_transcribing_when_running_and_not_paused():
    job = TranscriptionJob(source_path=Path("Bayan.mp3"), status=JobStatus.RUNNING, is_paused=False)
    assert "Transcribing" in _row_text(job)


def test_context_menu_label_differs_for_done_vs_queued(qapp):
    panel = FileQueuePanel()
    done_job = TranscriptionJob(source_path=Path("a.mp3"), status=JobStatus.DONE, output_folder=Path("/out/a"))
    queued_job = TranscriptionJob(source_path=Path("b.mp3"))
    panel.set_jobs([done_job, queued_job])

    done_menu = panel._build_context_menu(panel._list.item(0))
    queued_menu = panel._build_context_menu(panel._list.item(1))

    assert [a.text() for a in done_menu.actions()] == ["Rename Output…"]
    assert [a.text() for a in queued_menu.actions()] == ["Rename…"]


def test_prompt_rename_emits_signal_when_name_changes(qapp, monkeypatch):
    panel = FileQueuePanel()
    job = TranscriptionJob(source_path=Path("Bayan.mp3"))
    panel.set_jobs([job])

    monkeypatch.setattr(
        "app.gui.widgets.file_queue_panel.QInputDialog.getText", staticmethod(lambda *a, **k: ("New Name", True))
    )
    received = []
    panel.rename_requested.connect(lambda j, n: received.append((j, n)))

    panel._prompt_rename(job)

    assert received == [(job, "New Name")]


def test_prompt_rename_does_nothing_when_cancelled(qapp, monkeypatch):
    panel = FileQueuePanel()
    job = TranscriptionJob(source_path=Path("Bayan.mp3"))
    panel.set_jobs([job])

    monkeypatch.setattr(
        "app.gui.widgets.file_queue_panel.QInputDialog.getText", staticmethod(lambda *a, **k: ("New Name", False))
    )
    received = []
    panel.rename_requested.connect(lambda j, n: received.append((j, n)))

    panel._prompt_rename(job)

    assert received == []

"""Reopening a past transcript by dragging one of its output files onto the
transcript view - resolves via find_json_for_dropped_file, then shares
_load_transcript_json with the existing File > Open Transcript action.

Same isolation pattern as tests/test_main_window_close.py: Settings.load,
config_file, and queue_store.queue_file are all monkeypatched so this never
touches the real %APPDATA%\\UrduBayanTranscriber files.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.core.config import Settings
from app.core.exporters.json_exporter import export_json
from app.core.job import JobStatus
from app.gui.main_window import MainWindow
from tests.conftest import make_result, make_segment


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def main_window(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: Settings(output_folder=str(tmp_path))))
    monkeypatch.setattr("app.core.config.config_file", lambda: tmp_path / "config.json")
    monkeypatch.setattr("app.core.queue_store.queue_file", lambda: tmp_path / "queue.json")
    with patch("app.gui.main_window.CheckpointStore"), patch("app.gui.main_window.ModelManager"):
        window = MainWindow()
        yield window
        window.deleteLater()


def _write_transcript(tmp_path, sample_params, audio_exists=True):
    audio_path = tmp_path / "Bayan.mp3"
    if audio_exists:
        audio_path.write_bytes(b"fake audio")
    result = make_result((make_segment(text="ٹیسٹ"),), sample_params, source_path=str(audio_path))
    json_path = tmp_path / "Bayan.json"
    export_json(result, json_path)
    txt_path = tmp_path / "Bayan.txt"
    txt_path.write_text("ٹیسٹ", encoding="utf-8")
    return json_path, txt_path, audio_path


def test_dropping_the_json_itself_loads_the_transcript(main_window, tmp_path, sample_params):
    json_path, _, _ = _write_transcript(tmp_path, sample_params)

    main_window._on_transcript_file_dropped(json_path)

    assert len(main_window._jobs) == 1
    assert main_window._jobs[0].status == JobStatus.DONE
    assert main_window._jobs[0].result.segments[0].text == "ٹیسٹ"


def test_dropping_a_sibling_output_file_resolves_to_the_json(main_window, tmp_path, sample_params):
    _, txt_path, _ = _write_transcript(tmp_path, sample_params)

    main_window._on_transcript_file_dropped(txt_path)

    assert len(main_window._jobs) == 1
    assert main_window._jobs[0].result.segments[0].text == "ٹیسٹ"


def test_dropping_output_file_wires_up_the_existing_audio(main_window, tmp_path, sample_params):
    json_path, _, audio_path = _write_transcript(tmp_path, sample_params, audio_exists=True)

    main_window._on_transcript_file_dropped(json_path)

    assert main_window._jobs[0].source_path == audio_path


def test_dropping_an_unrecognized_file_shows_message_and_adds_no_job(main_window, tmp_path):
    stray = tmp_path / "notes.pdf"
    stray.write_text("hello")

    with patch.object(QMessageBox, "information") as mock_info:
        main_window._on_transcript_file_dropped(stray)
        assert mock_info.called

    assert main_window._jobs == []


def test_dropping_output_file_with_missing_json_shows_message_and_adds_no_job(main_window, tmp_path):
    orphaned = tmp_path / "Bayan.txt"
    orphaned.write_text("no matching json in this folder", encoding="utf-8")

    with patch.object(QMessageBox, "information") as mock_info:
        main_window._on_transcript_file_dropped(orphaned)
        assert mock_info.called

    assert main_window._jobs == []

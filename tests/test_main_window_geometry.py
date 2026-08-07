"""Regression test for a real reported bug: the app only ever resized to a
saved pixel width/height with no regard for the current screen's actual
bounds or whether the window had been maximized - so closing maximized (or
opening on a smaller/different monitor than last time) reopened as a plain,
oddly-sized window that needed re-maximizing by hand every time. See
MainWindow._restore_window_geometry and closeEvent. Same fixture/isolation
pattern as test_main_window_close.py.

The offscreen Qt platform used for these tests reports an 800x800 available
screen (verified directly) - sizes below are chosen relative to that.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from unittest.mock import patch

import pytest
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication

from app.core.config import Settings
from app.gui.main_window import MainWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


def _make_window(qapp, tmp_path, monkeypatch, **settings_overrides):
    settings = Settings(output_folder=str(tmp_path), **settings_overrides)
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: settings))
    monkeypatch.setattr("app.core.config.config_file", lambda: tmp_path / "config.json")
    with patch("app.gui.main_window.CheckpointStore"), patch("app.gui.main_window.ModelManager"):
        return MainWindow()


def test_oversized_saved_geometry_is_clamped_to_the_screen(qapp, tmp_path, monkeypatch):
    """A size saved on a bigger monitor (or a different machine entirely)
    must not overflow the screen actually available now."""
    window = _make_window(qapp, tmp_path, monkeypatch, window_width=3000, window_height=2000)
    try:
        assert window.width() <= 800
        assert window.height() <= 800
    finally:
        window.deleteLater()


def test_saved_geometry_that_fits_is_used_as_is(qapp, tmp_path, monkeypatch):
    window = _make_window(qapp, tmp_path, monkeypatch, window_width=700, window_height=500)
    try:
        assert window.width() == 700
        assert window.height() == 500
    finally:
        window.deleteLater()


def test_window_maximized_flag_restores_maximized_state(qapp, tmp_path, monkeypatch):
    window = _make_window(qapp, tmp_path, monkeypatch, window_maximized=True)
    try:
        assert window.isMaximized() is True
    finally:
        window.deleteLater()


def test_window_not_maximized_by_default(qapp, tmp_path, monkeypatch):
    window = _make_window(qapp, tmp_path, monkeypatch, window_maximized=False)
    try:
        assert window.isMaximized() is False
    finally:
        window.deleteLater()


def test_close_event_persists_maximized_state_and_normal_size(qapp, tmp_path, monkeypatch):
    """closeEvent must save isMaximized() and the *normal* (un-maximized)
    size via normalGeometry() - saving width()/height() while maximized
    would persist the full-screen dimensions as if they were the normal
    restored size, defeating the whole fix."""
    window = _make_window(qapp, tmp_path, monkeypatch, window_width=700, window_height=500)
    try:
        window.showMaximized()
        window._worker = None  # no transcription running - closeEvent skips the confirmation prompt

        window.closeEvent(QCloseEvent())

        assert window._settings.window_maximized is True
        # The maximized size (800x800 on this offscreen screen) must not have
        # been saved as the "normal" size - the pre-maximize 700x500 should
        # still be what's persisted for next time it's un-maximized.
        assert window._settings.window_width != 800
        assert window._settings.window_height != 800
    finally:
        window.deleteLater()

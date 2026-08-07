"""AudioPlayer.play_range() - lets a single flagged word be replayed in
isolation (see TranscriptView's right-click "Play" action) by seeking to a
start position and auto-pausing once playback crosses the requested end,
rather than needing a dedicated extracted audio-clip file. Mocks the
underlying QMediaPlayer's play/pause/setPosition so this doesn't depend on
a real audio device or a loaded source - only the range-stop bookkeeping in
AudioPlayer itself is under test.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QApplication

from app.gui.widgets.audio_player import AudioPlayer


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def player(qapp):
    widget = AudioPlayer()
    widget._player = MagicMock()
    widget._player.duration.return_value = 60_000  # a plausible 1-minute file, for the time label
    yield widget
    widget.deleteLater()


def test_play_range_seeks_to_start_and_plays(player):
    player.play_range(2.0, 2.6)

    player._player.setPosition.assert_called_once_with(2000)
    player._player.play.assert_called_once()
    assert player._range_end_ms == 2600


def test_position_reaching_range_end_pauses_and_clears(player):
    player.play_range(2.0, 2.6)

    player._on_position_changed(2600)

    player._player.pause.assert_called_once()
    assert player._range_end_ms is None


def test_position_before_range_end_does_not_pause(player):
    player.play_range(2.0, 2.6)

    player._on_position_changed(2300)

    player._player.pause.assert_not_called()
    assert player._range_end_ms == 2600


def test_plain_seek_cancels_a_pending_range_stop(player):
    player.play_range(2.0, 2.6)

    player.seek_to_seconds(10.0)

    assert player._range_end_ms is None

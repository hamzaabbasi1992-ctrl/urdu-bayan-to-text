"""Built-in playback transport: play/pause/seek/speed, backed by Qt Multimedia.

Qt Multimedia (Windows Media Foundation backend) natively decodes mp3, wav,
m4a, aac, ogg, flac, and mp4 on Windows, so no extra decoding step is needed
just for playback.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

from app.core.exporters.timecode import format_hms

_SPEED_OPTIONS = ["0.5x", "0.75x", "1.0x", "1.25x", "1.5x", "2.0x"]


class AudioPlayer(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._player = QMediaPlayer(self)
        self._audio_output = QAudioOutput(self)
        self._player.setAudioOutput(self._audio_output)
        # Set by play_range() below, cleared once reached - lets a single
        # flagged word be played in isolation (e.g. from the transcript
        # view's right-click menu) without a dedicated "clip" file, by just
        # pausing playback once position passes the requested end point.
        self._range_end_ms: int | None = None

        self._play_btn = QPushButton("Play")
        self._play_btn.setEnabled(False)
        self._play_btn.clicked.connect(self._toggle_play)

        self._position_slider = QSlider(Qt.Orientation.Horizontal)
        self._position_slider.setRange(0, 0)
        self._position_slider.sliderMoved.connect(self._player.setPosition)

        self._time_label = QLabel("00:00:00 / 00:00:00")

        self._speed_box = QComboBox()
        self._speed_box.addItems(_SPEED_OPTIONS)
        self._speed_box.setCurrentText("1.0x")
        self._speed_box.currentTextChanged.connect(self._on_speed_changed)

        controls = QHBoxLayout()
        controls.addWidget(self._play_btn)
        controls.addWidget(self._position_slider, 1)
        controls.addWidget(self._time_label)
        controls.addWidget(self._speed_box)

        layout = QVBoxLayout(self)
        layout.addLayout(controls)

        self._player.positionChanged.connect(self._on_position_changed)
        self._player.durationChanged.connect(self._on_duration_changed)
        self._player.playbackStateChanged.connect(self._on_playback_state_changed)

    def load(self, path: Path) -> None:
        self._player.setSource(QUrl.fromLocalFile(str(path)))
        self._play_btn.setEnabled(True)
        self._play_btn.setText("Play")

    def seek_to_seconds(self, seconds: float) -> None:
        self._range_end_ms = None  # a plain seek cancels any pending range-stop
        self._player.setPosition(int(seconds * 1000))
        if self._player.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
            self._player.play()

    def play_range(self, start_seconds: float, end_seconds: float) -> None:
        """Play just [start_seconds, end_seconds), then pause - used to
        re-listen to a single flagged word in isolation rather than the
        whole line, at whatever speed is currently selected."""
        self._range_end_ms = int(end_seconds * 1000)
        self._player.setPosition(int(start_seconds * 1000))
        self._player.play()

    def _toggle_play(self) -> None:
        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
        else:
            self._player.play()

    def _on_speed_changed(self, text: str) -> None:
        self._player.setPlaybackRate(float(text.rstrip("x")))

    def _on_position_changed(self, position_ms: int) -> None:
        self._position_slider.blockSignals(True)
        self._position_slider.setValue(position_ms)
        self._position_slider.blockSignals(False)
        self._update_time_label(position_ms)
        if self._range_end_ms is not None and position_ms >= self._range_end_ms:
            self._range_end_ms = None
            self._player.pause()

    def _on_duration_changed(self, duration_ms: int) -> None:
        self._position_slider.setRange(0, duration_ms)
        self._update_time_label(self._player.position())

    def _on_playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        self._play_btn.setText("Pause" if state == QMediaPlayer.PlaybackState.PlayingState else "Play")

    def _update_time_label(self, position_ms: int) -> None:
        position = format_hms(position_ms / 1000)
        total = format_hms(self._player.duration() / 1000)
        self._time_label.setText(f"{position} / {total}")

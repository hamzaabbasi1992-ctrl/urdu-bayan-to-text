"""Batch progress: current file, progress bar, elapsed/remaining time, transport buttons."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from app.core.exporters.timecode import format_hms
from app.core.job import TranscriptionJob


class ProgressPanel(QWidget):
    start_requested = Signal()
    pause_requested = Signal()
    resume_requested = Signal()
    cancel_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)

        self._current_label = QLabel("No file in progress")
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._elapsed_label = QLabel("Elapsed: 00:00:00")
        self._remaining_label = QLabel("Remaining: --:--:--")

        self._start_btn = QPushButton("Start")
        self._pause_btn = QPushButton("Pause")
        self._resume_btn = QPushButton("Resume")
        self._cancel_btn = QPushButton("Stop")
        self._cancel_btn.setToolTip(
            "Stops the current file. If it's at least halfway done, it's kept and finished as Done\n"
            "with whatever was transcribed so far - otherwise it's cancelled and resumes from here\n"
            "next time you run it. Any other queued files are also stopped."
        )
        self._pause_btn.setEnabled(False)
        self._resume_btn.setEnabled(False)
        self._cancel_btn.setEnabled(False)

        self._start_btn.clicked.connect(self.start_requested)
        self._pause_btn.clicked.connect(self._on_pause_clicked)
        self._resume_btn.clicked.connect(self._on_resume_clicked)
        self._cancel_btn.clicked.connect(self.cancel_requested)

        button_row = QHBoxLayout()
        for button in (self._start_btn, self._pause_btn, self._resume_btn, self._cancel_btn):
            button_row.addWidget(button)

        time_row = QHBoxLayout()
        time_row.addWidget(self._elapsed_label)
        time_row.addWidget(self._remaining_label)

        layout = QVBoxLayout(self)
        layout.addWidget(self._current_label)
        layout.addWidget(self._progress_bar)
        layout.addLayout(time_row)
        layout.addLayout(button_row)

    def _on_pause_clicked(self) -> None:
        self._pause_btn.setEnabled(False)
        self._resume_btn.setEnabled(True)
        self.pause_requested.emit()

    def _on_resume_clicked(self) -> None:
        self._pause_btn.setEnabled(True)
        self._resume_btn.setEnabled(False)
        self.resume_requested.emit()

    def set_running_state(self, running: bool) -> None:
        self._start_btn.setEnabled(not running)
        self._pause_btn.setEnabled(running)
        self._resume_btn.setEnabled(False)
        self._cancel_btn.setEnabled(running)
        if not running:
            self._current_label.setText("No file in progress")

    def update_job(self, job: TranscriptionJob) -> None:
        self._progress_bar.setRange(0, 100)  # self-heal out of any indeterminate state
        verb = "Paused" if job.is_paused else "Processing"
        self._current_label.setText(f"{verb}: {job.source_path.name}")
        self._progress_bar.setValue(int(job.progress_fraction * 100))
        self._elapsed_label.setText(f"Elapsed: {format_hms(job.elapsed_seconds)}")
        remaining = job.estimated_remaining_seconds
        self._remaining_label.setText(
            f"Remaining: {format_hms(remaining) if remaining is not None else '--:--:--'}"
        )

    def set_status(self, message: str, indeterminate: bool = False) -> None:
        """Show a stage message (e.g. model loading) ahead of any per-segment progress."""
        self._current_label.setText(message)
        self._progress_bar.setRange(0, 0 if indeterminate else 100)

    def reset(self) -> None:
        self._progress_bar.setValue(0)
        self._elapsed_label.setText("Elapsed: 00:00:00")
        self._remaining_label.setText("Remaining: --:--:--")
        self.set_running_state(False)

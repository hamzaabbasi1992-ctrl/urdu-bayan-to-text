"""Top-level window: wires the queue panel, progress panel, transcript view,
audio player, and settings dialog to the core pipeline via TranscriptionWorker.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox, QSplitter, QVBoxLayout, QWidget

from app.core.checkpoint_store import CheckpointStore
from app.core.config import Settings
from app.core.exporters.json_exporter import load_json
from app.core.exporters.output_layout import find_json_for_dropped_file, rename_output_folder, write_all_outputs
from app.core.job import JobStatus, TranscriptionJob
from app.core.model_manager import ModelManager
from app.core.models import Segment
from app.core.presets import PRESET_DISPLAY_NAMES
from app.core.queue_store import load_queue, save_queue
from app.gui.widgets.audio_player import AudioPlayer
from app.gui.widgets.file_queue_panel import FileQueuePanel
from app.gui.widgets.progress_panel import ProgressPanel
from app.gui.widgets.settings_dialog import SettingsDialog
from app.gui.widgets.transcript_view import TranscriptView
from app.workers.transcription_worker import TranscriptionWorker

_LOGGER = logging.getLogger("urdu_bayan_transcriber.gui")

_RESUMABLE_STATUSES = (JobStatus.QUEUED, JobStatus.ERROR, JobStatus.CANCELLED)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Urdu Bayan Transcriber")

        self._settings = Settings.load()
        self.resize(self._settings.window_width, self._settings.window_height)

        self._model_manager = ModelManager()
        self._checkpoints = CheckpointStore()
        self._jobs: list[TranscriptionJob] = load_queue()
        self._worker: TranscriptionWorker | None = None

        self._queue_panel = FileQueuePanel()
        self._queue_panel.set_browse_folder(self._settings.last_browse_folder)
        self._queue_panel.set_jobs(self._jobs)
        self._progress_panel = ProgressPanel()
        self._transcript_view = TranscriptView()
        self._transcript_view.set_dictionary_settings(
            self._settings.enable_dictionary_check, self._settings.effective_dictionary_extra_words()
        )
        self._transcript_view.set_ai_settings(self._settings.anthropic_api_key)
        self._audio_player = AudioPlayer()

        left_widget = QWidget()
        left_column = QVBoxLayout(left_widget)
        left_column.addWidget(self._queue_panel, 1)
        left_column.addWidget(self._progress_panel)

        right_widget = QWidget()
        right_column = QVBoxLayout(right_widget)
        right_column.addWidget(self._transcript_view, 1)
        right_column.addWidget(self._audio_player)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

        self._build_menu()
        self._wire_signals()
        self.statusBar().showMessage(self._status_message())

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        open_action = file_menu.addAction("Open Transcript…")
        open_action.triggered.connect(self._open_transcript)
        settings_action = file_menu.addAction("Settings…")
        settings_action.triggered.connect(self._open_settings)

    def _wire_signals(self) -> None:
        self._queue_panel.files_added.connect(self._on_files_added)
        self._queue_panel.remove_selected_requested.connect(self._on_remove_selected)
        self._queue_panel.clear_requested.connect(self._on_clear_all)
        self._queue_panel.file_selected.connect(self._on_file_selected)
        self._queue_panel.browse_folder_changed.connect(self._on_browse_folder_changed)
        self._queue_panel.rename_requested.connect(self._on_rename_requested)
        self._transcript_view.open_transcript_requested.connect(self._on_transcript_file_dropped)

        self._progress_panel.start_requested.connect(self._start_batch)
        self._progress_panel.pause_requested.connect(self._pause_batch)
        self._progress_panel.resume_requested.connect(self._resume_batch)
        self._progress_panel.cancel_requested.connect(self._cancel_batch)

        self._transcript_view.segment_clicked.connect(self._audio_player.seek_to_seconds)
        self._transcript_view.save_requested.connect(self._on_save_corrections)

    # --- queue management ---------------------------------------------------
    def _save_queue(self) -> None:
        """Persist which files are queued and their status, so a crash or an
        accidental window close doesn't lose the whole batch - separate from
        (and in addition to) the per-file segment checkpoint, which already
        survives this on its own."""
        save_queue(self._jobs)

    def _on_files_added(self, paths: list[Path]) -> None:
        existing = {job.source_path for job in self._jobs}
        for path in paths:
            if path in existing:
                continue
            self._jobs.append(TranscriptionJob(source_path=path))
            existing.add(path)
        self._queue_panel.set_jobs(self._jobs)
        self._save_queue()

    def _on_browse_folder_changed(self, folder: str) -> None:
        self._settings.last_browse_folder = folder
        self._settings.save()

    def _on_rename_requested(self, job: TranscriptionJob, new_name: str) -> None:
        """Apply a rename requested from the queue panel. For a finished job
        this also renames the real files already on disk; for one not yet
        run, it just changes what write_all_outputs will use when it does."""
        if job.status == JobStatus.DONE and job.output_folder is not None:
            old_stem = job.output_name_override or job.source_path.stem
            try:
                job.output_folder = rename_output_folder(job.output_folder, old_stem, new_name)
            except (OSError, ValueError) as exc:
                QMessageBox.critical(self, "Could not rename", str(exc))
                return

        job.output_name_override = new_name
        self._queue_panel.refresh_job(job)
        self._save_queue()

    def _on_remove_selected(self, rows: list[int]) -> None:
        for row in rows:
            if 0 <= row < len(self._jobs):
                del self._jobs[row]
        self._queue_panel.set_jobs(self._jobs)
        self._save_queue()

    def _on_clear_all(self) -> None:
        self._jobs = []
        self._queue_panel.set_jobs(self._jobs)
        self._save_queue()

    def _on_file_selected(self, job: TranscriptionJob | None) -> None:
        self._transcript_view.show_result(job.result if job else None)
        if job is not None and job.source_path.exists():
            self._audio_player.load(job.source_path)

    def _on_save_corrections(self) -> None:
        """Re-export every format for the currently selected job using the
        transcript view's current segments (i.e. including any manual
        corrections) - the raw .txt export is unaffected, since it always
        reads Segment.text rather than Segment.display_text.
        """
        job = self._queue_panel.current_selected_job()
        if job is None or job.result is None:
            return

        corrected_result = dataclasses.replace(job.result, segments=self._transcript_view.get_segments())
        try:
            job.output_folder = write_all_outputs(
                corrected_result, Path(self._settings.output_folder), job.output_name_override
            )
        except OSError as exc:
            QMessageBox.critical(self, "Could not save corrections", str(exc))
            return

        job.result = corrected_result
        self._transcript_view.mark_saved()
        self.statusBar().showMessage(f"Corrections saved to {job.output_folder}", 5000)

    # --- reopening a past transcript for review -----------------------------------
    def _open_transcript(self) -> None:
        """File -> Open Transcript…: pick a .json to reopen for review."""
        json_path_str, _ = QFileDialog.getOpenFileName(
            self, "Open Transcript", self._settings.output_folder, "Transcript JSON (*.json)"
        )
        if json_path_str:
            self._load_transcript_json(Path(json_path_str))

    def _on_transcript_file_dropped(self, path: Path) -> None:
        """Handles a file dragged onto the transcript view - any of a
        finished job's output files (.txt, .docx, .srt, ... or the .json
        itself), resolved to its sibling .json via find_json_for_dropped_file.
        """
        json_path = find_json_for_dropped_file(path)
        if json_path is None:
            QMessageBox.information(
                self,
                "Not a recognized transcript file",
                f"Couldn't find a matching transcript (.json) next to:\n{path}",
            )
            return
        self._load_transcript_json(json_path)

    def _load_transcript_json(self, json_path: Path) -> None:
        """Load a previously exported .json back in for review - no
        re-transcribing. This is what makes Review Mode useful after
        closing the app: its segments (with confidence colors) and audio
        player come back exactly as they were right after the original run.
        Shared by the File menu action and by dragging an output file onto
        the transcript view.
        """
        try:
            result = load_json(json_path)
        except Exception as exc:  # noqa: BLE001 - show any parse/format problem to the user, don't crash
            QMessageBox.critical(self, "Could not open transcript", str(exc))
            return

        audio_path = Path(result.source_path)
        if not audio_path.exists():
            QMessageBox.information(
                self,
                "Original audio not found",
                f"The audio file recorded in this transcript is no longer at:\n{audio_path}\n\n"
                "You can still read and search the transcript, but to use Review Mode's "
                "click-to-listen, locate the audio file on the next screen.",
            )
            replacement, _ = QFileDialog.getOpenFileName(self, "Locate the audio file", "", "Audio files (*.*)")
            if replacement:
                audio_path = Path(replacement)

        job = TranscriptionJob(source_path=audio_path)
        job.status = JobStatus.DONE
        job.result = result
        job.duration_seconds = result.duration_seconds
        job.processed_seconds = result.duration_seconds

        self._jobs.append(job)
        self._queue_panel.set_jobs(self._jobs)
        self._queue_panel.select_job(job)  # triggers _on_file_selected, which loads the transcript + audio
        self._save_queue()

    # --- settings ------------------------------------------------------------
    def _status_message(self) -> str:
        preset_name = PRESET_DISPLAY_NAMES.get(self._settings.quality_preset, self._settings.quality_preset)
        return f"Model: {self._settings.model_name}  |  Preset: {preset_name}  |  Output: {self._settings.output_folder}"

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self._settings, self)
        if dialog.exec():
            dialog.apply_to(self._settings)
            self._settings.save()
            self._transcript_view.set_dictionary_settings(
                self._settings.enable_dictionary_check, self._settings.effective_dictionary_extra_words()
            )
            self._transcript_view.set_ai_settings(self._settings.anthropic_api_key)
            self.statusBar().showMessage(self._status_message())

    # --- batch control ---------------------------------------------------------
    def _start_batch(self) -> None:
        if not self._jobs:
            QMessageBox.information(self, "No files", "Add audio files or a folder first.")
            return
        if self._worker is not None and self._worker.isRunning():
            return

        pending_jobs = [job for job in self._jobs if job.status in _RESUMABLE_STATUSES]
        if not pending_jobs:
            QMessageBox.information(self, "Nothing to do", "All files have already been transcribed.")
            return

        for job in pending_jobs:
            job.status = JobStatus.QUEUED
            job.error_message = None
            job.processed_seconds = 0.0
            job.duration_seconds = None
            job.started_at = None
            job.finished_at = None
        self._queue_panel.set_jobs(self._jobs)
        self._save_queue()

        try:
            Path(self._settings.output_folder).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.critical(self, "Invalid output folder", str(exc))
            return

        self._worker = TranscriptionWorker(self._model_manager, self._checkpoints, parent=self)
        self._worker.job_updated.connect(self._on_job_updated)
        self._worker.segment_recognized.connect(self._on_segment_recognized)
        self._worker.stage_changed.connect(self._on_stage_changed)
        self._worker.batch_finished.connect(self._on_batch_finished)
        self._worker.batch_failed.connect(self._on_batch_failed)
        self._worker.start_batch(pending_jobs, self._settings)
        self._progress_panel.set_running_state(True)

    def _pause_batch(self) -> None:
        if self._worker is not None:
            self._worker.pause()

    def _resume_batch(self) -> None:
        if self._worker is not None:
            self._worker.resume()

    def _cancel_batch(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def _on_job_updated(self, job: TranscriptionJob) -> None:
        self._queue_panel.refresh_job(job)
        self._save_queue()
        if job.status == JobStatus.RUNNING:
            self._progress_panel.update_job(job)
        elif job.status == JobStatus.DONE and self._queue_panel.current_selected_job() is job:
            self._transcript_view.show_result(job.result)

    def _on_stage_changed(self, job: TranscriptionJob, message: str, indeterminate: bool) -> None:
        self._progress_panel.set_status(f"{job.source_path.name}: {message}", indeterminate)

    def _on_segment_recognized(self, job: TranscriptionJob, segment: Segment) -> None:
        if self._queue_panel.current_selected_job() is not job:
            return
        if segment.index == 0:
            self._transcript_view.show_result(None)
        self._transcript_view.append_segment(segment)

    def _on_batch_finished(self) -> None:
        self._progress_panel.set_running_state(False)
        self._worker = None

        done = sum(1 for job in self._jobs if job.status == JobStatus.DONE)
        errors = sum(1 for job in self._jobs if job.status == JobStatus.ERROR)
        message = f"Finished: {done} file(s) transcribed."
        if errors:
            message += f"\n{errors} file(s) had errors - see the queue list for details."

        box = QMessageBox(self)
        box.setWindowTitle("Transcription complete")
        box.setText(message)
        open_folder_btn = box.addButton("Open Output Folder", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Close", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is open_folder_btn:
            os.startfile(self._settings.output_folder)  # noqa: S606 - user-initiated, opening own output folder

    def _on_batch_failed(self, message: str) -> None:
        self._progress_panel.set_running_state(False)
        self._worker = None
        QMessageBox.critical(self, "Batch failed", message)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override signature
        if self._worker is not None and self._worker.isRunning():
            answer = QMessageBox.question(
                self,
                "Transcription in progress",
                "A transcription is still running. Close anyway?\n\n"
                "Your progress is checkpointed, so nothing is lost - the current file will "
                "resume from where it stopped the next time you run it.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

            # Cancel only takes effect between segments (see JobControl.checkpoint),
            # so a single long segment (large beam_size, long audio) can take
            # more than a few seconds to actually stop. A short fixed wait()
            # here would let the window disappear while the thread - and the
            # CPU/model it's holding - keeps running invisibly in the
            # background. Pump the event loop instead so the UI stays
            # responsive while we wait for a real stop, up to a generous cap.
            self._worker.cancel()
            self.statusBar().showMessage("Stopping transcription before closing…")
            deadline = time.monotonic() + 30
            while self._worker.isRunning() and time.monotonic() < deadline:
                self._worker.wait(200)
                QApplication.processEvents()
            if self._worker.isRunning():
                _LOGGER.warning("Worker did not stop within 30s on close; forcing termination")
                self._worker.terminate()
                self._worker.wait(2000)
        self._settings.window_width = self.width()
        self._settings.window_height = self.height()
        self._settings.save()
        super().closeEvent(event)

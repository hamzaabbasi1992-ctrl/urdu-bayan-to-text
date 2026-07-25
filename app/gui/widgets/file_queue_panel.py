"""Drag-and-drop file/folder intake plus the batch queue list.

This widget only renders `TranscriptionJob` state handed to it via
`set_jobs`/`refresh_job` and emits signals for user intent - it does not own
the canonical job list (MainWindow does), so there is a single source of
truth for what's queued.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.core.audio_probe import SUPPORTED_EXTENSIONS
from app.core.job import JobStatus, TranscriptionJob

_STATUS_LABELS = {
    JobStatus.QUEUED: "Queued",
    JobStatus.RUNNING: "Transcribing…",
    JobStatus.DONE: "Done",
    JobStatus.ERROR: "Error",
    JobStatus.CANCELLED: "Cancelled",
}


def _row_text(job: TranscriptionJob) -> str:
    label = f"{job.source_path.name}  —  {_STATUS_LABELS[job.status]}"
    if job.status == JobStatus.ERROR and job.error_message:
        label += f"  ({job.error_message})"
    elif job.status == JobStatus.RUNNING and job.duration_seconds:
        label += f"  ({job.progress_fraction * 100:.0f}%)"
    return label


class FileQueuePanel(QWidget):
    files_added = Signal(list)  # list[Path]
    remove_selected_requested = Signal(list)  # list[int] row indices
    clear_requested = Signal()
    file_selected = Signal(object)  # TranscriptionJob | None
    browse_folder_changed = Signal(str)  # emitted after a successful pick, for MainWindow to persist

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._jobs: list[TranscriptionJob] = []
        self._current_job: TranscriptionJob | None = None
        self._browse_folder = ""

        extensions = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        self._drop_label = QLabel(f"Drag audio files or a folder here\n({extensions})")
        self._drop_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drop_label.setObjectName("dropArea")
        self._drop_label.setMinimumHeight(70)

        add_files_btn = QPushButton("Add Files…")
        add_folder_btn = QPushButton("Add Folder…")
        remove_btn = QPushButton("Remove Selected")
        clear_btn = QPushButton("Clear All")
        add_files_btn.clicked.connect(self._pick_files)
        add_folder_btn.clicked.connect(self._pick_folder)
        remove_btn.clicked.connect(self._remove_selected)
        clear_btn.clicked.connect(self.clear_requested)

        button_row = QHBoxLayout()
        button_row.addWidget(add_files_btn)
        button_row.addWidget(add_folder_btn)
        button_row.addWidget(remove_btn)
        button_row.addWidget(clear_btn)

        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._list.currentRowChanged.connect(self._on_current_row_changed)

        layout = QVBoxLayout(self)
        layout.addWidget(self._drop_label)
        layout.addLayout(button_row)
        layout.addWidget(self._list)

    # --- drag & drop -----------------------------------------------------
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        self._emit_collected(paths)
        event.acceptProposedAction()

    # --- intake ------------------------------------------------------------
    def set_browse_folder(self, folder: str) -> None:
        """Called once by MainWindow after Settings loads, so the pickers
        below reopen where the user left off rather than an OS default."""
        self._browse_folder = folder

    def _remember_browse_folder(self, folder: str) -> None:
        self._browse_folder = folder
        self.browse_folder_changed.emit(folder)

    def _pick_files(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select audio files", self._browse_folder, f"Audio files ({patterns})"
        )
        if files:
            self._remember_browse_folder(str(Path(files[0]).parent))
        self._emit_collected([Path(f) for f in files])

    def _pick_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select folder", self._browse_folder)
        if folder:
            self._remember_browse_folder(folder)
            self._emit_collected([Path(folder)])

    def _emit_collected(self, paths: list[Path]) -> None:
        collected: list[Path] = []
        for path in paths:
            if path.is_dir():
                for candidate in sorted(path.rglob("*")):
                    if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                        collected.append(candidate)
            elif path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                collected.append(path)
        if collected:
            self.files_added.emit(collected)

    # --- rendering queue state ---------------------------------------------
    def set_jobs(self, jobs: list[TranscriptionJob]) -> None:
        self._jobs = jobs
        self._list.clear()
        for job in jobs:
            self._list.addItem(QListWidgetItem(_row_text(job)))
        self._current_job = None

    def refresh_job(self, job: TranscriptionJob) -> None:
        try:
            row = self._jobs.index(job)
        except ValueError:
            return
        item = self._list.item(row)
        if item is not None:
            item.setText(_row_text(job))

    def current_selected_job(self) -> TranscriptionJob | None:
        return self._current_job

    def select_job(self, job: TranscriptionJob) -> None:
        """Select `job`'s row, as if the user clicked it (used after re-opening a past transcript)."""
        try:
            row = self._jobs.index(job)
        except ValueError:
            return
        self._list.setCurrentRow(row)

    # --- interaction ---------------------------------------------------------
    def _remove_selected(self) -> None:
        rows = sorted({index.row() for index in self._list.selectedIndexes()}, reverse=True)
        if rows:
            self.remove_selected_requested.emit(rows)

    def _on_current_row_changed(self, row: int) -> None:
        if 0 <= row < len(self._jobs):
            self._current_job = self._jobs[row]
        else:
            self._current_job = None
        self.file_selected.emit(self._current_job)

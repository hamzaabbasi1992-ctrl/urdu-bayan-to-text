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
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.core.audio_probe import SUPPORTED_EXTENSIONS
from app.core.exporters.output_layout import _output_subpath
from app.core.job import JobStatus, TranscriptionJob

_STATUS_LABELS = {
    JobStatus.QUEUED: "Queued",
    JobStatus.RUNNING: "Transcribing…",
    JobStatus.DONE: "Done",
    JobStatus.ERROR: "Error",
    JobStatus.CANCELLED: "Cancelled",
}


def _status_label(job: TranscriptionJob) -> str:
    if job.status == JobStatus.RUNNING and job.is_paused:
        return "Paused"
    return _STATUS_LABELS[job.status]


def _row_text(job: TranscriptionJob) -> str:
    if job.output_name_override:
        label = f"✎ {job.output_name_override}  (from {job.source_path.name})  —  {_status_label(job)}"
    else:
        label = f"{job.source_path.name}  —  {_status_label(job)}"
    if job.status == JobStatus.ERROR and job.error_message:
        label += f"  ({job.error_message})"
    elif job.status == JobStatus.RUNNING and job.duration_seconds:
        label += f"  ({job.progress_fraction * 100:.0f}%)"
    return label


def _rename_prefill(job: TranscriptionJob) -> str:
    """What to prefill the Rename dialog with: the current output name if
    one's already been set (by a run or an earlier rename), or - for a job
    that hasn't run yet - what write_all_outputs would auto-generate, so
    renaming starts from something meaningful rather than blank."""
    if job.output_folder is not None:
        return job.output_name_override or job.output_folder.name
    if job.output_name_override:
        return job.output_name_override
    return _output_subpath(job.source_path).name


class FileQueuePanel(QWidget):
    files_added = Signal(list)  # list[Path]
    remove_selected_requested = Signal(list)  # list[int] row indices
    clear_requested = Signal()
    file_selected = Signal(object)  # TranscriptionJob | None
    browse_folder_changed = Signal(str)  # emitted after a successful pick, for MainWindow to persist
    rename_requested = Signal(object, str)  # (TranscriptionJob, new_name) - MainWindow owns applying it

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

        remove_btn.setToolTip("Ctrl+click or Shift+click to select multiple files first.")

        button_row = QHBoxLayout()
        button_row.addWidget(add_files_btn)
        button_row.addWidget(add_folder_btn)
        button_row.addWidget(remove_btn)
        button_row.addWidget(clear_btn)

        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._list.currentRowChanged.connect(self._on_current_row_changed)
        self._list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list.customContextMenuRequested.connect(self._show_context_menu)

        selection_hint = QLabel("Tip: Ctrl+click or Shift+click to select multiple files, then Remove Selected.")
        selection_hint.setStyleSheet("color: #9a9c9f;")

        layout = QVBoxLayout(self)
        layout.addWidget(self._drop_label)
        layout.addLayout(button_row)
        layout.addWidget(selection_hint)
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

    def _show_context_menu(self, pos) -> None:
        item = self._list.itemAt(pos)
        if item is None:
            return
        menu = self._build_context_menu(item)
        if menu is None:
            return
        menu.exec(self._list.viewport().mapToGlobal(pos))

    def _build_context_menu(self, item: QListWidgetItem) -> QMenu | None:
        """Split out from _show_context_menu so tests can inspect the built
        menu without ever calling QMenu.exec() - it's a compiled Qt method
        that opens a real modal loop and can't be monkeypatched away."""
        row = self._list.row(item)
        if not (0 <= row < len(self._jobs)):
            return None
        job = self._jobs[row]

        menu = QMenu(self)
        label = "Rename Output…" if job.status == JobStatus.DONE else "Rename…"
        rename_action = menu.addAction(label)
        rename_action.triggered.connect(lambda: self._prompt_rename(job))
        return menu

    def _prompt_rename(self, job: TranscriptionJob) -> None:
        """Ask for a new output name and hand it off to MainWindow, which
        owns actually applying it (including, for an already-finished job,
        renaming the real files on disk - see output_layout.rename_output_folder)."""
        current = _rename_prefill(job)
        new_name, ok = QInputDialog.getText(self, "Rename", "New name:", text=current)
        new_name = new_name.strip()
        if ok and new_name and new_name != current:
            self.rename_requested.emit(job, new_name)

    def _on_current_row_changed(self, row: int) -> None:
        if 0 <= row < len(self._jobs):
            self._current_job = self._jobs[row]
        else:
            self._current_job = None
        self.file_selected.emit(self._current_job)

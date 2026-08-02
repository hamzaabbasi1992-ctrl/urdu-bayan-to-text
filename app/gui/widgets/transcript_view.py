"""Read-only-by-default transcript display: click a line to seek audio,
double-click to manually correct it after listening, search to jump to a
match, and a Review Mode that filters down to low-confidence and/or
possibly-looped segments.

Segments are rendered exactly as recognized and colored by Whisper's own
confidence signal, with a separate ⚠ marker for segments the repetition-
loop detector (app.core.hallucination) flagged, a 🔎 marker for segments
containing one or more individually low-confidence words (hover for which
ones and their timestamps) - useful when a single bad word is diluted by an
otherwise-confident segment average - and an opt-in 📖 marker (off by
default, see Settings.enable_dictionary_check) for words not found in the
base Urdu wordlist (app.core.urdu_dictionary). The app itself never
rewrites anything based on any of these signals, they're purely for a
human to check. Double-click editing (whole line), the right-click
quick-fix menu (single flagged word, or collapsing a detected repeat down
to one occurrence), and the "Ask AI" panel (free-text instruction against
the selected line, via Settings.anthropic_api_key - see
app.core.ai_correction) are the exceptions to "never touch the text," and
deliberately so: all three require a human to explicitly pick the fix -
nothing is ever applied automatically, and the AI panel specifically only
ever *suggests*; accepting or rejecting is always a separate, explicit
click - see Segment.corrected_text for how that stays distinct from the
original recognition rather than silently overwriting it.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.core.confidence import ConfidenceLevel, classify, classify_word
from app.core.exporters.timecode import format_hms
from app.core.models import Segment, TranscriptResult, Word
from app.core.urdu_dictionary import is_known_word, split_word, suggest_corrections
from app.workers.ai_correction_worker import AICorrectionWorker

_CONFIDENCE_COLORS = {
    ConfidenceLevel.NORMAL: QColor("#e6e6e6"),
    ConfidenceLevel.LOW: QColor("#e8a33d"),
    ConfidenceLevel.VERY_LOW: QColor("#e5534b"),
}
_CORRECTED_BACKGROUND = QColor("#28361f")
# Distinct from the confidence colors above: a repetition loop can have a
# deceptively HIGH avg_logprob (the model is very "sure" while stuck
# repeating itself), so it needs its own marker rather than reusing red/orange.
_HALLUCINATION_BACKGROUND = QColor("#3a2740")


def _low_confidence_words(segment: Segment) -> list[Word]:
    """Individual words worth double-checking, even if the segment's own
    avg_logprob (an average across the whole segment) looks fine - one bad
    word can be diluted by an otherwise-confident segment. Empty for older/
    resumed transcripts or when word_timestamps was off (segment.words == ()),
    which is not an error, just nothing to flag at word granularity.
    """
    return [w for w in segment.words if classify_word(w.probability) != ConfidenceLevel.NORMAL]


def _unknown_dictionary_words(segment: Segment, enabled: bool, extra_words: frozenset[str]) -> list[str]:
    """Tokens in the segment's *current* display text (not the frozen
    original) not found in the base Urdu wordlist or the user's own
    Islamic-terms/custom-dictionary words. Unlike the confidence/
    hallucination signals above (frozen at decode time, since they're tied
    to numeric decode signals that can't be recomputed from text alone),
    this one legitimately can be recomputed - so a correction that fixes a
    flagged word makes the marker disappear on its own next render.
    """
    if not enabled:
        return []
    return [w for w in segment.display_text.split() if not is_known_word(w, extra_words)]


class TranscriptView(QWidget):
    segment_clicked = Signal(float)  # seconds
    save_requested = Signal()
    open_transcript_requested = Signal(object)  # Path - a file dropped onto this view

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._segments: list[Segment] = []
        self._visible_indices: list[int] = []  # row -> index into self._segments
        self._last_match_row = -1
        self._review_mode = False
        self._editing_row: int | None = None
        self._dirty = False
        self._dictionary_check_enabled = False
        self._dictionary_extra_words: frozenset[str] = frozenset()
        self._ai_api_key = ""
        self._ai_worker: AICorrectionWorker | None = None
        self._ai_pending_seg_index: int | None = None
        self._ai_suggestion: str | None = None

        self._search_box = QLineEdit()
        self._search_box.setPlaceholderText("Search transcript…")
        self._search_box.returnPressed.connect(self._find_next)
        find_btn = QPushButton("Find Next")
        find_btn.clicked.connect(self._find_next)

        search_row = QHBoxLayout()
        search_row.addWidget(self._search_box, 1)
        search_row.addWidget(find_btn)

        self._review_check = QCheckBox("Review Mode (low-confidence or possibly-looped segments only)")
        self._review_check.toggled.connect(self._on_review_toggled)

        self._save_btn = QPushButton("Save Corrections")
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self.save_requested)

        mode_row = QHBoxLayout()
        mode_row.addWidget(self._review_check, 1)
        mode_row.addWidget(self._save_btn)

        hint_label = QLabel(
            "Double-click a line to correct it after listening. Right-click for quick fixes "
            "(replace a flagged word, or remove a detected repeat). Drag a transcript's output "
            "file here to reopen it for review with its audio."
        )
        hint_label.setStyleSheet("color: #9a9c9f;")

        self._list = QListWidget()
        self._list.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._list.itemClicked.connect(self._on_item_clicked)
        self._list.itemDoubleClicked.connect(self._begin_edit)
        self._list.itemChanged.connect(self._on_item_changed)
        self._list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list.customContextMenuRequested.connect(self._show_context_menu)

        self._ai_instruction_edit = QLineEdit()
        self._ai_instruction_edit.setPlaceholderText(
            'Select a line, then describe a fix (e.g. "fix the spelling of the last word")…'
        )
        self._ai_ask_btn = QPushButton("Ask AI")
        self._ai_ask_btn.clicked.connect(self._on_ask_ai_clicked)
        ai_ask_row = QHBoxLayout()
        ai_ask_row.addWidget(self._ai_instruction_edit, 1)
        ai_ask_row.addWidget(self._ai_ask_btn)

        self._ai_status_label = QLabel("")
        self._ai_status_label.setWordWrap(True)
        self._ai_suggestion_label = QLabel("")
        self._ai_suggestion_label.setWordWrap(True)
        self._ai_suggestion_label.setStyleSheet("color: #7fdcc3;")
        self._ai_accept_btn = QPushButton("Accept")
        self._ai_accept_btn.setEnabled(False)
        self._ai_accept_btn.clicked.connect(self._on_ai_accept)
        self._ai_reject_btn = QPushButton("Reject")
        self._ai_reject_btn.setEnabled(False)
        self._ai_reject_btn.clicked.connect(self._on_ai_reject)
        ai_suggestion_row = QHBoxLayout()
        ai_suggestion_row.addWidget(self._ai_suggestion_label, 1)
        ai_suggestion_row.addWidget(self._ai_accept_btn)
        ai_suggestion_row.addWidget(self._ai_reject_btn)

        layout = QVBoxLayout(self)
        layout.addLayout(search_row)
        layout.addLayout(mode_row)
        layout.addWidget(hint_label)
        layout.addWidget(self._list)
        layout.addLayout(ai_ask_row)
        layout.addWidget(self._ai_status_label)
        layout.addLayout(ai_suggestion_row)

    # --- drag & drop: reopening a finished job's output for review ---------
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            # Only the first path is used - dropping a single output file is
            # the supported case; MainWindow resolves it to a .json.
            self.open_transcript_requested.emit(paths[0])
        event.acceptProposedAction()

    def show_result(self, result: TranscriptResult | None) -> None:
        self._segments = list(result.segments) if result else []
        self._last_match_row = -1
        self._dirty = False
        self._save_btn.setEnabled(False)
        self._render()

    def append_segment(self, segment: Segment) -> None:
        """Live-append a newly recognized segment (used while a job is running)."""
        self._segments.append(segment)
        index = len(self._segments) - 1
        if not self._passes_review_filter(segment) or not segment.display_text:
            return
        self._add_row(segment)
        self._visible_indices.append(index)
        self._list.scrollToBottom()

    def get_segments(self) -> tuple[Segment, ...]:
        """Current segments, including any in-app corrections - pulled by
        MainWindow when the user clicks Save Corrections."""
        return tuple(self._segments)

    def mark_saved(self) -> None:
        self._dirty = False
        self._save_btn.setEnabled(False)

    def set_dictionary_settings(self, enabled: bool, extra_words: frozenset[str]) -> None:
        """Called by MainWindow after Settings loads/changes, so an
        already-open transcript reflects a toggle change immediately."""
        self._dictionary_check_enabled = enabled
        self._dictionary_extra_words = extra_words
        self._render()

    def set_ai_settings(self, api_key: str) -> None:
        """Called by MainWindow after Settings loads/changes, same as
        set_dictionary_settings above."""
        self._ai_api_key = api_key

    def _passes_review_filter(self, segment: Segment) -> bool:
        if not self._review_mode:
            return True
        return (
            classify(segment.avg_logprob) != ConfidenceLevel.NORMAL
            or segment.hallucination_pattern is not None
            # Catches a bad word whose effect is diluted by an otherwise-
            # confident segment average - see _low_confidence_words.
            or bool(_low_confidence_words(segment))
        )

    def _on_review_toggled(self, checked: bool) -> None:
        self._review_mode = checked
        self._render()

    def _render(self) -> None:
        self._list.clear()
        self._visible_indices = []
        for index, segment in enumerate(self._segments):
            if not self._passes_review_filter(segment) or not segment.display_text:
                continue
            self._add_row(segment)
            self._visible_indices.append(index)

    def _add_row(self, segment: Segment) -> None:
        item = QListWidgetItem()
        self._style_item(item, segment)
        self._list.addItem(item)

    def _style_item(self, item: QListWidgetItem, segment: Segment) -> None:
        """Set an item's text/color/tooltip from `segment`. Used both when
        adding a new row and when updating one in place after an edit, so a
        single correction never requires rebuilding the whole (potentially
        thousands-of-segments-long) list.
        """
        level = classify(segment.avg_logprob)
        low_conf_words = _low_confidence_words(segment)
        unknown_words = _unknown_dictionary_words(
            segment, self._dictionary_check_enabled, self._dictionary_extra_words
        )
        marker = "✎ " if segment.is_corrected else ""  # pencil icon
        if segment.hallucination_pattern:
            marker += "⚠ "  # possible stuck repetition loop
        if low_conf_words:
            marker += "🔎 "  # one or more specific words worth double-checking
        if unknown_words:
            marker += "📖 "  # word(s) not found in the base Urdu dictionary
        item.setText(f"{marker}[{format_hms(segment.start)}]  {segment.display_text}")
        item.setData(Qt.ItemDataRole.UserRole, segment.start)
        item.setForeground(_CONFIDENCE_COLORS[level])
        if segment.hallucination_pattern:
            item.setBackground(_HALLUCINATION_BACKGROUND)
        elif segment.is_corrected:
            item.setBackground(_CORRECTED_BACKGROUND)
        else:
            item.setBackground(QColor(Qt.GlobalColor.transparent))

        tooltip_lines = []
        if level != ConfidenceLevel.NORMAL:
            tooltip_lines.append(f"avg_logprob={segment.avg_logprob:.2f}  no_speech_prob={segment.no_speech_prob:.2f}")
        if low_conf_words:
            word_list = ", ".join(f"[{format_hms(w.start)}] {w.text.strip()}" for w in low_conf_words)
            tooltip_lines.append(f"Low-confidence word(s) - worth double-checking: {word_list}")
        if unknown_words:
            tooltip_lines.append(
                "Not in the base Urdu dictionary - may be a proper noun/rare word, or a "
                f"recognition error: {', '.join(unknown_words)}"
            )
        if segment.hallucination_pattern:
            tooltip_lines.append(
                f"Possible stuck repetition loop: {segment.hallucination_pattern!r} repeats several times in a row.\n"
                "Listen to confirm - genuine emphatic repetition (dhikr) can occasionally trigger this too."
            )
        if segment.is_corrected:
            tooltip_lines.append(f"Originally recognized as: {segment.text}")
        item.setToolTip("\n".join(tooltip_lines))

    def _segment_index_for_row(self, row: int) -> int | None:
        if 0 <= row < len(self._visible_indices):
            return self._visible_indices[row]
        return None

    # --- editing -----------------------------------------------------------
    def _begin_edit(self, item: QListWidgetItem) -> None:
        row = self._list.row(item)
        seg_index = self._segment_index_for_row(row)
        if seg_index is None:
            return
        segment = self._segments[seg_index]

        self._editing_row = row
        self._list.blockSignals(True)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
        item.setText(segment.display_text)  # edit just the text, not the [timestamp] prefix
        self._list.blockSignals(False)
        self._list.editItem(item)

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        row = self._editing_row
        if row is None or self._list.row(item) != row:
            return
        self._editing_row = None

        seg_index = self._segment_index_for_row(row)
        if seg_index is None:
            return
        self._apply_text_correction(seg_index, item.text())

    def _apply_text_correction(self, seg_index: int, new_text: str) -> None:
        """Set (or clear) a segment's corrected_text and restyle its row in
        place. Shared by full-line editing (double-click) and the
        right-click quick fixes below - both are equally a human explicitly
        choosing a correction, just via a different route.
        """
        segment = self._segments[seg_index]
        new_text = new_text.strip()
        corrected = new_text if new_text and new_text != segment.text else None
        if corrected == segment.corrected_text:
            return
        segment = dataclasses.replace(segment, corrected_text=corrected)
        self._segments[seg_index] = segment
        self._dirty = True
        self._save_btn.setEnabled(True)

        if seg_index not in self._visible_indices:
            return
        # Restyle just this one row (timestamp prefix, color, corrected
        # marker) rather than rebuilding the whole list - matters once a
        # transcript has thousands of segments (an 8-hour lecture).
        # setText() below would itself re-trigger itemChanged, so guard it.
        row = self._visible_indices.index(seg_index)
        item = self._list.item(row)
        self._list.blockSignals(True)
        self._style_item(item, segment)
        self._list.blockSignals(False)

    # --- right-click quick fixes --------------------------------------------
    def _flagged_words_for_menu(self, segment: Segment) -> list[str]:
        """Unique flagged word tokens (low-confidence and/or out-of-
        dictionary) worth offering a quick "replace with" menu for, in the
        order they appear in the segment."""
        words: list[str] = []
        for w in _low_confidence_words(segment):
            core = w.text.strip()
            if core and core not in words:
                words.append(core)
        for w in _unknown_dictionary_words(
            segment, self._dictionary_check_enabled, self._dictionary_extra_words
        ):
            if w not in words:
                words.append(w)
        return words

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
        seg_index = self._segment_index_for_row(row)
        if seg_index is None:
            return None
        segment = self._segments[seg_index]

        menu = QMenu(self)

        if segment.hallucination_pattern:
            collapse_action = menu.addAction("Remove repeated words (keep one)")
            collapse_action.triggered.connect(lambda: self._collapse_repeats(seg_index))
            menu.addSeparator()

        flagged_words = self._flagged_words_for_menu(segment)
        for word in flagged_words:
            word_menu = menu.addMenu(f'Replace "{word}"')
            suggestions = suggest_corrections(word, self._dictionary_extra_words)
            if suggestions:
                for suggestion in suggestions:
                    action = word_menu.addAction(suggestion)
                    action.triggered.connect(
                        lambda checked=False, w=word, s=suggestion: self._replace_word(seg_index, w, s)
                    )
                word_menu.addSeparator()
            else:
                no_suggestions = word_menu.addAction("No suggestions found")
                no_suggestions.setEnabled(False)
                word_menu.addSeparator()
            type_action = word_menu.addAction("Type replacement…")
            type_action.triggered.connect(
                lambda checked=False, w=word: self._prompt_replace_word(seg_index, w)
            )
        if flagged_words:
            menu.addSeparator()

        edit_action = menu.addAction("Edit full line…")
        edit_action.triggered.connect(lambda: self._begin_edit(item))

        return menu

    def _collapse_repeats(self, seg_index: int) -> None:
        """Collapse every consecutive run of the detected repeated phrase
        down to a single occurrence, leaving the rest of the segment
        untouched. Only ever runs when the user explicitly picks this from
        the right-click menu - see app.core.hallucination for why the
        detector itself never does this automatically."""
        segment = self._segments[seg_index]
        pattern = segment.hallucination_pattern
        if not pattern:
            return
        phrase = pattern.split()
        phrase_len = len(phrase)
        words = segment.display_text.split()

        new_words: list[str] = []
        i = 0
        while i < len(words):
            if words[i : i + phrase_len] == phrase:
                j = i
                while words[j : j + phrase_len] == phrase:
                    j += phrase_len
                new_words.extend(phrase)  # keep exactly one occurrence of the run
                i = j
            else:
                new_words.append(words[i])
                i += 1

        self._apply_text_correction(seg_index, " ".join(new_words))

    def _replace_word(self, seg_index: int, old_word: str, new_word: str) -> None:
        """Replace the first token in the segment matching `old_word` (by
        its punctuation-stripped core) with `new_word`, preserving whatever
        leading/trailing punctuation the original token had."""
        segment = self._segments[seg_index]
        _, old_core, _ = split_word(old_word)
        words = segment.display_text.split()
        for i, token in enumerate(words):
            prefix, core, suffix = split_word(token)
            if token == old_word or core == old_core:
                words[i] = f"{prefix}{new_word}{suffix}"
                break
        else:
            return  # word no longer present (segment already edited since the menu was built)

        self._apply_text_correction(seg_index, " ".join(words))

    def _prompt_replace_word(self, seg_index: int, old_word: str) -> None:
        new_word, ok = QInputDialog.getText(
            self, "Replace word", f'Replace "{old_word}" with:', text=old_word
        )
        if ok and new_word.strip():
            self._replace_word(seg_index, old_word, new_word.strip())

    # --- Ask AI (opt-in, cloud-based - see app.core.ai_correction) ---------
    def _on_ask_ai_clicked(self) -> None:
        if self._ai_worker is not None and self._ai_worker.isRunning():
            return  # a request is already in flight

        seg_index = self._segment_index_for_row(self._list.currentRow())
        if seg_index is None:
            self._ai_status_label.setText("Select a line first.")
            return
        instruction = self._ai_instruction_edit.text().strip()
        if not instruction:
            self._ai_status_label.setText('Type an instruction first (e.g. "fix the spelling of the last word").')
            return

        self._clear_ai_suggestion()
        self._ai_pending_seg_index = seg_index
        self._ai_ask_btn.setEnabled(False)
        self._ai_status_label.setText("Asking AI…")

        segment = self._segments[seg_index]
        worker = AICorrectionWorker(self._ai_api_key, segment.display_text, instruction, self)
        worker.succeeded.connect(self._on_ai_succeeded)
        worker.failed.connect(self._on_ai_failed)
        worker.finished.connect(worker.deleteLater)
        self._ai_worker = worker
        worker.start()

    def _on_ai_succeeded(self, suggestion: str) -> None:
        self._ai_ask_btn.setEnabled(True)
        self._ai_status_label.setText("Suggestion ready - review before applying:")
        self._ai_suggestion = suggestion
        self._ai_suggestion_label.setText(suggestion)
        self._ai_accept_btn.setEnabled(True)
        self._ai_reject_btn.setEnabled(True)

    def _on_ai_failed(self, message: str) -> None:
        self._ai_ask_btn.setEnabled(True)
        self._ai_status_label.setText(message)
        self._ai_pending_seg_index = None

    def _on_ai_accept(self) -> None:
        if self._ai_pending_seg_index is None or self._ai_suggestion is None:
            return
        self._apply_text_correction(self._ai_pending_seg_index, self._ai_suggestion)
        self._ai_status_label.setText("Applied.")
        self._ai_instruction_edit.clear()
        self._clear_ai_suggestion()

    def _on_ai_reject(self) -> None:
        self._ai_status_label.setText("Suggestion discarded.")
        self._clear_ai_suggestion()

    def _clear_ai_suggestion(self) -> None:
        self._ai_suggestion = None
        self._ai_pending_seg_index = None
        self._ai_suggestion_label.setText("")
        self._ai_accept_btn.setEnabled(False)
        self._ai_reject_btn.setEnabled(False)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        start = item.data(Qt.ItemDataRole.UserRole)
        if start is not None:
            self.segment_clicked.emit(float(start))

    def _find_next(self) -> None:
        query = self._search_box.text().strip()
        count = self._list.count()
        if not query or count == 0:
            return
        start_row = (self._last_match_row + 1) % count
        for offset in range(count):
            row = (start_row + offset) % count
            if query in self._list.item(row).text():
                self._list.setCurrentRow(row)
                self._list.scrollToItem(self._list.item(row))
                self._last_match_row = row
                return

"""Read-only-by-default transcript display: click a line to seek audio,
double-click to manually correct it after listening, search to jump to a
match, and a Review Mode that filters down to low-confidence and/or
possibly-looped segments.

Segments are rendered exactly as recognized and colored by Whisper's own
confidence signal, with a separate ⚠ marker for segments the repetition-
loop detector (app.core.hallucination) flagged, a 🔎 marker for segments
containing one or more individually low-confidence words (hover for which
ones and their timestamps) - useful when a single bad word is diluted by an
otherwise-confident segment average - an opt-in 📖 marker (off by default,
see Settings.enable_dictionary_check) for words not found in the base Urdu
wordlist (app.core.urdu_dictionary), and an opt-in 📗 marker (off by
default, see Settings.enable_quran_check) for a line that looks like a
Quranic quotation not quite matching the actual verse text
(app.core.quran_reference). The app itself never rewrites anything based
on any of these signals, they're purely for a human to check. Double-click
editing (whole line), the right-click quick-fix menu (single flagged word,
a Quran-text replacement, or collapsing a detected repeat down to one
occurrence), the "Ask AI" panel (free-text instruction against the
selected line), and "AI Review Transcript" (an opt-in batch pass - see
app.core.ai_review - that proofreads every line and flags the ones it
thinks contain a recognition error, with a 🤖 marker) are the exceptions to
"never touch the text," and deliberately so: all of them require a human to
explicitly pick the fix - nothing is ever applied automatically, and every
AI suggestion (single-line or batch) only ever *suggests*; accepting or
rejecting is always a separate, explicit click - see Segment.corrected_text
for how that stays distinct from the original recognition rather than
silently overwriting it.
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
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.core.confidence import ConfidenceLevel, classify, classify_word, low_confidence_words
from app.core.correction_memory import known_correction, record_correction
from app.core.exporters.timecode import format_hms
from app.core.models import Segment, TranscriptResult, Word
from app.core.quran_reference import QuranMatch, find_quran_match, load_surah_names
from app.core.urdu_dictionary import is_known_word, split_word, suggest_corrections
from app.workers.ai_correction_worker import AICorrectionWorker
from app.workers.ai_review_worker import AIReviewWorker
from app.workers.recheck_worker import RecheckWorker

_CONFIDENCE_COLORS = {
    ConfidenceLevel.NORMAL: QColor("#e6e6e6"),
    ConfidenceLevel.LOW: QColor("#e8a33d"),
    ConfidenceLevel.VERY_LOW: QColor("#e5534b"),
}
# Padding around a single flagged word's own [start, end) when played in
# isolation (see word_play_requested/_build_context_menu) - a word's own
# timing can be clipped a little tight, and a bare word with zero
# surrounding context is often harder to judge by ear than one with a touch
# of the neighbouring sounds still attached.
_WORD_PLAY_PADDING_SECONDS = 0.4

_CORRECTED_BACKGROUND = QColor("#28361f")
# Distinct from the confidence colors above: a repetition loop can have a
# deceptively HIGH avg_logprob (the model is very "sure" while stuck
# repeating itself), so it needs its own marker rather than reusing red/orange.
_HALLUCINATION_BACKGROUND = QColor("#3a2740")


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


def _quran_match(segment: Segment, enabled: bool) -> QuranMatch | None:
    """Like _unknown_dictionary_words above: recomputed from the segment's
    *current* display text every render (not frozen at decode time), so a
    correction that fixes the flagged word makes the marker disappear on
    its own. Off by default - see Settings.enable_quran_check."""
    if not enabled:
        return None
    return find_quran_match(segment.display_text)


class TranscriptView(QWidget):
    segment_clicked = Signal(float)  # seconds
    word_play_requested = Signal(float, float)  # start seconds, end seconds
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
        self._quran_check_enabled = False
        self._ai_provider = "ollama"
        self._ai_api_key = ""
        self._ai_worker: AICorrectionWorker | None = None
        self._ai_pending_seg_index: int | None = None
        self._ai_suggestion: str | None = None
        self._ai_review_worker: AIReviewWorker | None = None
        self._ai_review_pending: dict[int, str] = {}  # segment_index -> suggested_text, not yet accepted/rejected
        # True only while stepping through _ai_review_pending (vs the manual,
        # single-line Ask AI flow below) - controls whether Accept/Reject
        # auto-advances to the next flagged line.
        self._ai_review_active = False
        # Set via set_recheck_context() by MainWindow whenever the selected
        # job changes - None until a job with real, on-disk audio is
        # selected, which disables the Re-check button rather than letting
        # it fail on a missing file.
        self._recheck_source_path: Path | None = None
        self._recheck_settings = None
        self._recheck_model_manager = None
        self._recheck_worker: RecheckWorker | None = None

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
            "(play or replace a flagged word, or remove a detected repeat). Drag a transcript's "
            "output file here to reopen it for review with its audio."
        )
        hint_label.setStyleSheet("color: #9a9c9f;")

        self._list = QListWidget()
        self._list.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        # Wrap each segment's text within the available width instead of
        # truncating it behind a horizontal scrollbar - full lines stay
        # readable as the window is resized, with no left/right scrolling
        # needed to see the rest of a long line.
        self._list.setWordWrap(True)
        self._list.setResizeMode(QListView.ResizeMode.Adjust)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self._list.itemClicked.connect(self._on_item_clicked)
        self._list.itemDoubleClicked.connect(self._begin_edit)
        self._list.itemChanged.connect(self._on_item_changed)
        self._list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list.customContextMenuRequested.connect(self._show_context_menu)

        self._ai_review_btn = QPushButton("AI Review Transcript…")
        self._ai_review_btn.setToolTip(
            "Sends every line, in batches, to whichever AI provider is selected in Settings, to "
            "flag likely recognition errors.\nOnly flagged lines are shown to you - nothing is "
            "changed automatically."
        )
        self._ai_review_btn.clicked.connect(self._on_ai_review_clicked)
        self._ai_next_suggestion_btn = QPushButton("Next Suggestion")
        self._ai_next_suggestion_btn.setEnabled(False)
        self._ai_next_suggestion_btn.clicked.connect(self._show_next_ai_review_suggestion)
        self._recheck_btn = QPushButton("Re-check Low-Confidence Words…")
        self._recheck_btn.setEnabled(False)
        self._recheck_btn.setToolTip(
            "Re-decodes each flagged word's own short audio clip a few times (different speeds/"
            "settings) and suggests a replacement if a clearer version was found. Runs fully "
            "locally and free - no AI provider or internet needed. Only suggestions are shown - "
            "nothing changes automatically."
        )
        self._recheck_btn.clicked.connect(self._on_recheck_clicked)
        ai_review_row = QHBoxLayout()
        ai_review_row.addWidget(self._ai_review_btn)
        ai_review_row.addWidget(self._recheck_btn)
        ai_review_row.addWidget(self._ai_next_suggestion_btn)
        ai_review_row.addStretch(1)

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
        layout.addLayout(ai_review_row)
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
        self._add_row(index, segment)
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

    def set_quran_settings(self, enabled: bool) -> None:
        """Called by MainWindow after Settings loads/changes, same as
        set_dictionary_settings above."""
        self._quran_check_enabled = enabled
        self._render()

    def set_ai_settings(self, provider: str, api_key: str) -> None:
        """Called by MainWindow after Settings loads/changes, same as
        set_dictionary_settings above."""
        self._ai_provider = provider
        self._ai_api_key = api_key

    def set_recheck_context(self, source_path: Path | None, settings, model_manager) -> None:
        """Called by MainWindow whenever the selected job changes - gives
        the Re-check feature what it needs (the original on-disk audio, the
        decode settings the file was transcribed with, and a model_manager
        to reuse/load the model from). `source_path` is None when no job is
        selected or its audio file no longer exists on disk, which disables
        the button rather than letting a click fail partway through."""
        self._recheck_source_path = source_path
        self._recheck_settings = settings
        self._recheck_model_manager = model_manager
        is_recheck_running = self._recheck_worker is not None and self._recheck_worker.isRunning()
        self._recheck_btn.setEnabled(source_path is not None and not is_recheck_running)

    def _passes_review_filter(self, segment: Segment) -> bool:
        if not self._review_mode:
            return True
        return (
            classify(segment.avg_logprob) != ConfidenceLevel.NORMAL
            or segment.hallucination_pattern is not None
            # Catches a bad word whose effect is diluted by an otherwise-
            # confident segment average - see low_confidence_words.
            or bool(low_confidence_words(segment))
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
            self._add_row(index, segment)
            self._visible_indices.append(index)

    def _add_row(self, seg_index: int, segment: Segment) -> None:
        item = QListWidgetItem()
        self._style_item(item, seg_index, segment)
        self._list.addItem(item)

    def _style_item(self, item: QListWidgetItem, seg_index: int, segment: Segment) -> None:
        """Set an item's text/color/tooltip from `segment`. Used both when
        adding a new row and when updating one in place after an edit, so a
        single correction never requires rebuilding the whole (potentially
        thousands-of-segments-long) list.
        """
        level = classify(segment.avg_logprob)
        low_conf_words = low_confidence_words(segment)
        unknown_words = _unknown_dictionary_words(
            segment, self._dictionary_check_enabled, self._dictionary_extra_words
        )
        quran_match = _quran_match(segment, self._quran_check_enabled)
        marker = "✎ " if segment.is_corrected else ""  # pencil icon
        if segment.hallucination_pattern:
            marker += "⚠ "  # possible stuck repetition loop
        if low_conf_words:
            marker += "🔎 "  # one or more specific words worth double-checking
        if unknown_words:
            marker += "📖 "  # word(s) not found in the base Urdu dictionary
        if quran_match:
            marker += "📗 "  # line looks like a Quranic quote that doesn't quite match the verse
        if seg_index in self._ai_review_pending:
            marker += "🤖 "  # AI Review or Re-check flagged this line - see _ai_review_pending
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
        if quran_match:
            surah_name = load_surah_names().get(quran_match.surah, "")
            tooltip_lines.append(
                f"Possible Quran quotation not quite matching Surah {surah_name} {quran_match.surah}:"
                f"{quran_match.ayah} - reference text: {quran_match.reference_text}"
            )
        if segment.is_corrected:
            tooltip_lines.append(f"Originally recognized as: {segment.text}")
        if seg_index in self._ai_review_pending:
            tooltip_lines.append(f"Suggested correction: {self._ai_review_pending[seg_index]}")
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
        old_display = segment.display_text
        new_text = new_text.strip()
        corrected = new_text if new_text and new_text != segment.text else None
        if corrected == segment.corrected_text:
            return
        if corrected is not None:
            self._record_word_level_corrections(old_display, corrected)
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
        self._style_item(item, seg_index, segment)
        self._list.blockSignals(False)

    @staticmethod
    def _record_word_level_corrections(old_text: str, new_text: str) -> None:
        """Log each individual word that changed between old_text and
        new_text to app.core.correction_memory - only when both have the
        same word count, so a structural edit (a Quran-text swap, collapsing
        a detected repeat) that changes how many words there are isn't
        misattributed word-for-word to the wrong pair."""
        old_words = old_text.split()
        new_words = new_text.split()
        if len(old_words) != len(new_words):
            return
        for old_word, new_word in zip(old_words, new_words):
            if old_word != new_word:
                record_correction(old_word, new_word)

    # --- right-click quick fixes --------------------------------------------
    def _flagged_words_for_menu(self, segment: Segment) -> list[str]:
        """Unique flagged word tokens (low-confidence and/or out-of-
        dictionary) worth offering a quick "replace with" menu for, in the
        order they appear in the segment."""
        words: list[str] = []
        for w in low_confidence_words(segment):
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

        quran_match = _quran_match(segment, self._quran_check_enabled)
        if quran_match:
            surah_name = load_surah_names().get(quran_match.surah, "")
            quran_action = menu.addAction(f"Use Quran text (Surah {surah_name} {quran_match.surah}:{quran_match.ayah})…")
            quran_action.triggered.connect(lambda: self._apply_quran_correction(seg_index, quran_match))
            menu.addSeparator()

        low_conf_words = low_confidence_words(segment)
        if low_conf_words:
            for word in low_conf_words:
                play_action = menu.addAction(f"▶ Play \"{word.text.strip()}\" ({word.start:.1f}s)")
                play_action.triggered.connect(lambda checked=False, w=word: self._play_word(w))
            menu.addSeparator()

        flagged_words = self._flagged_words_for_menu(segment)
        for word in flagged_words:
            word_menu = menu.addMenu(f'Replace "{word}"')
            # A word already corrected before (app.core.correction_memory)
            # is offered first and distinctly labeled - a lecture's
            # recurring names/terms tend to get misheard the same way every
            # time, so the fix already made once is usually the right pick
            # again, without needing to hunt for it among generic spelling
            # suggestions below.
            learned = known_correction(word)
            suggestions = [s for s in suggest_corrections(word, self._dictionary_extra_words) if s != learned]
            if learned:
                learned_action = word_menu.addAction(f"✓ {learned} (corrected before)")
                learned_action.triggered.connect(
                    lambda checked=False, w=word, s=learned: self._replace_word(seg_index, w, s)
                )
            if suggestions:
                for suggestion in suggestions:
                    action = word_menu.addAction(suggestion)
                    action.triggered.connect(
                        lambda checked=False, w=word, s=suggestion: self._replace_word(seg_index, w, s)
                    )
                word_menu.addSeparator()
            elif not learned:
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

    def _play_word(self, word: Word) -> None:
        """Play just this one flagged word (plus a little padding) at
        whatever speed is currently selected in the audio player - the
        "listen a few times at normal/slower speed" workflow, scoped down
        to the specific word worth double-checking instead of the whole
        line."""
        start = max(0.0, word.start - _WORD_PLAY_PADDING_SECONDS)
        end = word.end + _WORD_PLAY_PADDING_SECONDS
        self.word_play_requested.emit(start, end)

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

    def _apply_quran_correction(self, seg_index: int, match: QuranMatch) -> None:
        """Replace the matched word span with the verse's actual, fully
        diacritized text - deliberately not stripped to match the rest of
        the plain transcript, the same way Islamic books conventionally set
        Quranic quotations in full Uthmani script even amid otherwise plain
        prose. Only ever runs when the user explicitly picks this from the
        right-click menu, same as every other quick fix here."""
        segment = self._segments[seg_index]
        words = segment.display_text.split()
        if match.start >= len(words) or match.end > len(words):
            return  # segment already edited since the menu was built
        new_words = words[: match.start] + match.reference_text.split() + words[match.end :]
        self._apply_text_correction(seg_index, " ".join(new_words))

    @staticmethod
    def _splice_word(text: str, old_word: str, new_word: str) -> str | None:
        """Replace the first token in `text` matching `old_word` (by its
        punctuation-stripped core) with `new_word`, preserving whatever
        leading/trailing punctuation the original token had. Returns None if
        `old_word` isn't present (the line was already edited since whatever
        built this replacement was computed) - a pure text operation so it
        can be applied against either the segment's live display text
        (_replace_word) or an in-progress suggested line that hasn't been
        applied yet (see RecheckWorker's results merging into
        _ai_review_pending).
        """
        _, old_core, _ = split_word(old_word)
        words = text.split()
        for i, token in enumerate(words):
            prefix, core, suffix = split_word(token)
            if token == old_word or core == old_core:
                words[i] = f"{prefix}{new_word}{suffix}"
                return " ".join(words)
        return None

    def _replace_word(self, seg_index: int, old_word: str, new_word: str) -> None:
        segment = self._segments[seg_index]
        new_text = self._splice_word(segment.display_text, old_word, new_word)
        if new_text is None:
            return  # word no longer present (segment already edited since the menu was built)
        self._apply_text_correction(seg_index, new_text)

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
        worker = AICorrectionWorker(self._ai_provider, self._ai_api_key, segment.display_text, instruction, self)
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
        seg_index = self._ai_pending_seg_index
        # Pop before applying the correction, not after: _apply_text_correction
        # restyles this row immediately, and the 🤖 marker/tooltip read
        # _ai_review_pending live, so popping first is what makes the marker
        # disappear in that same restyle rather than needing a second one.
        self._ai_review_pending.pop(seg_index, None)
        self._apply_text_correction(seg_index, self._ai_suggestion)
        self._ai_status_label.setText("Applied.")
        self._ai_instruction_edit.clear()
        was_review = self._ai_review_active
        self._clear_ai_suggestion()
        if was_review:
            self._show_next_ai_review_suggestion()

    def _on_ai_reject(self) -> None:
        seg_index = self._ai_pending_seg_index
        if seg_index is not None and self._ai_review_pending.pop(seg_index, None) is not None:
            # Rejected - text stays exactly as-is, but the 🤖 marker needs to
            # go away since this line is no longer pending a decision.
            if seg_index in self._visible_indices:
                row = self._visible_indices.index(seg_index)
                self._style_item(self._list.item(row), seg_index, self._segments[seg_index])
        self._ai_status_label.setText("Suggestion discarded.")
        was_review = self._ai_review_active
        self._clear_ai_suggestion()
        if was_review:
            self._show_next_ai_review_suggestion()

    def _clear_ai_suggestion(self) -> None:
        self._ai_suggestion = None
        self._ai_pending_seg_index = None
        self._ai_review_active = False
        self._ai_suggestion_label.setText("")
        self._ai_accept_btn.setEnabled(False)
        self._ai_reject_btn.setEnabled(False)

    # --- AI Review Transcript (opt-in, cloud-based - see app.core.ai_review) ---
    def _on_ai_review_clicked(self) -> None:
        if self._ai_review_worker is not None and self._ai_review_worker.isRunning():
            return  # a review is already in flight

        segments_to_review = [
            (index, segment.display_text) for index, segment in enumerate(self._segments) if segment.display_text.strip()
        ]
        if not segments_to_review:
            self._ai_status_label.setText("Nothing to review.")
            return

        reply = QMessageBox.question(
            self,
            "AI Review Transcript",
            f"This sends all {len(segments_to_review)} line(s) of this transcript to whichever AI "
            "provider is selected in Settings, in batches, to flag likely recognition errors. Only "
            "flagged lines are shown to you afterward for Accept/Reject - nothing is changed "
            "automatically. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._ai_review_btn.setEnabled(False)
        self._ai_status_label.setText(f"Reviewing… 0/{len(segments_to_review)} line(s) sent.")

        worker = AIReviewWorker(self._ai_provider, self._ai_api_key, segments_to_review, self)
        worker.batch_done.connect(self._on_ai_review_batch_done)
        worker.failed.connect(self._on_ai_review_failed)
        worker.finished_review.connect(self._on_ai_review_finished)
        worker.finished.connect(worker.deleteLater)
        self._ai_review_worker = worker
        worker.start()

    def _on_ai_review_batch_done(self, corrections: dict, batch_num: int, total_batches: int) -> None:
        self._ai_review_pending.update(corrections)
        self._ai_status_label.setText(
            f"Reviewing… batch {batch_num}/{total_batches} ({len(self._ai_review_pending)} flagged so far)"
        )
        for seg_index in corrections:
            if seg_index in self._visible_indices:
                row = self._visible_indices.index(seg_index)
                self._style_item(self._list.item(row), seg_index, self._segments[seg_index])
        if self._ai_review_pending:
            self._ai_next_suggestion_btn.setEnabled(True)

    def _on_ai_review_failed(self, message: str) -> None:
        self._ai_review_btn.setEnabled(True)
        # Batches that already completed (batch_done already fired for them)
        # keep their flagged suggestions - only the rest of the run is lost.
        self._ai_status_label.setText(f"AI review stopped: {message}")

    def _on_ai_review_finished(self, total_flagged: int) -> None:
        self._ai_review_btn.setEnabled(True)
        if total_flagged:
            self._ai_status_label.setText(
                f'Review complete - {total_flagged} line(s) flagged. Click "Next Suggestion" to step through them.'
            )
        else:
            self._ai_status_label.setText("Review complete - no likely errors found.")

    # --- Re-check Low-Confidence Words (local, free - see app.core.recheck) ---
    def _on_recheck_clicked(self) -> None:
        if self._recheck_worker is not None and self._recheck_worker.isRunning():
            return  # a re-check is already in flight
        if self._recheck_source_path is None or self._recheck_settings is None or self._recheck_model_manager is None:
            self._ai_status_label.setText("Open a finished transcript with its audio available first.")
            return

        targets = [(i, seg) for i, seg in enumerate(self._segments) if low_confidence_words(seg)]
        total_words = sum(len(low_confidence_words(seg)) for _, seg in targets)
        if total_words == 0:
            self._ai_status_label.setText("No low-confidence words to re-check.")
            return

        reply = QMessageBox.question(
            self,
            "Re-check Low-Confidence Words",
            f"This re-decodes {total_words} flagged word(s) from the original audio, a few times "
            "each (different speeds/settings) - runs fully locally and free, but can take a while "
            "for a long transcript with many flagged words. Only suggested replacements are shown "
            "afterward for Accept/Reject - nothing changes automatically. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._recheck_btn.setEnabled(False)
        self._ai_status_label.setText(f"Re-checking… 0/{total_words} word(s)")

        worker = RecheckWorker(self._recheck_model_manager, self._recheck_settings, self._recheck_source_path, targets, self)
        worker.word_done.connect(self._on_recheck_word_done)
        worker.progress.connect(self._on_recheck_progress)
        worker.finished_recheck.connect(self._on_recheck_finished)
        worker.finished.connect(worker.deleteLater)
        self._recheck_worker = worker
        worker.start()

    def _on_recheck_progress(self, done: int, total: int) -> None:
        self._ai_status_label.setText(f"Re-checking… {done}/{total} word(s)")

    def _on_recheck_word_done(self, seg_index: int, word: Word, suggestion: str | None) -> None:
        """A single flagged word's re-decode finished. If it suggested a
        change, splice it into whatever's currently pending for this
        segment (its live display text, or an earlier suggestion already
        queued for it this same run - a segment can have more than one
        low-confidence word) rather than overwriting a sibling word's
        suggestion."""
        if suggestion is None:
            return
        segment = self._segments[seg_index]
        base_text = self._ai_review_pending.get(seg_index, segment.display_text)
        new_text = self._splice_word(base_text, word.text.strip(), suggestion)
        if new_text is None or new_text == base_text:
            return
        self._ai_review_pending[seg_index] = new_text
        if seg_index in self._visible_indices:
            row = self._visible_indices.index(seg_index)
            self._style_item(self._list.item(row), seg_index, self._segments[seg_index])

    def _on_recheck_finished(self, total_changed: int) -> None:
        self._recheck_btn.setEnabled(self._recheck_source_path is not None)
        if total_changed:
            self._ai_status_label.setText(
                f'Re-check complete - {total_changed} word(s) got a suggested change. '
                'Click "Next Suggestion" to step through them.'
            )
            self._ai_next_suggestion_btn.setEnabled(True)
        else:
            self._ai_status_label.setText("Re-check complete - no clearer alternative found for any flagged word.")

    def _show_next_ai_review_suggestion(self) -> None:
        if not self._ai_review_pending:
            self._ai_next_suggestion_btn.setEnabled(False)
            return
        seg_index = min(self._ai_review_pending)  # earliest segment in the transcript first
        suggestion = self._ai_review_pending[seg_index]
        self._select_segment_row(seg_index)
        self._ai_review_active = True
        self._ai_pending_seg_index = seg_index
        self._ai_suggestion = suggestion
        self._ai_status_label.setText("Suggested correction - review before applying:")
        self._ai_suggestion_label.setText(suggestion)
        self._ai_accept_btn.setEnabled(True)
        self._ai_reject_btn.setEnabled(True)

    def _select_segment_row(self, seg_index: int) -> None:
        if seg_index in self._visible_indices:
            row = self._visible_indices.index(seg_index)
            self._list.setCurrentRow(row)
            self._list.scrollToItem(self._list.item(row))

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

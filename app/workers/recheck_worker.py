"""QThread that re-decodes every low-confidence word across a transcript's
segments, one at a time, off the GUI thread - same pattern as
AIReviewWorker, but calling app.core.recheck (a local Whisper re-decode)
instead of a cloud AI provider. See TranscriptView's "Re-check Low-
Confidence Words…" button.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from app.core.confidence import low_confidence_words
from app.core.config import Settings
from app.core.model_manager import ModelManager
from app.core.models import Segment
from app.core.recheck import recheck_word


class RecheckWorker(QThread):
    # object, not a concrete type, for the same reason ai_review_worker.py's
    # `dict` signal is declared as `object` - Shiboken can't always marshal
    # a plain Python object (a Word instance, or None) across the
    # connection when a stricter type is declared.
    word_done = Signal(int, object, object)  # segment_index, Word, suggested_replacement (str | None)
    progress = Signal(int, int)  # words checked so far, total words to check
    finished_recheck = Signal(int)  # total words with a suggested change

    def __init__(
        self,
        model_manager: ModelManager,
        settings: Settings,
        source_audio: Path,
        segments: list[tuple[int, Segment]],
        parent=None,
    ) -> None:
        """`segments` is [(segment_index, segment), ...] for every segment
        worth scanning - kept as (index, segment) pairs rather than
        assuming contiguous indices, same reasoning as AIReviewWorker."""
        super().__init__(parent)
        self._model_manager = model_manager
        self._settings = settings
        self._source_audio = source_audio
        self._segments = segments

    def run(self) -> None:
        targets = [
            (seg_index, word)
            for seg_index, segment in self._segments
            for word in low_confidence_words(segment)
        ]
        total_changed = 0
        for done, (seg_index, word) in enumerate(targets, start=1):
            try:
                result = recheck_word(self._model_manager, self._settings, self._source_audio, seg_index, word)
                suggestion = result.suggested_replacement()
            except Exception:  # noqa: BLE001 - one bad word shouldn't abort the whole pass
                suggestion = None
            if suggestion is not None:
                total_changed += 1
            self.word_done.emit(seg_index, word, suggestion)
            self.progress.emit(done, len(targets))
        self.finished_recheck.emit(total_changed)

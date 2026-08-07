"""QThread that runs a full-transcript AI review across many batches,
keeping the network calls off the GUI thread - same pattern as
AICorrectionWorker, just iterating batches instead of a single line.
"""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from app.core.ai_review import AIReviewError, request_batch_corrections

# Kept small enough that one batch's input/output tokens stay cheap and a
# single flaky response only costs re-reviewing ~25 lines, not the whole
# transcript - large enough that an hour-long bayan (rougly 100-200
# segments) only needs a handful of API calls rather than one per line.
_BATCH_SIZE = 25


class AIReviewWorker(QThread):
    # dict typed as `object`, not `dict`: PySide6 signals declared with a bare
    # `dict` type fail to marshal a real Python dict payload across the
    # connection (Shiboken can't copy-convert it to a C++ QVariantMap) -
    # `object` is the standard idiom here for passing an arbitrary Python
    # value through unchanged.
    batch_done = Signal(object, int, int)  # {segment_index: corrected_text}, batch_num, total_batches
    failed = Signal(str)  # error message, safe to show directly - stops the run, keeps prior batches' results
    finished_review = Signal(int)  # total segments flagged across every batch

    def __init__(self, provider: str, api_key: str, segments: list[tuple[int, str]], parent=None) -> None:
        """`segments` is [(segment_index, display_text), ...] for every
        segment worth reviewing - the caller has already excluded empty
        ones. Kept as (index, text) pairs rather than assuming contiguous
        indices, since a filtered view could someday review a subset."""
        super().__init__(parent)
        self._provider = provider
        self._api_key = api_key
        self._segments = segments

    def run(self) -> None:
        batches = [self._segments[i : i + _BATCH_SIZE] for i in range(0, len(self._segments), _BATCH_SIZE)]
        total_flagged = 0
        for batch_num, batch in enumerate(batches, start=1):
            indices = [index for index, _ in batch]
            texts = [text for _, text in batch]
            try:
                local_corrections = request_batch_corrections(self._provider, self._api_key, texts)
            except AIReviewError as exc:
                self.failed.emit(str(exc))
                return
            except Exception as exc:  # noqa: BLE001 - surface unexpected failures, don't crash the app
                self.failed.emit(f"Unexpected error: {exc}")
                return

            global_corrections = {indices[local_index]: text for local_index, text in local_corrections.items()}
            total_flagged += len(global_corrections)
            self.batch_done.emit(global_corrections, batch_num, len(batches))

        self.finished_review.emit(total_flagged)

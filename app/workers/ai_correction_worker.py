"""QThread that runs a single AI-assisted correction request, keeping the
network call off the GUI thread - same pattern as TranscriptionWorker.
"""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from app.core.ai_correction import AICorrectionError, request_correction


class AICorrectionWorker(QThread):
    succeeded = Signal(str)  # suggested_text
    failed = Signal(str)  # error message, safe to show directly

    def __init__(self, provider: str, api_key: str, original_text: str, instruction: str, parent=None) -> None:
        super().__init__(parent)
        self._provider = provider
        self._api_key = api_key
        self._original_text = original_text
        self._instruction = instruction

    def run(self) -> None:
        try:
            suggestion = request_correction(self._provider, self._api_key, self._original_text, self._instruction)
        except AICorrectionError as exc:
            self.failed.emit(str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - surface unexpected failures, don't crash the app
            self.failed.emit(f"Unexpected error: {exc}")
            return
        self.succeeded.emit(suggestion)

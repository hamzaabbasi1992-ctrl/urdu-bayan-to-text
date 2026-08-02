"""First GUI-widget test in this repo - constructs a real QApplication/
TranscriptView headlessly and asserts actual Qt widget state, the same
technique used to live-verify SettingsDialog during development. Set before
importing PySide6 so this file is self-contained and doesn't affect other
test files' Qt platform.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from app.core.models import Word
from app.gui.widgets.transcript_view import TranscriptView
from tests.conftest import make_result, make_segment


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


def test_segment_with_low_confidence_word_gets_marker_and_tooltip(qapp, sample_params):
    words = (
        Word(text="ٹھیک", start=0.0, end=64.0, probability=0.95),
        Word(text="گڑبڑ", start=65.0, end=66.0, probability=0.10),  # low confidence
    )
    seg = make_segment(text="ٹھیک گڑبڑ", words=words)
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    item = view._list.item(0)
    assert "🔎" in item.text()
    assert "گڑبڑ" in item.toolTip()
    assert "00:01:05" in item.toolTip()  # format_hms(65.0), the flagged word's start time


def test_segment_with_no_low_confidence_words_has_no_marker(qapp, sample_params):
    words = (
        Word(text="ٹھیک", start=0.0, end=0.5, probability=0.95),
        Word(text="بھی", start=0.5, end=1.0, probability=0.92),
    )
    seg = make_segment(text="ٹھیک بھی", words=words)
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    item = view._list.item(0)
    assert "🔎" not in item.text()


def test_segment_with_empty_words_does_not_crash_or_mark(qapp, sample_params):
    """Older/resumed transcripts, or word_timestamps=False, leave
    segment.words == () - must render fine, not error, not mark."""
    seg = make_segment(text="کوئی الفاظ نہیں", words=())
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    item = view._list.item(0)
    assert "🔎" not in item.text()


def test_review_mode_surfaces_normal_segment_with_a_low_confidence_word(qapp, sample_params):
    """The actual point of word-level detection: a segment whose overall
    avg_logprob is NORMAL can still hide one bad word in the average."""
    words = (
        Word(text="ایک", start=0.0, end=0.3, probability=0.95),
        Word(text="دو", start=0.3, end=0.6, probability=0.95),
        Word(text="گڑبڑ", start=0.6, end=0.9, probability=0.10),
    )
    seg = make_segment(text="ایک دو گڑبڑ", avg_logprob=-0.1, words=words)  # NORMAL by segment-level classify()
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    view._review_check.setChecked(True)
    assert view._list.count() == 1, "segment should be surfaced in Review Mode due to its low-confidence word"


def test_review_mode_hides_a_fully_normal_segment(qapp, sample_params):
    words = (Word(text="ٹھیک", start=0.0, end=0.5, probability=0.95),)
    seg = make_segment(text="ٹھیک", avg_logprob=-0.1, words=words)
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    view._review_check.setChecked(True)
    assert view._list.count() == 0


# --- dictionary check (off by default, opt-in - see Settings.enable_dictionary_check) ---

_GIBBERISH = "ऴिज़्ठक़ॴ"  # Devanagari, not Urdu script at all - guaranteed not in the wordlist


def test_dictionary_marker_absent_when_check_disabled(qapp, sample_params):
    """Default state: the check is off, so even obvious gibberish must not be marked."""
    seg = make_segment(text=f"ٹھیک {_GIBBERISH}")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    item = view._list.item(0)
    assert "📖" not in item.text()


def test_dictionary_marker_present_for_unknown_word_when_enabled(qapp, sample_params):
    seg = make_segment(text=f"اور {_GIBBERISH}")
    view = TranscriptView()
    view.set_dictionary_settings(True, frozenset())
    view.show_result(make_result((seg,), sample_params))

    item = view._list.item(0)
    assert "📖" in item.text()
    assert _GIBBERISH in item.toolTip()


def test_dictionary_marker_absent_for_known_word_when_enabled(qapp, sample_params):
    seg = make_segment(text="اور")
    view = TranscriptView()
    view.set_dictionary_settings(True, frozenset())
    view.show_result(make_result((seg,), sample_params))

    item = view._list.item(0)
    assert "📖" not in item.text()


def test_dictionary_marker_respects_extra_words(qapp, sample_params):
    """A term the user added via Islamic terms/Custom dictionary must never
    be flagged, even though it's absent from the base wordlist."""
    seg = make_segment(text=_GIBBERISH)
    view = TranscriptView()
    view.set_dictionary_settings(True, frozenset({_GIBBERISH}))
    view.show_result(make_result((seg,), sample_params))

    item = view._list.item(0)
    assert "📖" not in item.text()


# --- right-click quick fixes ---


def test_collapse_repeats_keeps_one_occurrence(qapp, sample_params):
    seg = make_segment(text="ٹھیک ہے صبر صبر صبر بہت ضروری ہے", hallucination_pattern="صبر")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    view._collapse_repeats(0)

    assert view._segments[0].display_text == "ٹھیک ہے صبر بہت ضروری ہے"
    assert view._segments[0].is_corrected is True


def test_collapse_repeats_handles_multi_word_phrase(qapp, sample_params):
    seg = make_segment(
        text="شروع اللہ اکبر اللہ اکبر اللہ اکبر ختم", hallucination_pattern="اللہ اکبر"
    )
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    view._collapse_repeats(0)

    assert view._segments[0].display_text == "شروع اللہ اکبر ختم"


def test_collapse_repeats_noop_without_pattern(qapp, sample_params):
    seg = make_segment(text="کوئی تکرار نہیں", hallucination_pattern=None)
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    view._collapse_repeats(0)

    assert view._segments[0].corrected_text is None


def test_replace_word_swaps_flagged_word_and_keeps_rest(qapp, sample_params):
    seg = make_segment(text=f"ٹھیک {_GIBBERISH} ہے")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    view._replace_word(0, _GIBBERISH, "درست")

    assert view._segments[0].display_text == "ٹھیک درست ہے"


def test_replace_word_preserves_trailing_punctuation(qapp, sample_params):
    seg = make_segment(text=f"ٹھیک {_GIBBERISH}۔")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    view._replace_word(0, _GIBBERISH, "درست")

    assert view._segments[0].display_text == "ٹھیک درست۔"


def test_replace_word_updates_row_marker(qapp, sample_params):
    """After fixing the one flagged word, the 📖 marker should disappear -
    the dictionary check recomputes live from the current display text."""
    seg = make_segment(text=f"اور {_GIBBERISH}")
    view = TranscriptView()
    view.set_dictionary_settings(True, frozenset())
    view.show_result(make_result((seg,), sample_params))
    assert "📖" in view._list.item(0).text()

    view._replace_word(0, _GIBBERISH, "اور")

    assert "📖" not in view._list.item(0).text()


def test_flagged_words_for_menu_combines_low_confidence_and_dictionary(qapp, sample_params):
    words = (
        Word(text="ٹھیک", start=0.0, end=0.5, probability=0.95),
        Word(text="گڑبڑ", start=0.5, end=1.0, probability=0.10),
    )
    seg = make_segment(text=f"ٹھیک گڑبڑ {_GIBBERISH}", words=words)
    view = TranscriptView()
    view.set_dictionary_settings(True, frozenset())
    view.show_result(make_result((seg,), sample_params))

    flagged = view._flagged_words_for_menu(view._segments[0])

    assert "گڑبڑ" in flagged
    assert _GIBBERISH in flagged


def test_context_menu_offers_collapse_action_for_hallucination(qapp, sample_params):
    seg = make_segment(text="صبر صبر صبر بہت ضروری ہے", hallucination_pattern="صبر")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    menu = view._build_context_menu(view._list.item(0))

    action_texts = [a.text() for a in menu.actions()]
    assert "Remove repeated words (keep one)" in action_texts
    assert "Edit full line…" in action_texts


def test_context_menu_offers_replace_submenu_for_flagged_word(qapp, sample_params):
    seg = make_segment(text=f"ٹھیک {_GIBBERISH}")
    view = TranscriptView()
    view.set_dictionary_settings(True, frozenset())
    view.show_result(make_result((seg,), sample_params))

    menu = view._build_context_menu(view._list.item(0))

    action_texts = [a.text() for a in menu.actions()]
    assert any(t == f'Replace "{_GIBBERISH}"' for t in action_texts)


def test_context_menu_has_no_collapse_or_replace_for_clean_segment(qapp, sample_params):
    seg = make_segment(text="بالکل ٹھیک ہے")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    menu = view._build_context_menu(view._list.item(0))

    action_texts = [a.text() for a in menu.actions()]
    assert action_texts == ["Edit full line…"]


# --- Ask AI (opt-in, cloud-based) ---


class _FakeAIWorker(QObject):
    """Stands in for AICorrectionWorker without spinning a real QThread or
    touching the network - .start() synchronously emits whatever result
    the test configured via the class-level _next_result."""

    succeeded = Signal(str)
    failed = Signal(str)
    finished = Signal()

    _next_result: tuple[str, str] = ("succeeded", "")

    def __init__(self, api_key, original_text, instruction, parent=None):
        super().__init__(parent)
        self.api_key = api_key
        self.original_text = original_text
        self.instruction = instruction

    def isRunning(self) -> bool:
        return False

    def start(self) -> None:
        kind, payload = type(self)._next_result
        if kind == "succeeded":
            self.succeeded.emit(payload)
        else:
            self.failed.emit(payload)
        self.finished.emit()


def _fake_ai_worker_class(monkeypatch, kind: str, payload: str):
    cls = type("_FakeAIWorker", (_FakeAIWorker,), {"_next_result": (kind, payload)})
    monkeypatch.setattr("app.gui.widgets.transcript_view.AICorrectionWorker", cls)
    return cls


def test_set_ai_settings_stores_api_key(qapp):
    view = TranscriptView()
    view.set_ai_settings("sk-ant-fake")
    assert view._ai_api_key == "sk-ant-fake"


def test_ask_ai_without_selection_shows_status_and_does_not_call_worker(qapp, sample_params, monkeypatch):
    called = []
    monkeypatch.setattr(
        "app.gui.widgets.transcript_view.AICorrectionWorker",
        lambda *a, **k: called.append(1),
    )
    view = TranscriptView()
    view.show_result(make_result((make_segment(),), sample_params))
    view._list.setCurrentRow(-1)

    view._on_ask_ai_clicked()

    assert "Select a line" in view._ai_status_label.text()
    assert called == []


def test_ask_ai_without_instruction_shows_status_and_does_not_call_worker(qapp, sample_params, monkeypatch):
    called = []
    monkeypatch.setattr(
        "app.gui.widgets.transcript_view.AICorrectionWorker",
        lambda *a, **k: called.append(1),
    )
    view = TranscriptView()
    view.show_result(make_result((make_segment(),), sample_params))
    view._list.setCurrentRow(0)
    view._ai_instruction_edit.setText("   ")

    view._on_ask_ai_clicked()

    assert "Type an instruction" in view._ai_status_label.text()
    assert called == []


def test_ask_ai_success_shows_suggestion_and_accept_applies_it(qapp, sample_params, monkeypatch):
    _fake_ai_worker_class(monkeypatch, "succeeded", "درست لفظ")
    seg = make_segment(text="غلط لفظ")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))
    view.set_ai_settings("sk-ant-fake")
    view._list.setCurrentRow(0)
    view._ai_instruction_edit.setText("fix the spelling")

    view._on_ask_ai_clicked()

    assert view._ai_suggestion == "درست لفظ"
    assert view._ai_accept_btn.isEnabled()
    assert view._ai_reject_btn.isEnabled()

    view._on_ai_accept()

    assert view._segments[0].display_text == "درست لفظ"
    assert not view._ai_accept_btn.isEnabled()
    assert view._ai_suggestion is None


def test_ask_ai_failure_shows_message_and_no_suggestion(qapp, sample_params, monkeypatch):
    _fake_ai_worker_class(monkeypatch, "failed", "No Anthropic API key set - add one in Settings first.")
    seg = make_segment(text="غلط لفظ")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))
    view._list.setCurrentRow(0)
    view._ai_instruction_edit.setText("fix the spelling")

    view._on_ask_ai_clicked()

    assert "No Anthropic API key" in view._ai_status_label.text()
    assert not view._ai_accept_btn.isEnabled()
    assert view._ai_suggestion is None


# --- drag & drop: reopening a finished job's output ---


class _FakeUrl:
    def __init__(self, path: str) -> None:
        self._path = path

    def isLocalFile(self) -> bool:
        return True

    def toLocalFile(self) -> str:
        return self._path


class _FakeMimeData:
    def __init__(self, paths: list[str]) -> None:
        self._urls = [_FakeUrl(p) for p in paths]

    def hasUrls(self) -> bool:
        return bool(self._urls)

    def urls(self):
        return self._urls


class _FakeDropEvent:
    def __init__(self, paths: list[str]) -> None:
        self._mime = _FakeMimeData(paths)
        self.accepted = False

    def mimeData(self):
        return self._mime

    def acceptProposedAction(self) -> None:
        self.accepted = True


def test_drop_event_emits_open_transcript_requested(qapp):
    view = TranscriptView()
    received = []
    view.open_transcript_requested.connect(received.append)

    event = _FakeDropEvent([r"F:\out\21st Shab - Bayan\Bayan.txt"])
    view.dropEvent(event)

    assert received == [Path(r"F:\out\21st Shab - Bayan\Bayan.txt")]
    assert event.accepted


def test_drop_event_with_no_urls_does_not_emit(qapp):
    view = TranscriptView()
    received = []
    view.open_transcript_requested.connect(received.append)

    event = _FakeDropEvent([])
    view.dropEvent(event)

    assert received == []


def test_ask_ai_reject_discards_suggestion_without_changing_segment(qapp, sample_params, monkeypatch):
    _fake_ai_worker_class(monkeypatch, "succeeded", "درست لفظ")
    seg = make_segment(text="غلط لفظ")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))
    view.set_ai_settings("sk-ant-fake")
    view._list.setCurrentRow(0)
    view._ai_instruction_edit.setText("fix the spelling")
    view._on_ask_ai_clicked()

    view._on_ai_reject()

    assert view._segments[0].display_text == "غلط لفظ"
    assert view._ai_suggestion is None
    assert not view._ai_accept_btn.isEnabled()

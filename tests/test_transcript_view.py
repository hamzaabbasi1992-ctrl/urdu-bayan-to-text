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
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

from app.core.models import Word
from app.core.quran_reference import find_quran_match, load_verses, normalize_arabic
from app.gui.widgets import transcript_view as transcript_view_module
from app.gui.widgets.transcript_view import TranscriptView
from tests.conftest import make_result, make_segment


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture(autouse=True)
def _no_correction_memory(monkeypatch):
    """record_correction()/known_correction() read and write
    app.core.correction_memory, which touches real %APPDATA% - never
    acceptable from the test suite (see feedback_root_cause_investigation).
    Every _apply_text_correction call in this file (double-click edits,
    quick fixes, Ask AI/AI Review/Re-check accepts) goes through these, so
    this is stubbed for every test by default; the few tests specifically
    covering correction-memory behavior override it locally."""
    monkeypatch.setattr(transcript_view_module, "record_correction", lambda wrong, right: None)
    monkeypatch.setattr(transcript_view_module, "known_correction", lambda word: None)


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


# --- Quran-quotation check (off by default, opt-in - see Settings.enable_quran_check) ---


def _corrupted_ayat_al_kursi_text() -> str:
    """A real bundled verse (2:255) with one word swapped out - built from
    the actual loaded data rather than hand-typed, same reasoning as
    test_quran_reference.py's own tests (retyping RTL Arabic by hand is
    unreliable - verified the hard way while building this feature)."""
    verse = next(v for v in load_verses() if v.surah == 2 and v.ayah == 255)
    words = normalize_arabic(verse.text).split()
    words[5] = "غلط"
    return " ".join(words)


def test_quran_marker_absent_when_check_disabled(qapp, sample_params):
    seg = make_segment(text=_corrupted_ayat_al_kursi_text())
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    item = view._list.item(0)
    assert "📗" not in item.text()


def test_quran_marker_present_for_misquoted_verse_when_enabled(qapp, sample_params):
    seg = make_segment(text=_corrupted_ayat_al_kursi_text())
    view = TranscriptView()
    view.set_quran_settings(True)
    view.show_result(make_result((seg,), sample_params))

    item = view._list.item(0)
    assert "📗" in item.text()
    assert "2:255" in item.toolTip()


def test_quran_marker_absent_for_exact_correct_quote_when_enabled(qapp, sample_params):
    verse = next(v for v in load_verses() if v.surah == 2 and v.ayah == 255)
    seg = make_segment(text=normalize_arabic(verse.text))
    view = TranscriptView()
    view.set_quran_settings(True)
    view.show_result(make_result((seg,), sample_params))

    item = view._list.item(0)
    assert "📗" not in item.text()  # already correct - nothing to flag


def test_quran_marker_absent_for_ordinary_urdu_segment(qapp, sample_params):
    seg = make_segment(text="آج موسم بہت اچھا ہے اور ہم سب خوش ہیں")
    view = TranscriptView()
    view.set_quran_settings(True)
    view.show_result(make_result((seg,), sample_params))

    item = view._list.item(0)
    assert "📗" not in item.text()


def test_context_menu_offers_quran_fix_when_enabled_and_flagged(qapp, sample_params):
    seg = make_segment(text=_corrupted_ayat_al_kursi_text())
    view = TranscriptView()
    view.set_quran_settings(True)
    view.show_result(make_result((seg,), sample_params))

    menu = view._build_context_menu(view._list.item(0))

    action_texts = [a.text() for a in menu.actions()]
    assert any("Use Quran text" in t and "2:255" in t for t in action_texts)


def test_context_menu_has_no_quran_fix_when_disabled(qapp, sample_params):
    seg = make_segment(text=_corrupted_ayat_al_kursi_text())
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    menu = view._build_context_menu(view._list.item(0))

    action_texts = [a.text() for a in menu.actions()]
    assert not any("Use Quran text" in t for t in action_texts)


def test_apply_quran_correction_replaces_only_the_matched_span_and_clears_marker(qapp, sample_params):
    verse = next(v for v in load_verses() if v.surah == 2 and v.ayah == 255)
    seg = make_segment(text=_corrupted_ayat_al_kursi_text())
    view = TranscriptView()
    view.set_quran_settings(True)
    view.show_result(make_result((seg,), sample_params))
    match = find_quran_match(seg.display_text)

    view._apply_quran_correction(0, match)

    assert view._segments[0].display_text == verse.text  # replaced with the real, fully-diacritized verse
    assert view._segments[0].is_corrected is True
    assert "📗" not in view._list.item(0).text()


def test_apply_quran_correction_preserves_surrounding_urdu_commentary(qapp, sample_params):
    verse = next(v for v in load_verses() if v.surah == 2 and v.ayah == 255)
    words = normalize_arabic(verse.text).split()
    words[5] = "غلط"
    text_with_commentary = "اردو تبصرہ " + " ".join(words)
    seg = make_segment(text=text_with_commentary)
    view = TranscriptView()
    view.set_quran_settings(True)
    view.show_result(make_result((seg,), sample_params))

    match = find_quran_match(seg.display_text)
    view._apply_quran_correction(0, match)

    assert view._segments[0].display_text.startswith("اردو تبصرہ ")
    assert verse.text in view._segments[0].display_text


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


def test_context_menu_offers_play_action_for_low_confidence_word(qapp, sample_params):
    words = (
        Word(text="ٹھیک", start=0.0, end=0.5, probability=0.95),
        Word(text="گڑبڑ", start=2.0, end=2.6, probability=0.10),
    )
    seg = make_segment(text="ٹھیک گڑبڑ", words=words)
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    menu = view._build_context_menu(view._list.item(0))

    action_texts = [a.text() for a in menu.actions()]
    assert any(t.startswith('▶ Play "گڑبڑ"') for t in action_texts)
    assert not any("ٹھیک" in t and "▶" in t for t in action_texts)  # the confident word isn't offered


def test_play_word_emits_padded_range(qapp, sample_params):
    view = TranscriptView()
    view.show_result(make_result((make_segment(),), sample_params))
    received = []
    view.word_play_requested.connect(lambda start, end: received.append((start, end)))

    view._play_word(Word(text="گڑبڑ", start=2.0, end=2.6, probability=0.10))

    assert received == [(2.0 - 0.4, 2.6 + 0.4)]


def test_play_word_clamps_padding_at_zero(qapp, sample_params):
    view = TranscriptView()
    view.show_result(make_result((make_segment(),), sample_params))
    received = []
    view.word_play_requested.connect(lambda start, end: received.append((start, end)))

    view._play_word(Word(text="گڑبڑ", start=0.1, end=0.6, probability=0.10))

    assert received[0][0] == 0.0  # never goes negative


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

    def __init__(self, provider, api_key, original_text, instruction, parent=None):
        super().__init__(parent)
        self.provider = provider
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


def test_set_ai_settings_stores_provider_and_api_key(qapp):
    view = TranscriptView()
    view.set_ai_settings("google", "fake-google-key")
    assert view._ai_provider == "google"
    assert view._ai_api_key == "fake-google-key"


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
    view.set_ai_settings("anthropic", "sk-ant-fake")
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
    view.set_ai_settings("anthropic", "sk-ant-fake")
    view._list.setCurrentRow(0)
    view._ai_instruction_edit.setText("fix the spelling")
    view._on_ask_ai_clicked()

    view._on_ai_reject()

    assert view._segments[0].display_text == "غلط لفظ"
    assert view._ai_suggestion is None
    assert not view._ai_accept_btn.isEnabled()


# --- AI Review Transcript (opt-in, cloud-based, batch pass over every line) ---


class _FakeAIReviewWorker(QObject):
    """Stands in for AIReviewWorker without spinning a real QThread or
    touching the network - .start() synchronously replays whatever batch/
    failure/finished sequence the test configured via class-level fields,
    same technique as _FakeAIWorker above."""

    batch_done = Signal(object, int, int)
    failed = Signal(str)
    finished_review = Signal(int)
    finished = Signal()

    _next_batches: tuple = ()
    _next_failure: str | None = None
    _next_total: int = 0

    def __init__(self, provider, api_key, segments, parent=None):
        super().__init__(parent)
        self.provider = provider
        self.api_key = api_key
        self.segments = segments

    def isRunning(self) -> bool:
        return False

    def start(self) -> None:
        for corrections, num, total in type(self)._next_batches:
            self.batch_done.emit(corrections, num, total)
        if type(self)._next_failure is not None:
            self.failed.emit(type(self)._next_failure)
        else:
            self.finished_review.emit(type(self)._next_total)
        self.finished.emit()


def _fake_ai_review_worker_class(monkeypatch, batches=(), failure=None, total=0):
    cls = type(
        "_FakeAIReviewWorker",
        (_FakeAIReviewWorker,),
        {"_next_batches": tuple(batches), "_next_failure": failure, "_next_total": total},
    )
    monkeypatch.setattr("app.gui.widgets.transcript_view.AIReviewWorker", cls)
    return cls


def _accept_confirmation(monkeypatch):
    monkeypatch.setattr(
        "app.gui.widgets.transcript_view.QMessageBox.question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )


def _decline_confirmation(monkeypatch):
    monkeypatch.setattr(
        "app.gui.widgets.transcript_view.QMessageBox.question",
        lambda *a, **k: QMessageBox.StandardButton.No,
    )


def test_ai_review_declining_confirmation_does_not_start_worker(qapp, sample_params, monkeypatch):
    _decline_confirmation(monkeypatch)
    called = []
    monkeypatch.setattr("app.gui.widgets.transcript_view.AIReviewWorker", lambda *a, **k: called.append(1))
    view = TranscriptView()
    view.show_result(make_result((make_segment(),), sample_params))

    view._on_ai_review_clicked()

    assert called == []


def test_ai_review_skips_empty_segments_when_building_the_batch(qapp, sample_params, monkeypatch):
    _accept_confirmation(monkeypatch)
    cls = _fake_ai_review_worker_class(monkeypatch, total=0)
    seg_with_text = make_segment(text="ٹھیک ہے")
    seg_empty = make_segment(text="")
    view = TranscriptView()
    view.show_result(make_result((seg_with_text, seg_empty), sample_params))

    view._on_ai_review_clicked()

    # Only the non-empty segment is sent - matches _render's own
    # "not segment.display_text" skip so review scope matches what's shown.
    assert [index for index, _ in view._ai_review_worker.segments] == [0]


def test_ai_review_batch_done_adds_marker_and_enables_next_button(qapp, sample_params, monkeypatch):
    _accept_confirmation(monkeypatch)
    _fake_ai_review_worker_class(monkeypatch, batches=[({0: "درست لفظ"}, 1, 1)], total=1)
    seg = make_segment(text="غلط لفظ")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    view._on_ai_review_clicked()

    assert "🤖" in view._list.item(0).text()
    assert "درست لفظ" in view._list.item(0).toolTip()
    assert view._ai_next_suggestion_btn.isEnabled()
    assert view._ai_review_btn.isEnabled()  # re-enabled once the run finishes


def test_ai_review_no_flags_found_leaves_transcript_untouched(qapp, sample_params, monkeypatch):
    _accept_confirmation(monkeypatch)
    _fake_ai_review_worker_class(monkeypatch, batches=[({}, 1, 1)], total=0)
    seg = make_segment(text="ٹھیک ہے")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    view._on_ai_review_clicked()

    assert "🤖" not in view._list.item(0).text()
    assert not view._ai_next_suggestion_btn.isEnabled()
    assert "no likely errors" in view._ai_status_label.text()


def test_ai_review_failure_keeps_earlier_batches_flagged(qapp, sample_params, monkeypatch):
    _accept_confirmation(monkeypatch)
    _fake_ai_review_worker_class(
        monkeypatch, batches=[({0: "درست لفظ"}, 1, 2)], failure="Rate limited by Anthropic"
    )
    seg1 = make_segment(text="غلط لفظ")
    seg2 = make_segment(text="دوسری سطر")
    view = TranscriptView()
    view.show_result(make_result((seg1, seg2), sample_params))

    view._on_ai_review_clicked()

    assert "🤖" in view._list.item(0).text()  # first batch's flag survives the later failure
    assert "Rate limited" in view._ai_status_label.text()
    assert view._ai_review_btn.isEnabled()


def test_ai_review_next_suggestion_accept_applies_and_advances(qapp, sample_params, monkeypatch):
    _accept_confirmation(monkeypatch)
    _fake_ai_review_worker_class(
        monkeypatch,
        batches=[({0: "درست لفظ اول", 1: "درست لفظ دوم"}, 1, 1)],
        total=2,
    )
    seg1 = make_segment(text="غلط لفظ اول")
    seg2 = make_segment(text="غلط لفظ دوم")
    view = TranscriptView()
    view.show_result(make_result((seg1, seg2), sample_params))
    view._on_ai_review_clicked()

    view._show_next_ai_review_suggestion()
    assert view._ai_pending_seg_index == 0
    assert view._ai_suggestion == "درست لفظ اول"
    assert view._list.currentRow() == 0

    view._on_ai_accept()

    # Applied, marker gone, and it auto-advanced to the next flagged segment.
    assert view._segments[0].display_text == "درست لفظ اول"
    assert "🤖" not in view._list.item(0).text()
    assert view._ai_pending_seg_index == 1
    assert view._ai_suggestion == "درست لفظ دوم"
    assert view._list.currentRow() == 1

    view._on_ai_accept()

    assert view._segments[1].display_text == "درست لفظ دوم"
    assert view._ai_pending_seg_index is None  # nothing left to review
    assert not view._ai_next_suggestion_btn.isEnabled()


def test_ai_review_next_suggestion_reject_leaves_text_and_advances(qapp, sample_params, monkeypatch):
    _accept_confirmation(monkeypatch)
    _fake_ai_review_worker_class(
        monkeypatch,
        batches=[({0: "درست لفظ اول", 1: "درست لفظ دوم"}, 1, 1)],
        total=2,
    )
    seg1 = make_segment(text="غلط لفظ اول")
    seg2 = make_segment(text="غلط لفظ دوم")
    view = TranscriptView()
    view.show_result(make_result((seg1, seg2), sample_params))
    view._on_ai_review_clicked()
    view._show_next_ai_review_suggestion()

    view._on_ai_reject()

    assert view._segments[0].display_text == "غلط لفظ اول"  # untouched
    assert "🤖" not in view._list.item(0).text()  # no longer pending a decision
    assert view._ai_pending_seg_index == 1  # auto-advanced to the second flagged segment


def test_manual_ask_ai_accept_does_not_auto_advance(qapp, sample_params, monkeypatch):
    """The auto-advance-to-next-suggestion behavior is specific to the batch
    AI Review flow - accepting a manually-requested single-line suggestion
    must not try to jump anywhere."""
    _fake_ai_worker_class(monkeypatch, "succeeded", "درست لفظ")
    seg = make_segment(text="غلط لفظ")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))
    view.set_ai_settings("anthropic", "sk-ant-fake")
    view._list.setCurrentRow(0)
    view._ai_instruction_edit.setText("fix the spelling")
    view._on_ask_ai_clicked()

    view._on_ai_accept()

    assert view._ai_pending_seg_index is None
    assert not view._ai_review_active


# --- Re-check Low-Confidence Words (local, free - see app.core.recheck) ---


class _FakeRecheckWorker(QObject):
    """Stands in for RecheckWorker without spinning a real QThread or
    touching ffmpeg/the model - .start() synchronously replays whatever
    word_done/finished sequence the test configured, same technique as
    _FakeAIReviewWorker above."""

    word_done = Signal(object, object, object)
    progress = Signal(int, int)
    finished_recheck = Signal(int)
    finished = Signal()

    _next_word_results: tuple = ()  # [(segment_index, Word, suggestion_or_None), ...]
    _next_total_changed: int = 0

    def __init__(self, model_manager, settings, source_audio, segments, parent=None):
        super().__init__(parent)
        self.model_manager = model_manager
        self.settings = settings
        self.source_audio = source_audio
        self.segments = segments

    def isRunning(self) -> bool:
        return False

    def start(self) -> None:
        results = type(self)._next_word_results
        for i, (seg_index, word, suggestion) in enumerate(results, start=1):
            self.word_done.emit(seg_index, word, suggestion)
            self.progress.emit(i, len(results))
        self.finished_recheck.emit(type(self)._next_total_changed)
        self.finished.emit()


def _fake_recheck_worker_class(monkeypatch, word_results=(), total_changed=0):
    cls = type(
        "_FakeRecheckWorker",
        (_FakeRecheckWorker,),
        {"_next_word_results": tuple(word_results), "_next_total_changed": total_changed},
    )
    monkeypatch.setattr("app.gui.widgets.transcript_view.RecheckWorker", cls)
    return cls


def _set_recheck_context(view, monkeypatch, source_path=Path("bayan.mp3")):
    monkeypatch.setattr("app.gui.widgets.transcript_view.QMessageBox.question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    view.set_recheck_context(source_path, object(), object())


def test_recheck_button_disabled_without_context(qapp, sample_params):
    view = TranscriptView()
    view.show_result(make_result((make_segment(),), sample_params))
    assert not view._recheck_btn.isEnabled()


def test_set_recheck_context_enables_button_when_audio_available(qapp, sample_params):
    view = TranscriptView()
    view.set_recheck_context(Path("bayan.mp3"), object(), object())
    assert view._recheck_btn.isEnabled()


def test_set_recheck_context_disables_button_when_no_audio(qapp, sample_params):
    view = TranscriptView()
    view.set_recheck_context(Path("bayan.mp3"), object(), object())
    view.set_recheck_context(None, object(), object())
    assert not view._recheck_btn.isEnabled()


def test_recheck_clicked_without_context_shows_status_and_does_not_start(qapp, sample_params, monkeypatch):
    called = []
    monkeypatch.setattr("app.gui.widgets.transcript_view.RecheckWorker", lambda *a, **k: called.append(1))
    view = TranscriptView()
    words = (Word(text="گڑبڑ", start=0.0, end=0.5, probability=0.1),)
    view.show_result(make_result((make_segment(text="گڑبڑ", words=words),), sample_params))

    view._on_recheck_clicked()

    assert called == []
    assert "audio" in view._ai_status_label.text().lower()


def test_recheck_clicked_with_no_low_confidence_words_shows_status(qapp, sample_params, monkeypatch):
    called = []
    monkeypatch.setattr("app.gui.widgets.transcript_view.RecheckWorker", lambda *a, **k: called.append(1))
    view = TranscriptView()
    view.show_result(make_result((make_segment(text="بالکل ٹھیک"),), sample_params))
    _set_recheck_context(view, monkeypatch)

    view._on_recheck_clicked()

    assert called == []
    assert "no low-confidence" in view._ai_status_label.text().lower()


def test_recheck_declining_confirmation_does_not_start_worker(qapp, sample_params, monkeypatch):
    called = []
    monkeypatch.setattr("app.gui.widgets.transcript_view.RecheckWorker", lambda *a, **k: called.append(1))
    monkeypatch.setattr("app.gui.widgets.transcript_view.QMessageBox.question", lambda *a, **k: QMessageBox.StandardButton.No)
    view = TranscriptView()
    words = (Word(text="گڑبڑ", start=0.0, end=0.5, probability=0.1),)
    view.show_result(make_result((make_segment(text="گڑبڑ", words=words),), sample_params))
    view.set_recheck_context(Path("bayan.mp3"), object(), object())

    view._on_recheck_clicked()

    assert called == []


def test_recheck_suggestion_adds_marker_and_enables_next_button(qapp, sample_params, monkeypatch):
    word = Word(text="گڑبڑ", start=0.0, end=0.5, probability=0.1)
    view = TranscriptView()
    view.show_result(make_result((make_segment(text="ٹھیک گڑبڑ", words=(word,)),), sample_params))
    _set_recheck_context(view, monkeypatch)
    _fake_recheck_worker_class(monkeypatch, word_results=[(0, word, "درست")], total_changed=1)

    view._on_recheck_clicked()

    assert "🤖" in view._list.item(0).text()
    assert view._ai_review_pending[0] == "ٹھیک درست"
    assert view._ai_next_suggestion_btn.isEnabled()
    assert view._recheck_btn.isEnabled()  # re-enabled once the run finishes


def test_recheck_no_suggestions_leaves_transcript_untouched(qapp, sample_params, monkeypatch):
    word = Word(text="گڑبڑ", start=0.0, end=0.5, probability=0.1)
    view = TranscriptView()
    view.show_result(make_result((make_segment(text="ٹھیک گڑبڑ", words=(word,)),), sample_params))
    _set_recheck_context(view, monkeypatch)
    _fake_recheck_worker_class(monkeypatch, word_results=[(0, word, None)], total_changed=0)

    view._on_recheck_clicked()

    assert 0 not in view._ai_review_pending
    assert "🤖" not in view._list.item(0).text()
    assert not view._ai_next_suggestion_btn.isEnabled()


def test_recheck_merges_two_suggestions_in_the_same_segment(qapp, sample_params, monkeypatch):
    """A segment can have more than one low-confidence word - a second
    word's suggestion must be spliced into the first's already-pending
    suggested line, not overwrite it."""
    word_a = Word(text="پہلا", start=0.0, end=0.5, probability=0.1)
    word_b = Word(text="دوسرا", start=1.0, end=1.5, probability=0.1)
    view = TranscriptView()
    view.show_result(make_result((make_segment(text="پہلا لفظ دوسرا", words=(word_a, word_b)),), sample_params))
    _set_recheck_context(view, monkeypatch)
    _fake_recheck_worker_class(
        monkeypatch, word_results=[(0, word_a, "اول"), (0, word_b, "آخر")], total_changed=2
    )

    view._on_recheck_clicked()

    assert view._ai_review_pending[0] == "اول لفظ آخر"


def test_recheck_ignores_stale_word_no_longer_in_pending_text(qapp, sample_params, monkeypatch):
    word = Word(text="غائب", start=0.0, end=0.5, probability=0.1)
    view = TranscriptView()
    view.show_result(make_result((make_segment(text="کوئی اور بات", words=(word,)),), sample_params))
    _set_recheck_context(view, monkeypatch)
    _fake_recheck_worker_class(monkeypatch, word_results=[(0, word, "نیا")], total_changed=1)

    view._on_recheck_clicked()

    assert 0 not in view._ai_review_pending


# --- correction memory (app.core.correction_memory) ---


def test_accepting_a_correction_records_each_changed_word(qapp, sample_params, monkeypatch):
    recorded = []
    monkeypatch.setattr(transcript_view_module, "record_correction", lambda wrong, right: recorded.append((wrong, right)))
    seg = make_segment(text="پہلا غلط تیسرا")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    view._apply_text_correction(0, "پہلا درست تیسرا")

    assert recorded == [("غلط", "درست")]


def test_correction_with_different_word_count_is_not_recorded(qapp, sample_params, monkeypatch):
    """A structural edit (collapsing a repeat, a Quran-text swap) changes
    how many words there are - diffing word-for-word would misattribute
    the wrong pairs, so it's skipped entirely rather than guessed at."""
    recorded = []
    monkeypatch.setattr(transcript_view_module, "record_correction", lambda wrong, right: recorded.append((wrong, right)))
    seg = make_segment(text="صبر صبر صبر بہت ضروری ہے", hallucination_pattern="صبر")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    view._collapse_repeats(0)

    assert recorded == []


def test_reverting_to_the_original_text_does_not_record_anything(qapp, sample_params, monkeypatch):
    recorded = []
    monkeypatch.setattr(transcript_view_module, "record_correction", lambda wrong, right: recorded.append((wrong, right)))
    seg = make_segment(text="کوئی تبدیلی نہیں")
    view = TranscriptView()
    view.show_result(make_result((seg,), sample_params))

    view._apply_text_correction(0, "کوئی تبدیلی نہیں")  # identical to segment.text

    assert recorded == []


def test_context_menu_offers_learned_correction_first(qapp, sample_params, monkeypatch):
    monkeypatch.setattr(transcript_view_module, "known_correction", lambda word: "درست" if word == _GIBBERISH else None)
    seg = make_segment(text=f"ٹھیک {_GIBBERISH}")
    view = TranscriptView()
    view.set_dictionary_settings(True, frozenset())
    view.show_result(make_result((seg,), sample_params))

    menu = view._build_context_menu(view._list.item(0))
    word_menu = next(m for m in menu.findChildren(QMenu) if m.title() == f'Replace "{_GIBBERISH}"')

    action_texts = [a.text() for a in word_menu.actions()]
    assert action_texts[0] == "✓ درست (corrected before)"

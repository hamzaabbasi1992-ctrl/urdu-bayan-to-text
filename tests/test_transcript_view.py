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

import pytest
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

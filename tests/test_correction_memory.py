"""app.core.correction_memory - always monkeypatches correction_memory_file()
to a tmp_path, never the real %APPDATA% (see
feedback_root_cause_investigation: the test suite must never touch real
user config/data), same isolation pattern as test_config.py-style tests
that monkeypatch app.core.config.config_file.
"""

from __future__ import annotations

import pytest

from app.core import correction_memory


@pytest.fixture(autouse=True)
def _isolated_memory_file(tmp_path, monkeypatch):
    monkeypatch.setattr(correction_memory, "correction_memory_file", lambda: tmp_path / "correction_memory.json")


def test_known_correction_is_none_when_nothing_recorded():
    assert correction_memory.known_correction("کوئی") is None


def test_record_then_known_correction_round_trips():
    correction_memory.record_correction("غلط", "درست")

    assert correction_memory.known_correction("غلط") == "درست"


def test_record_correction_strips_punctuation_from_both_sides():
    correction_memory.record_correction("غلط۔", "درست")

    assert correction_memory.known_correction("غلط") == "درست"
    assert correction_memory.known_correction("غلط،") == "درست"  # different trailing punctuation, same core


def test_recording_the_same_word_as_its_own_correction_is_a_noop():
    correction_memory.record_correction("لفظ", "لفظ")

    assert correction_memory.known_correction("لفظ") is None


def test_a_later_correction_overwrites_an_earlier_one_for_the_same_wrong_word():
    correction_memory.record_correction("غلط", "پہلا")
    correction_memory.record_correction("غلط", "دوسرا")

    assert correction_memory.known_correction("غلط") == "دوسرا"


def test_persists_across_a_fresh_load(tmp_path, monkeypatch):
    correction_memory.record_correction("غلط", "درست")

    # A second, independent read from disk (not relying on any in-process
    # cache) - proves this survives an app restart, not just the same call.
    assert correction_memory.known_correction("غلط") == "درست"
    raw = (tmp_path / "correction_memory.json").read_bytes()
    assert b"\xd8\xba\xd9\x84\xd8\xb7" in raw  # utf-8 for the wrong word's core, sanity-checking it's really on disk


def test_recent_examples_orders_most_recently_used_first():
    correction_memory.record_correction("اول", "پہلا")
    correction_memory.record_correction("دوم", "دوسرا")
    correction_memory.record_correction("اول", "پہلا")  # re-corrected again - should now be most recent

    examples = correction_memory.recent_examples()

    assert examples[0] == ("اول", "پہلا")
    assert examples[1] == ("دوم", "دوسرا")


def test_recent_examples_respects_limit():
    for i in range(5):
        correction_memory.record_correction(f"غلط{i}", f"درست{i}")

    assert len(correction_memory.recent_examples(limit=2)) == 2


def test_corrupt_file_is_treated_as_empty_rather_than_crashing(tmp_path):
    (tmp_path / "correction_memory.json").write_bytes(b"not valid json")

    assert correction_memory.known_correction("غلط") is None
    assert correction_memory.recent_examples() == []


def test_entries_are_evicted_once_over_the_cap(monkeypatch):
    monkeypatch.setattr(correction_memory, "_MAX_ENTRIES", 3)
    for i in range(4):
        correction_memory.record_correction(f"غلط{i}", f"درست{i}")

    # The least-recently-used entry ("غلط0", recorded first) was evicted to
    # make room for the newest one, keeping the file from growing forever.
    assert correction_memory.known_correction("غلط0") is None
    assert correction_memory.known_correction("غلط3") == "درست3"
    assert len(correction_memory.recent_examples(limit=100)) == 3

"""app.core.recheck - no real ffmpeg subprocess or Whisper model calls:
subprocess.run and the model's .transcribe() are monkeypatched/faked, same
"fake the transport, not the logic under test" spirit as the AI provider
test files.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.core.config import Settings
from app.core.models import Word
from app.core.recheck import RecheckCandidate, RecheckResult, _decode_clip, _extract_clip, recheck_word

# --- RecheckResult / RecheckCandidate (pure logic, no mocking needed) ---


def test_suggested_replacement_is_none_with_no_candidates():
    result = RecheckResult(segment_index=0, word=Word(text="لفظ", start=0.0, end=0.5, probability=0.1), candidates=())
    assert result.best is None
    assert result.suggested_replacement() is None


def test_suggested_replacement_is_none_when_best_matches_original():
    word = Word(text="لفظ", start=0.0, end=0.5, probability=0.1)
    result = RecheckResult(
        segment_index=0, word=word, candidates=(RecheckCandidate(text="لفظ", avg_logprob=-0.1, pass_name="t=0.0"),)
    )
    assert result.suggested_replacement() is None


def test_suggested_replacement_returns_the_differing_candidate():
    word = Word(text="غلط", start=0.0, end=0.5, probability=0.1)
    result = RecheckResult(
        segment_index=0, word=word, candidates=(RecheckCandidate(text="درست", avg_logprob=-0.2, pass_name="t=0.0"),)
    )
    assert result.suggested_replacement() == "درست"


def test_best_picks_highest_avg_logprob_among_candidates():
    word = Word(text="غلط", start=0.0, end=0.5, probability=0.1)
    worse = RecheckCandidate(text="پہلا", avg_logprob=-0.9, pass_name="t=0.0")
    better = RecheckCandidate(text="دوسرا", avg_logprob=-0.1, pass_name="slowed 0.75x")
    result = RecheckResult(segment_index=0, word=word, candidates=(worse, better))

    assert result.best is better
    assert result.suggested_replacement() == "دوسرا"


# --- _extract_clip ---


def test_extract_clip_returns_true_on_success(monkeypatch, tmp_path):
    dest = tmp_path / "out.wav"

    def fake_run(args, capture_output, timeout):
        dest.write_bytes(b"fake wav")
        return subprocess.CompletedProcess(args, returncode=0)

    monkeypatch.setattr("app.core.recheck.subprocess.run", fake_run)

    assert _extract_clip(Path("source.mp3"), 1.0, 2.0, dest) is True


def test_extract_clip_returns_false_on_nonzero_exit(monkeypatch, tmp_path):
    dest = tmp_path / "out.wav"
    monkeypatch.setattr(
        "app.core.recheck.subprocess.run",
        lambda args, capture_output, timeout: subprocess.CompletedProcess(args, returncode=1),
    )

    assert _extract_clip(Path("source.mp3"), 1.0, 2.0, dest) is False


def test_extract_clip_returns_false_on_timeout(monkeypatch, tmp_path):
    dest = tmp_path / "out.wav"

    def fake_run(args, capture_output, timeout):
        raise subprocess.TimeoutExpired(args, timeout)

    monkeypatch.setattr("app.core.recheck.subprocess.run", fake_run)

    assert _extract_clip(Path("source.mp3"), 1.0, 2.0, dest) is False


def test_extract_clip_includes_tempo_filter_when_given(monkeypatch, tmp_path):
    dest = tmp_path / "out.wav"
    captured = {}

    def fake_run(args, capture_output, timeout):
        captured["args"] = args
        dest.write_bytes(b"fake wav")
        return subprocess.CompletedProcess(args, returncode=0)

    monkeypatch.setattr("app.core.recheck.subprocess.run", fake_run)

    _extract_clip(Path("source.mp3"), 1.0, 2.0, dest, tempo=0.75)

    assert "-af" in captured["args"]
    assert "atempo=0.75" in captured["args"]


# --- _decode_clip ---


class _FakeSegment:
    def __init__(self, text: str, avg_logprob: float) -> None:
        self.text = text
        self.avg_logprob = avg_logprob


def test_decode_clip_returns_none_when_no_segments():
    model = MagicMock()
    model.transcribe.return_value = (iter([]), None)

    assert _decode_clip(model, Path("clip.wav"), "ur", temperature=0.0) is None


def test_decode_clip_joins_multiple_segments_and_averages_logprob():
    model = MagicMock()
    model.transcribe.return_value = (iter([_FakeSegment("ایک", -0.1), _FakeSegment("دو", -0.3)]), None)

    candidate = _decode_clip(model, Path("clip.wav"), "ur", temperature=0.2)

    assert candidate.text == "ایک دو"
    assert candidate.avg_logprob == pytest.approx(-0.2)
    assert candidate.pass_name == "temperature=0.2"


# --- recheck_word (end to end, with extraction/model faked) ---


def test_recheck_word_collects_candidates_from_all_passes(monkeypatch, tmp_path):
    settings = Settings(model_name="fake-model", language="ur")
    model = MagicMock()
    # side_effect, not return_value: each call must get a *fresh* iterator -
    # a shared one would be exhausted after the first of the four passes
    # recheck_word makes, silently starving the later ones.
    model.transcribe.side_effect = lambda *a, **k: (iter([_FakeSegment("درست", -0.2)]), None)
    model_manager = MagicMock()
    model_manager.get_model.return_value = model
    word = Word(text="غلط", start=10.0, end=10.5, probability=0.1)

    monkeypatch.setattr("app.core.recheck._extract_clip", lambda *a, **k: True)

    result = recheck_word(model_manager, settings, tmp_path / "source.mp3", segment_index=3, word=word)

    # 3 temperatures on the plain clip + 1 on the slowed clip = 4 passes
    assert len(result.candidates) == 4
    assert result.segment_index == 3
    assert result.word is word
    assert result.suggested_replacement() == "درست"


def test_recheck_word_skips_passes_whose_clip_extraction_failed(monkeypatch, tmp_path):
    settings = Settings(model_name="fake-model", language="ur")
    model = MagicMock()
    model.transcribe.side_effect = lambda *a, **k: (iter([_FakeSegment("درست", -0.2)]), None)
    model_manager = MagicMock()
    model_manager.get_model.return_value = model
    word = Word(text="غلط", start=10.0, end=10.5, probability=0.1)

    monkeypatch.setattr("app.core.recheck._extract_clip", lambda *a, **k: False)

    result = recheck_word(model_manager, settings, tmp_path / "source.mp3", segment_index=0, word=word)

    assert result.candidates == ()
    assert result.suggested_replacement() is None

"""RecheckWorker's iteration/signal logic - app.core.recheck.recheck_word
itself is monkeypatched, so these tests exercise which words get targeted
and how results/progress are reported, not the real ffmpeg/model calls. Run
synchronously via .run() directly, same reasoning as test_ai_review_worker.py.
"""

from __future__ import annotations

from pathlib import Path

from app.core.models import Segment, Word
from app.workers import recheck_worker
from app.workers.recheck_worker import RecheckWorker


def _segment(index: int, words: tuple[Word, ...]) -> Segment:
    return Segment(index=index, start=0.0, end=1.0, text="x", words=words)


def test_only_low_confidence_words_are_targeted(monkeypatch):
    calls = []

    def fake_recheck_word(model_manager, settings, source_audio, segment_index, word):
        calls.append((segment_index, word.text))

        class _Result:
            def suggested_replacement(self_inner):
                return None

        return _Result()

    monkeypatch.setattr(recheck_worker, "recheck_word", fake_recheck_word)

    confident = Word(text="ٹھیک", start=0.0, end=0.5, probability=0.95)
    unsure = Word(text="گڑبڑ", start=0.5, end=1.0, probability=0.10)
    segments = [(0, _segment(0, (confident, unsure)))]
    worker = RecheckWorker(model_manager=None, settings=None, source_audio=Path("a.mp3"), segments=segments)

    worker.run()

    assert calls == [(0, "گڑبڑ")]


def test_word_done_and_progress_signals_fire_per_word(monkeypatch):
    def fake_recheck_word(model_manager, settings, source_audio, segment_index, word):
        class _Result:
            def suggested_replacement(self_inner):
                return "درست" if word.text.strip() == "غلط" else None

        return _Result()

    monkeypatch.setattr(recheck_worker, "recheck_word", fake_recheck_word)

    word_a = Word(text="غلط", start=0.0, end=0.5, probability=0.10)
    word_b = Word(text="دوسرا", start=0.5, end=1.0, probability=0.10)
    segments = [(0, _segment(0, (word_a, word_b)))]
    worker = RecheckWorker(model_manager=None, settings=None, source_audio=Path("a.mp3"), segments=segments)

    done_calls = []
    progress_calls = []
    finished_calls = []
    worker.word_done.connect(lambda seg_index, word, suggestion: done_calls.append((seg_index, word.text, suggestion)))
    worker.progress.connect(lambda done, total: progress_calls.append((done, total)))
    worker.finished_recheck.connect(finished_calls.append)

    worker.run()

    assert done_calls == [(0, "غلط", "درست"), (0, "دوسرا", None)]
    assert progress_calls == [(1, 2), (2, 2)]
    assert finished_calls == [1]  # only one of the two words got a suggested change


def test_a_single_bad_word_does_not_abort_the_whole_pass(monkeypatch):
    def fake_recheck_word(model_manager, settings, source_audio, segment_index, word):
        if word.text.strip() == "غلط":
            raise RuntimeError("ffmpeg exploded")

        class _Result:
            def suggested_replacement(self_inner):
                return "بہتر"

        return _Result()

    monkeypatch.setattr(recheck_worker, "recheck_word", fake_recheck_word)

    word_a = Word(text="غلط", start=0.0, end=0.5, probability=0.10)
    word_b = Word(text="دوسرا", start=0.5, end=1.0, probability=0.10)
    segments = [(0, _segment(0, (word_a, word_b)))]
    worker = RecheckWorker(model_manager=None, settings=None, source_audio=Path("a.mp3"), segments=segments)

    done_calls = []
    finished_calls = []
    worker.word_done.connect(lambda seg_index, word, suggestion: done_calls.append(suggestion))
    worker.finished_recheck.connect(finished_calls.append)

    worker.run()

    assert done_calls == [None, "بہتر"]  # the failing word reports no suggestion, the next one still runs
    assert finished_calls == [1]


def test_no_low_confidence_words_finishes_with_zero_and_no_word_done(monkeypatch):
    monkeypatch.setattr(
        recheck_worker, "recheck_word", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not be called"))
    )
    confident = Word(text="ٹھیک", start=0.0, end=0.5, probability=0.95)
    segments = [(0, _segment(0, (confident,)))]
    worker = RecheckWorker(model_manager=None, settings=None, source_audio=Path("a.mp3"), segments=segments)

    word_done_calls = []
    finished_calls = []
    worker.word_done.connect(lambda *a: word_done_calls.append(a))
    worker.finished_recheck.connect(finished_calls.append)

    worker.run()

    assert word_done_calls == []
    assert finished_calls == [0]

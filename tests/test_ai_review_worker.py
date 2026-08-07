"""AIReviewWorker's batching/signal logic - app.core.ai_review.request_batch_corrections
itself is monkeypatched, so these tests exercise chunking, index remapping,
and partial-results-on-failure, not the real network call. Run synchronously
via .run() directly rather than QThread.start(), same reasoning as
test_ai_correction_worker.py-style tests avoid spinning a real event loop.
"""

from __future__ import annotations

import pytest

from app.core.ai_review import AIReviewError
from app.workers import ai_review_worker
from app.workers.ai_review_worker import AIReviewWorker


@pytest.fixture(autouse=True)
def _small_batch_size(monkeypatch):
    # 2 lines/batch so a handful of segments already exercises multiple batches.
    monkeypatch.setattr(ai_review_worker, "_BATCH_SIZE", 2)


def test_single_batch_reports_flagged_corrections(monkeypatch):
    monkeypatch.setattr(
        ai_review_worker, "request_batch_corrections", lambda provider, api_key, texts: {1: "درست لفظ"}
    )
    worker = AIReviewWorker("anthropic", "sk-ant-fake", [(10, "ٹھیک"), (11, "غلط لفظ")])
    batches = []
    totals = []
    worker.batch_done.connect(lambda corr, num, total: batches.append((dict(corr), num, total)))
    worker.finished_review.connect(totals.append)

    worker.run()

    # local index 1 ("غلط لفظ") maps back to global segment index 11, not 1.
    assert batches == [({11: "درست لفظ"}, 1, 1)]
    assert totals == [1]


def test_multiple_batches_are_chunked_and_remapped(monkeypatch):
    calls = []

    def fake_request(provider, api_key, texts):
        calls.append(list(texts))
        # Flag the first line of every batch it's given.
        return {0: f"corrected-{texts[0]}"}

    monkeypatch.setattr(ai_review_worker, "request_batch_corrections", fake_request)
    segments = [(0, "a"), (1, "b"), (2, "c"), (3, "d"), (4, "e")]  # batch size 2 -> 3 batches
    worker = AIReviewWorker("anthropic", "sk-ant-fake", segments)
    batches = []
    worker.batch_done.connect(lambda corr, num, total: batches.append((dict(corr), num, total)))

    worker.run()

    assert calls == [["a", "b"], ["c", "d"], ["e"]]
    assert batches == [
        ({0: "corrected-a"}, 1, 3),
        ({2: "corrected-c"}, 2, 3),
        ({4: "corrected-e"}, 3, 3),
    ]


def test_failure_mid_run_stops_and_keeps_earlier_batches(monkeypatch):
    def fake_request(provider, api_key, texts):
        if texts == ["c", "d"]:
            raise AIReviewError("rate limited")
        return {0: f"corrected-{texts[0]}"}

    monkeypatch.setattr(ai_review_worker, "request_batch_corrections", fake_request)
    segments = [(0, "a"), (1, "b"), (2, "c"), (3, "d"), (4, "e")]
    worker = AIReviewWorker("anthropic", "sk-ant-fake", segments)
    batches = []
    failures = []
    finished = []
    worker.batch_done.connect(lambda corr, num, total: batches.append(dict(corr)))
    worker.failed.connect(failures.append)
    worker.finished_review.connect(finished.append)

    worker.run()

    assert batches == [{0: "corrected-a"}]  # first batch succeeded before the second failed
    assert failures == ["rate limited"]
    assert finished == []  # finished_review must not fire after a failure


def test_no_segments_emits_zero_flagged_with_no_batches(monkeypatch):
    monkeypatch.setattr(
        ai_review_worker,
        "request_batch_corrections",
        lambda *a, **k: pytest.fail("should not be called with no segments"),
    )
    worker = AIReviewWorker("anthropic", "sk-ant-fake", [])
    batches = []
    totals = []
    worker.batch_done.connect(lambda *a: batches.append(a))
    worker.finished_review.connect(totals.append)

    worker.run()

    assert batches == []
    assert totals == [0]

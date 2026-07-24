"""Shared fixtures. Everything here uses pytest's tmp_path - no test ever
touches the real %APPDATA%\\UrduBayanTranscriber checkpoint database or
config, so the suite is always safe to run alongside (or instead of) a real
batch.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.checkpoint_store import CheckpointStore
from app.core.models import Segment, TranscriptionParams, TranscriptResult, Word


@pytest.fixture
def sample_params() -> TranscriptionParams:
    return TranscriptionParams(
        model_name="large-v3-urdu",
        task="transcribe",
        language="ur",
        beam_size=5,
        best_of=5,
        patience=1.0,
        length_penalty=1.0,
        temperature=0.0,
        initial_prompt=None,
        vad_filter=True,
        condition_on_previous_text=False,
        word_timestamps=True,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        hallucination_silence_threshold=2.0,
        no_repeat_ngram_size=0,
        repetition_penalty=1.0,
        vad_threshold=0.5,
        vad_min_silence_duration_ms=2000,
        vad_speech_pad_ms=400,
        vad_max_speech_duration_s=0.0,
        compute_type="int8",
        threads=4,
        device="cpu",
        hotwords=None,
    )


def make_segment(
    index: int = 0,
    start: float = 0.0,
    end: float = 5.0,
    text: str = "یہ ٹیسٹ ہے",
    avg_logprob: float = -0.1,
    no_speech_prob: float = 0.01,
    words: tuple[Word, ...] = (),
    corrected_text: str | None = None,
    hallucination_pattern: str | None = None,
) -> Segment:
    return Segment(
        index=index,
        start=start,
        end=end,
        text=text,
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob,
        words=words,
        corrected_text=corrected_text,
        hallucination_pattern=hallucination_pattern,
    )


def make_result(
    segments: tuple[Segment, ...],
    params: TranscriptionParams,
    source_path: str = "fake.mp3",
    duration_seconds: float = 10.0,
) -> TranscriptResult:
    return TranscriptResult(
        source_path=source_path,
        duration_seconds=duration_seconds,
        detected_language="ur",
        language_probability=0.95,
        segments=segments,
        params=params,
    )


@pytest.fixture
def fake_audio_file(tmp_path: Path) -> Path:
    path = tmp_path / "Bayan.mp3"
    path.write_bytes(b"not real audio, just needs to exist for stat()")
    return path


@pytest.fixture
def checkpoint_store(tmp_path: Path) -> CheckpointStore:
    return CheckpointStore(tmp_path / "checkpoints.sqlite")

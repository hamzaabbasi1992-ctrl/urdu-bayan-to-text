"""Runs faster-whisper over a single audio file and returns a literal transcript.

This module never rewrites, translates, or otherwise alters recognized text.
Every value transcribed here is used exactly as the model produced it
(only whitespace around each segment is trimmed for clean joining).
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable
from pathlib import Path

from app.core.audio_preprocess import PreprocessError, preprocess_audio
from app.core.config import Settings
from app.core.control import JobControl
from app.core.hallucination import detect_repetition_loop
from app.core.model_manager import ModelManager
from app.core.models import Segment, TranscriptionParams, TranscriptResult, Word

_LOGGER = logging.getLogger("urdu_bayan_transcriber.engine")

# Called after each recognized segment with (segment, total_audio_duration_seconds).
SegmentCallback = Callable[[Segment, float], None]
# Called on stage changes with (message, indeterminate) - e.g. while a model
# is being downloaded/loaded, before any segment progress exists to show.
StageCallback = Callable[[str, bool], None]


def _build_params(settings: Settings) -> TranscriptionParams:
    return TranscriptionParams(
        model_name=settings.model_name,
        task=settings.task,
        language=settings.language,
        beam_size=settings.beam_size,
        best_of=settings.best_of,
        patience=settings.patience,
        length_penalty=settings.length_penalty,
        temperature=settings.temperature,
        initial_prompt=settings.effective_initial_prompt(),
        vad_filter=settings.vad_filter,
        condition_on_previous_text=settings.condition_on_previous_text,
        word_timestamps=settings.word_timestamps,
        no_speech_threshold=settings.no_speech_threshold,
        compression_ratio_threshold=settings.compression_ratio_threshold,
        log_prob_threshold=settings.log_prob_threshold,
        hallucination_silence_threshold=settings.effective_hallucination_silence_threshold(),
        no_repeat_ngram_size=settings.no_repeat_ngram_size,
        repetition_penalty=settings.repetition_penalty,
        vad_threshold=settings.vad_threshold,
        vad_min_silence_duration_ms=settings.vad_min_silence_duration_ms,
        vad_speech_pad_ms=settings.vad_speech_pad_ms,
        vad_max_speech_duration_s=settings.vad_max_speech_duration_s,
        compute_type=settings.compute_type,
        threads=settings.threads,
        device=settings.effective_device(),
        hotwords=settings.effective_hotwords(),
    )


class TranscriptionEngine:
    """Thin, faithful wrapper around faster_whisper.WhisperModel.transcribe."""

    def __init__(self, model_manager: ModelManager) -> None:
        self._model_manager = model_manager

    def transcribe_file(
        self,
        audio_path: str,
        settings: Settings,
        control: JobControl,
        on_segment: SegmentCallback | None = None,
        on_stage: StageCallback | None = None,
        resume_from_seconds: float = 0.0,
        prior_segments: tuple[Segment, ...] = (),
    ) -> TranscriptResult:
        """Transcribe `audio_path`.

        If `resume_from_seconds` is > 0, only the audio from that point
        onward is decoded (via Whisper's own `clip_timestamps`) and the
        result is `prior_segments` plus whatever gets newly recognized -
        used to pick up after a crash/interruption without redoing already
        -finished work. See app.core.checkpoint_store for where those two
        values come from.
        """
        if on_stage is not None:
            stage_message = (
                f"Resuming from {resume_from_seconds:.0f}s ({len(prior_segments)} segment(s) already saved)…"
                if resume_from_seconds > 0
                else "Loading model (first run downloads it - this can take a while)…"
            )
            on_stage(stage_message, True)

        model = self._model_manager.get_model(
            settings.model_name, settings.compute_type, settings.threads, device=settings.effective_device()
        )
        if on_stage is not None:
            on_stage("Transcribing…", False)

        # clip_timestamps == "0" (the default) means "whole file, from the start".
        # A single value means "from this second to the end" (faster-whisper
        # syntax: an odd-length list implicitly closes with the file's end).
        clip_timestamps = str(resume_from_seconds) if resume_from_seconds > 0 else "0"

        decode_path, cleanup_path = self._resolve_decode_path(audio_path, settings, on_stage)
        try:
            segment_iter, info = model.transcribe(
                decode_path,
                task=settings.task,
                language=settings.language,
                beam_size=settings.beam_size,
                best_of=settings.best_of,
                patience=settings.patience,
                length_penalty=settings.length_penalty,
                # A list enables Whisper's own fallback: if a segment fails the
                # compression_ratio/log_prob checks below, it automatically
                # retries at the next (higher) temperature instead of returning
                # a stuck/degenerate decode - this is the main fix for "stuck
                # repeating the same phrase."
                temperature=settings.effective_temperature(),
                initial_prompt=settings.effective_initial_prompt(),
                # A separate mechanism from initial_prompt above: biases decoding
                # directly toward these exact phrases rather than just providing
                # context - better suited to proper nouns (names, places). Has no
                # effect if `prefix` is set, which this app never does.
                hotwords=settings.effective_hotwords(),
                vad_filter=settings.vad_filter,
                vad_parameters=settings.effective_vad_parameters(),
                condition_on_previous_text=settings.condition_on_previous_text,
                word_timestamps=settings.word_timestamps,
                no_speech_threshold=settings.no_speech_threshold,
                compression_ratio_threshold=settings.compression_ratio_threshold,
                log_prob_threshold=settings.log_prob_threshold,
                hallucination_silence_threshold=settings.effective_hallucination_silence_threshold(),
                no_repeat_ngram_size=settings.no_repeat_ngram_size,
                repetition_penalty=settings.repetition_penalty,
                clip_timestamps=clip_timestamps,
            )

            duration = info.duration
            segments: list[Segment] = list(prior_segments)
            next_index = len(prior_segments)

            for offset, raw_segment in enumerate(segment_iter):
                # Cooperative pause/cancel point: takes effect within one segment.
                control.checkpoint()

                # faster-whisper/ctranslate2 can hand back numpy scalar types
                # (e.g. numpy.float64) for these fields depending on version -
                # cast to plain Python types so JSON export never chokes on them.
                words = tuple(
                    Word(text=w.word, start=float(w.start), end=float(w.end), probability=float(w.probability))
                    for w in (raw_segment.words or [])
                )
                text = raw_segment.text.strip()
                segment = Segment(
                    index=next_index + offset,
                    start=float(raw_segment.start),
                    end=float(raw_segment.end),
                    text=text,
                    avg_logprob=float(raw_segment.avg_logprob),
                    no_speech_prob=float(raw_segment.no_speech_prob),
                    words=words,
                    hallucination_pattern=detect_repetition_loop(text),
                )
                segments.append(segment)
                if segment.hallucination_pattern:
                    _LOGGER.warning(
                        "Segment %d [%.2f-%.2f] looks like a repetition loop (%r): %s",
                        segment.index, segment.start, segment.end, segment.hallucination_pattern, segment.text,
                    )
                else:
                    _LOGGER.debug("Segment %d [%.2f-%.2f]: %s", segment.index, segment.start, segment.end, segment.text)

                if on_segment is not None:
                    on_segment(segment, duration)

            # source_path always stays the *original* file - decode_path (a
            # possibly-preprocessed temp copy) is an internal decoding detail,
            # never something the rest of the app (output naming, checkpoint
            # fingerprinting, the audio player) should see.
            return TranscriptResult(
                source_path=audio_path,
                duration_seconds=float(duration),
                detected_language=info.language,
                language_probability=(
                    float(info.language_probability) if info.language_probability is not None else None
                ),
                segments=tuple(segments),
                params=_build_params(settings),
            )
        finally:
            if cleanup_path is not None:
                cleanup_path.unlink(missing_ok=True)

    @staticmethod
    def _resolve_decode_path(
        audio_path: str, settings: Settings, on_stage: StageCallback | None
    ) -> tuple[str, Path | None]:
        """Return (path to hand to Whisper, temp file to delete afterward or None).

        Preprocessing is opt-in (see app.core.audio_preprocess for why) and
        must never be allowed to block a transcription: if it's enabled but
        fails for any reason (ffmpeg missing, a malformed file, a timeout),
        this falls back to the original audio rather than failing the job.
        """
        if not settings.enable_audio_preprocessing:
            return audio_path, None

        if on_stage is not None:
            on_stage("Preprocessing audio (loudness normalization, high-pass filter)…", True)

        temp_path = Path(tempfile.gettempdir()) / f"ubt_preprocess_{Path(audio_path).stem}_{id(audio_path)}.wav"
        try:
            preprocess_audio(Path(audio_path), temp_path)
        except PreprocessError as exc:
            _LOGGER.warning("Audio preprocessing failed for %s (%s); using original audio", audio_path, exc)
            return audio_path, None
        return str(temp_path), temp_path

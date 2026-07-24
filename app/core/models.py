"""Data structures shared across the transcription pipeline.

These are plain, serializable dataclasses so they can move freely between
the engine, the job queue, the exporters, and the GUI without any layer
depending on another layer's internals.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Word:
    """A single recognized word with its timing, as reported by the model."""

    text: str
    start: float
    end: float
    probability: float


@dataclass(frozen=True, slots=True)
class Segment:
    """A contiguous span of recognized speech.

    `text` is always exactly what Whisper produced and is never modified in
    place - it's the permanent ground truth (what the raw .txt export uses).
    `corrected_text`, if set, is a human correction made in the app's Review
    Mode after listening to the audio - never AI-generated, always a
    deliberate manual edit - and is what the formatted/readable exports
    prefer via `display_text`. Keeping both means the app always shows what
    was actually recognized vs. what a person verified, never silently
    replacing one with the other.

    `avg_logprob` and `no_speech_prob` are copied straight from Whisper's own
    output and drive the confidence display (see app.core.confidence) - nothing
    here is inferred or computed by us. `hallucination_pattern`, if set, is
    the repeated phrase detected by app.core.hallucination - a *separate*
    signal from confidence, since a stuck repetition loop can have a
    deceptively high avg_logprob. `speaker` is reserved for a future
    diarization pass (see model_manager / Future Ready architecture note) and
    is always None today.
    """

    index: int
    start: float
    end: float
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    words: tuple[Word, ...] = field(default_factory=tuple)
    speaker: str | None = None
    corrected_text: str | None = None
    hallucination_pattern: str | None = None

    @property
    def display_text(self) -> str:
        return self.corrected_text if self.corrected_text is not None else self.text

    @property
    def is_corrected(self) -> bool:
        return self.corrected_text is not None


@dataclass(frozen=True, slots=True)
class TranscriptionParams:
    """The engine parameters used to produce a TranscriptResult.

    Stored alongside the transcript (in the JSON export and in logs) so a
    result can always be traced back to exactly how it was produced.
    """

    model_name: str
    task: str
    language: str
    beam_size: int
    best_of: int
    patience: float
    length_penalty: float
    temperature: float
    initial_prompt: str | None
    vad_filter: bool
    condition_on_previous_text: bool
    word_timestamps: bool
    no_speech_threshold: float
    compression_ratio_threshold: float
    log_prob_threshold: float
    hallucination_silence_threshold: float | None
    no_repeat_ngram_size: int
    repetition_penalty: float
    vad_threshold: float
    vad_min_silence_duration_ms: int
    vad_speech_pad_ms: int
    vad_max_speech_duration_s: float
    compute_type: str
    threads: int
    # Defaulted (unlike every other field here) so `load_json`'s _filtered()
    # can still reconstruct this from a transcript exported before this field
    # existed - every such file was genuinely produced on CPU, so "cpu" is
    # not just a safe fallback but the factually correct backfill value.
    device: str = "cpu"
    # Same defaulting reason as `device` above - every transcript exported
    # before this field existed had no hotwords concept at all, so None
    # (meaning "no dictionary was used") is the factually correct backfill.
    hotwords: str | None = None


@dataclass(frozen=True, slots=True)
class TranscriptResult:
    """The complete literal transcript of one audio file."""

    source_path: str
    duration_seconds: float
    detected_language: str | None
    language_probability: float | None
    segments: tuple[Segment, ...]
    params: TranscriptionParams

    @property
    def raw_full_text(self) -> str:
        """Exactly what the model returned, ignoring any manual corrections.

        This is what the raw .txt export uses - it must never reflect
        edits, so it always stays a faithful, unmodified record of the
        original recognition.
        """
        return " ".join(segment.text.strip() for segment in self.segments if segment.text.strip())

    @property
    def full_text(self) -> str:
        """The transcript text (corrected where a segment was manually
        reviewed and fixed, otherwise exactly what the model returned),
        segments joined with a space. Never auto-rewritten or paraphrased -
        see Segment.display_text.
        """
        return " ".join(segment.display_text.strip() for segment in self.segments if segment.display_text.strip())

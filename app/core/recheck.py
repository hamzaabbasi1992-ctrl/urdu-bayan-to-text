"""Post-processing re-decode pass for individual words Whisper itself
flagged as low-confidence in the original decode.

Run only after a file's transcription is completely finished - never
interleaved with a batch, so it never competes with it for GPU/CPU - at the
user's explicit request via "Re-check Low-Confidence Words…" in the
transcript view. Re-decodes just the flagged word's own short audio span
(not the whole file) several times - a temperature sweep, plus once with
the audio slowed down - and keeps whichever pass came back with the highest
avg_logprob, the same confidence signal used everywhere else in this app.
Fully local: no cloud AI provider involved, just re-running the same
Whisper model that was already used for the file, the way a human reviewer
might replay a flagged word a few times at different speeds before deciding
what was actually said.

Like every other suggestion mechanism in this app, this only ever
*suggests* - see RecheckResult.suggested_replacement() and
app.workers.recheck_worker, which feeds results into the exact same
Accept/Reject review flow as "AI Review Transcript." Nothing is ever
applied on its own.
"""

from __future__ import annotations

import dataclasses
import subprocess
import tempfile
from pathlib import Path

from app.core.config import Settings
from app.core.model_manager import ModelManager
from app.core.models import Word

# How much audio to include on each side of the flagged word's own
# [start, end) - a bare word with zero surrounding context is often harder
# for the model (and a human) to judge correctly than one with a touch of
# the neighbouring sounds still attached.
_PADDING_SECONDS = 0.4
# A small temperature sweep - mirrors faster-whisper's own automatic
# fallback-on-failure behavior (see TranscriptionEngine.build_params /
# effective_temperature), but applied here on purpose to every flagged word
# rather than only when a whole segment fails its quality checks.
_TEMPERATURES = (0.0, 0.2, 0.4)
# Slowed audio, not sped up: speech that was mumbled or ran together at
# natural speed can sometimes be resolved more clearly once stretched out -
# the same reason a human reviewer replays a flagged word at reduced speed.
# ffmpeg's atempo filter accepts [0.5, 2.0]; 0.75 is a mild, safe slowdown.
_SLOW_TEMPO = 0.75
_CLIP_EXTRACT_TIMEOUT_SECONDS = 30


@dataclasses.dataclass(frozen=True, slots=True)
class RecheckCandidate:
    text: str
    avg_logprob: float
    pass_name: str  # e.g. "temperature=0.0", "slowed 0.75x" - diagnostic only


@dataclasses.dataclass(frozen=True, slots=True)
class RecheckResult:
    segment_index: int
    word: Word
    candidates: tuple[RecheckCandidate, ...]

    @property
    def best(self) -> RecheckCandidate | None:
        return max(self.candidates, key=lambda c: c.avg_logprob, default=None)

    def suggested_replacement(self) -> str | None:
        """The best candidate's text, if any candidate was produced and it
        actually differs from the original word - None otherwise (nothing
        worth suggesting). Deliberately does NOT require the new candidate's
        avg_logprob to beat the original word's: the original word-level
        probability and a re-decoded segment's avg_logprob aren't the same
        scale, and a flagged word was already known to be uncertain - any
        different, non-empty re-decode is worth a human's Accept/Reject
        look, not a second automatic filter on top."""
        best = self.best
        if best is None or not best.text:
            return None
        candidate_text = best.text.strip()
        if candidate_text == self.word.text.strip():
            return None
        return candidate_text


def _extract_clip(source_audio: Path, start: float, end: float, dest: Path, tempo: float | None = None) -> bool:
    """Write a 16kHz mono wav of [start, end) from `source_audio` to `dest`,
    optionally time-stretched by `tempo` (ffmpeg's atempo, e.g. 0.75 = 25%
    slower without changing pitch). Returns False (dest not written) rather
    than raising on any ffmpeg failure - a single bad clip should skip that
    one candidate pass, not abort the whole re-check."""
    duration = max(end - start, 0.05)
    args = ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(source_audio)]
    if tempo is not None:
        args += ["-af", f"atempo={tempo}"]
    args += ["-ar", "16000", "-ac", "1", str(dest)]
    try:
        result = subprocess.run(args, capture_output=True, timeout=_CLIP_EXTRACT_TIMEOUT_SECONDS)
    except (subprocess.TimeoutExpired, OSError):
        return False
    return result.returncode == 0 and dest.exists()


def _decode_clip(model, clip_path: Path, language: str, temperature: float) -> RecheckCandidate | None:
    """A short, minimal decode of one small clip - no VAD (the clip is
    already a tight, hand-picked span; VAD could decide a short/quiet clip
    has no speech at all and drop it entirely), no word timestamps (not
    needed for a single-candidate text), no history (each clip is decoded
    in total isolation from its neighbours on purpose)."""
    segments, _ = model.transcribe(
        str(clip_path),
        task="transcribe",
        language=language,
        temperature=temperature,
        beam_size=1,
        vad_filter=False,
        word_timestamps=False,
        condition_on_previous_text=False,
    )
    texts = []
    logprobs = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            texts.append(text)
            logprobs.append(seg.avg_logprob)
    if not texts:
        return None
    return RecheckCandidate(
        text=" ".join(texts),
        avg_logprob=sum(logprobs) / len(logprobs),
        pass_name=f"temperature={temperature}",
    )


def recheck_word(
    model_manager: ModelManager, settings: Settings, source_audio: Path, segment_index: int, word: Word
) -> RecheckResult:
    """Re-decode just `word`'s own audio span several times and return every
    candidate produced - see RecheckResult.suggested_replacement() for the
    single best one, if any. Reuses ModelManager's cache, so this doesn't
    reload the model if it's already loaded from the original transcription
    (the common case, re-checking right after a file finishes)."""
    model = model_manager.get_model(
        settings.model_name, settings.compute_type, settings.threads, device=settings.effective_device()
    )
    start = max(0.0, word.start - _PADDING_SECONDS)
    end = word.end + _PADDING_SECONDS

    candidates: list[RecheckCandidate] = []
    with tempfile.TemporaryDirectory(prefix="ubt_recheck_") as tmp_dir:
        tmp_path = Path(tmp_dir)

        plain_clip = tmp_path / "plain.wav"
        if _extract_clip(source_audio, start, end, plain_clip):
            for temperature in _TEMPERATURES:
                candidate = _decode_clip(model, plain_clip, settings.language, temperature)
                if candidate is not None:
                    candidates.append(candidate)

        slow_clip = tmp_path / "slow.wav"
        if _extract_clip(source_audio, start, end, slow_clip, tempo=_SLOW_TEMPO):
            candidate = _decode_clip(model, slow_clip, settings.language, temperature=0.0)
            if candidate is not None:
                candidates.append(dataclasses.replace(candidate, pass_name=f"slowed {_SLOW_TEMPO}x"))

    return RecheckResult(segment_index=segment_index, word=word, candidates=tuple(candidates))

"""Optional audio preprocessing via ffmpeg: a gentle high-pass filter plus
loudness normalization, applied before the audio reaches Whisper.

Off by default. General ASR best-practice guidance is that these two
specific filters are usually safe: consistent loudness levels help a model
that expects roughly-normalized input, and removing sub-80Hz rumble/hum
(mic stands, AC, electrical noise) removes energy that carries no speech
information anyway. Deliberately excludes more aggressive processing
(noise reduction, EQ shaping) - those can introduce artifacts that hurt
recognition more than the noise they remove, and that risk is highly
dependent on the specific recording, not something safe to force on by
default.

This has not been empirically validated against a labeled reference
transcript for this app's specific audio - there's no ground truth to
measure WER against. It's offered as something to try and compare, not
asserted as a proven fix. See tools/benchmark.py for a way to compare
settings on the same file.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from app.core.audio_probe import ffmpeg_available

_LOGGER = logging.getLogger("urdu_bayan_transcriber.audio_preprocess")

# EBU R128-ish loudness normalization target (a common, conservative default)
# plus a high-pass filter below typical speech fundamental frequency.
_FFMPEG_FILTER = "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11"


class PreprocessError(RuntimeError):
    """Raised when preprocessing can't run - callers should treat this as
    non-fatal and fall back to transcribing the original file."""


def preprocess_audio(source: Path, destination: Path, timeout_seconds: int = 1800) -> None:
    """Write a filtered, 16kHz mono copy of `source` to `destination`."""
    if not ffmpeg_available():
        raise PreprocessError("ffmpeg is not available for preprocessing")

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(source),
                "-af", _FFMPEG_FILTER,
                "-ar", "16000", "-ac", "1",
                str(destination),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise PreprocessError(f"ffmpeg preprocessing timed out after {timeout_seconds}s") from exc

    if result.returncode != 0 or not destination.exists():
        raise PreprocessError(f"ffmpeg preprocessing failed: {result.stderr[-800:]}")

    _LOGGER.info("Preprocessed %s -> %s", source, destination)

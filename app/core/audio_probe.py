"""Pre-flight validation of audio files before they're queued for transcription.

Uses pydub's `mediainfo` helper (itself a thin wrapper around `ffprobe`) so a
corrupt file, or one with no audio stream, is caught and reported before the
batch starts rather than surfacing as an opaque decoder crash mid-run.

ffmpeg/ffprobe are optional: faster-whisper decodes audio itself (via the
bundled `av`/PyAV library) regardless of whether system ffmpeg is present,
so a missing ffmpeg install only disables this extra pre-check - it never
blocks transcription itself.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from pydub.utils import mediainfo

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".mp4"}


class AudioValidationError(RuntimeError):
    """Raised when a file cannot be validated as usable audio."""


@dataclass(frozen=True, slots=True)
class AudioInfo:
    path: Path
    duration_seconds: float
    sample_rate: int | None


def is_supported_extension(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def probe_audio(path: Path) -> AudioInfo | None:
    """Validate `path` and return its duration/sample rate.

    Always raises AudioValidationError for a missing file or an unsupported
    extension. If ffmpeg/ffprobe are not on PATH, the deeper corruption
    check is skipped and this returns None (non-fatal). If ffmpeg IS
    available but cannot read the file, that is treated as a genuine
    corrupt-file error.
    """
    if not path.exists():
        raise AudioValidationError(f"File not found: {path}")
    if not is_supported_extension(path):
        raise AudioValidationError(f"Unsupported audio format: {path.suffix}")
    if not ffmpeg_available():
        return None

    info = mediainfo(str(path))
    duration_raw = info.get("duration") if info else None
    if not duration_raw:
        raise AudioValidationError(f"Could not read '{path.name}' - file may be corrupt or empty.")

    try:
        duration = float(duration_raw)
    except ValueError as exc:
        raise AudioValidationError(f"Could not determine duration for '{path.name}'") from exc

    sample_rate_raw = info.get("sample_rate")
    sample_rate = int(sample_rate_raw) if sample_rate_raw else None

    return AudioInfo(path=path, duration_seconds=duration, sample_rate=sample_rate)

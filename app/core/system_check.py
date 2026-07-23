"""System resource checks - currently just a memory pre-flight estimate for
long files.

faster-whisper decodes an entire audio file into memory before transcribing
(no built-in chunked/streaming mode), so a genuinely long recording (many
hours) can need several GB of RAM. Properly solving this would mean
splitting long audio into chunks and stitching results back together -
a real re-architecture with its own correctness risks (exactly the class
of bug this session spent a long audit finding and fixing elsewhere), not
something to bolt on carelessly. This module is the honest middle ground:
warn clearly when a file looks likely to strain the machine, but never
block - the estimate is approximate, and refusing to even attempt a
transcription would be worse than a slow-but-successful one.
"""

from __future__ import annotations

import ctypes


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def available_memory_bytes() -> int | None:
    """Currently-free physical RAM, or None if it can't be determined."""
    try:
        status = _MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return status.ullAvailPhys
    except OSError:
        return None


# Rough estimate, deliberately generous rather than precise: faster-whisper
# decodes the whole file to a 16kHz mono float32 buffer (~64KB per audio
# second) plus mel-spectrogram features (~32KB per audio second), on top of
# a roughly constant ~1.5GB for the loaded model and app overhead. This
# exists to flag "this file is clearly a lot for this machine," not to
# predict actual peak usage precisely.
_BYTES_PER_AUDIO_SECOND = 64_000 + 32_000
_BASELINE_OVERHEAD_BYTES = 1_500_000_000


def estimate_required_memory_bytes(duration_seconds: float) -> int:
    return _BASELINE_OVERHEAD_BYTES + int(duration_seconds * _BYTES_PER_AUDIO_SECOND)


def memory_warning(duration_seconds: float) -> str | None:
    """A human-readable warning if this file's estimated memory need is
    uncomfortably close to (or over) what's currently free, else None.
    """
    available = available_memory_bytes()
    if available is None:
        return None
    required = estimate_required_memory_bytes(duration_seconds)
    if required < available * 0.8:
        return None

    required_gb = required / 1e9
    available_gb = available / 1e9
    return (
        f"This file is long enough that transcription may need roughly {required_gb:.1f}GB of RAM, "
        f"and only about {available_gb:.1f}GB is currently free. It may run slowly, or in rare cases "
        f"run out of memory - closing other programs first can help."
    )

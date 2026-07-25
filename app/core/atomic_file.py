"""Windows-safe atomic file writes/reads, extracted from Settings.save()/
load() so other persisted state (see app.core.queue_store) can reuse the
exact same, empirically-proven-necessary logic instead of a second
hand-rolled copy of Windows-concurrency-sensitive code.

Both quirks below were found via real concurrent load/save testing, not
theory - see tests/test_config.py's test_save_is_atomic_under_real_concurrent_writes.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write `data` to `path` atomically.

    `Path.write_bytes()` alone truncates the file immediately, then
    writes - a concurrent reader could see a half-written, invalid file
    (this happened for real with config.json before this fix existed).
    Writing to a per-call-unique temp file and renaming it into place is
    atomic on Windows/NTFS, so a concurrent reader only ever sees the old
    complete file or the new complete file, never a partial one. The temp
    name includes the PID and thread id specifically so two concurrent
    *writers* never collide on the same temp file either (not just
    readers vs. writers). The retry loop covers a second, distinct
    Windows quirk found while actually testing this under real
    concurrency: os.replace() can transiently raise PermissionError if
    another process has the destination open for reading at that exact
    instant (Windows locks files on read in a way POSIX doesn't) - the
    window is a read-then-close, typically sub-millisecond, so a short
    retry is enough.
    """
    temp_path = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
    temp_path.write_bytes(data)
    try:
        for attempt in range(10):
            try:
                os.replace(temp_path, path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.02)
    finally:
        temp_path.unlink(missing_ok=True)


def read_bytes_with_retry(path: Path, attempts: int = 10) -> bytes:
    """`write_bytes_atomic()`'s atomic rename can transiently deny a
    concurrent read (found empirically under real concurrent load/save
    testing - Windows can briefly lock a file mid-rename in a way POSIX
    doesn't). The window is tiny, so a short retry is enough; if it's
    still failing after these attempts, let the real error surface.
    """
    for attempt in range(attempts):
        try:
            return path.read_bytes()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.02)

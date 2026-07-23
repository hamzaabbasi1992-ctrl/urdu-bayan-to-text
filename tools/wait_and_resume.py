"""One-shot helper: wait until no 'Urdu Bayan Transcriber' GUI window is
running (so it never competes for CPU with the user's own batch), then
resume whichever of the target files aren't already fully transcribed.

Not part of the app itself - a throwaway operational script for this one
overnight run.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.cli import run_files  # noqa: E402
from app.core.config import Settings  # noqa: E402

FILES = [
    Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\21st Shab\Bayan.mp3"),
    Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\22nd Shab\Bayan.mp3"),
    Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\23rd Shab\Bayan.mp3"),
    Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\24th Shab\Bayan.mp3"),
    Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\25th Shab\Bayan.mp3"),
    Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\26th Shab\Bayan.mp3"),
    Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\27th Shab\Bayan.mp3"),
    Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\28th shab\Bayan Mufti Hamza Al Abbasi.mp3"),
    Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\29th Shab\Bayan Hazrat.mp3"),
    Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\30th Shab\Bayan Mufti Hamza.mp3"),
]

_CHECK_CMD = [
    "powershell", "-NoProfile", "-Command",
    "(Get-Process -Name python -ErrorAction SilentlyContinue | "
    "Where-Object {$_.MainWindowTitle -eq 'Urdu Bayan Transcriber'}).Count",
]


def gui_batch_running() -> bool:
    result = subprocess.run(_CHECK_CMD, capture_output=True, text=True)
    try:
        return int(result.stdout.strip() or "0") > 0
    except ValueError:
        return False


def main() -> None:
    print("Waiting for the user's own Urdu Bayan Transcriber window to close before resuming...", flush=True)
    while gui_batch_running():
        time.sleep(120)

    print("Clear to resume. Checking which files still need work...", flush=True)
    settings = Settings.load()
    output_root = Path(settings.output_folder)
    remaining = [f for f in FILES if not (output_root / f.stem / f"{f.stem}.json").exists()]
    print(f"{len(remaining)} of {len(FILES)} file(s) remaining: {[f.name for f in remaining]}", flush=True)

    if not remaining:
        print("All target files already completed - nothing to do.", flush=True)
        return

    run_files(remaining, settings)


if __name__ == "__main__":
    main()

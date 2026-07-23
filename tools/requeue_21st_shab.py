"""One-shot helper: wait until no other app.cli/app.main process is running,
then re-transcribe 21st Shab (lost to the output-folder-collision bug fixed
this session - see git log). Not part of the app itself, a throwaway
operational script for this one follow-up.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.cli import run_files  # noqa: E402
from app.core.config import Settings  # noqa: E402

TARGET = Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\21st Shab\Bayan.mp3")

_CHECK_CMD = [
    "powershell", "-NoProfile", "-Command",
    "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
    "Where-Object { $_.CommandLine -match 'app\\.(cli|main)' }).Count",
]


def other_batch_running() -> bool:
    result = subprocess.run(_CHECK_CMD, capture_output=True, text=True)
    try:
        return int(result.stdout.strip() or "0") > 0
    except ValueError:
        return False


def main() -> None:
    print(f"Waiting for other transcription work to finish before re-running {TARGET.name}...", flush=True)
    while other_batch_running():
        time.sleep(120)

    print("Clear to run. Starting 21st Shab...", flush=True)
    settings = Settings.load()
    run_files([TARGET], settings)


if __name__ == "__main__":
    main()

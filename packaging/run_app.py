"""PyInstaller entry point.

A thin wrapper outside the `app` package rather than pointing PyInstaller at
app/main.py directly - that would import app.main as both __main__ and as
app.main (since main.py lives inside the app package it also belongs to),
which can cause duplicate-module surprises in a frozen build.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

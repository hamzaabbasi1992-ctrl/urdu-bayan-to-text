"""Process bootstrap that must run before any other `app.*` module is
imported, in every entry point (app.main, app.cli, ...).

Kept dependency-free (stdlib only) so importing it can never itself trigger
the ordering problem it exists to prevent.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def app_root() -> Path:
    """Where bundled extras (tools/ffmpeg) live, relative to *this run*.

    Running from source, that's the project root (two levels up from this
    file, in app/). Running as a PyInstaller build, bundled `datas` files
    (per the .spec) land inside the runtime's own extraction/support folder
    - `sys._MEIPASS`, PyInstaller's own documented way to find them - which
    for a --onedir build is the "_internal" folder next to the .exe, *not*
    the same directory as the .exe itself.
    """
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent.parent


def ensure_bundled_ffmpeg_on_path() -> None:
    """If ffmpeg was bundled/downloaded next to the app, put it on PATH.

    Purely a convenience for users who don't have ffmpeg installed system-wide -
    transcription itself never depends on this (faster-whisper decodes audio
    on its own); it only enables the optional corrupt-file pre-check. Must run
    before app.core.audio_probe (or anything importing it) is imported, since
    pydub checks for ffmpeg on PATH once, at import time.
    """
    bundled_bin = app_root() / "tools" / "ffmpeg" / "bin"
    if bundled_bin.is_dir():
        os.environ["PATH"] = str(bundled_bin) + os.pathsep + os.environ.get("PATH", "")


def ensure_cuda_dll_directories() -> None:
    """Register any pip-installed NVIDIA CUDA library directories (e.g. from
    the optional `nvidia-cublas-cu12` package) so CTranslate2's own DLL
    loading can find them.

    CTranslate2 bundles cuDNN but not cuBLAS - GPU inference needs
    cublas64_12.dll from a separately pip-installed nvidia-*-cu12 package,
    which CTranslate2 has no way to know the location of on its own. Must
    run before `ctranslate2` is imported anywhere, since
    `os.add_dll_directory` only affects DLL loads that happen after it's
    called. A no-op if no such package is installed (e.g. CPU-only setups).
    """
    if sys.platform != "win32":
        return
    import site

    for site_dir in site.getsitepackages():
        nvidia_dir = Path(site_dir) / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for bin_dir in nvidia_dir.glob("*/bin"):
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass

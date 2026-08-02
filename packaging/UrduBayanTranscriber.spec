# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build spec. Build with:
    pyinstaller packaging/UrduBayanTranscriber.spec --noconfirm
from the project root (paths below are resolved relative to this file).
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

project_root = Path(SPECPATH).parent  # noqa: F821 - SPECPATH is injected by PyInstaller

datas = []
ffmpeg_bin = project_root / "tools" / "ffmpeg" / "bin"
if ffmpeg_bin.is_dir():
    datas.append((str(ffmpeg_bin), "tools/ffmpeg/bin"))

# The base Urdu wordlist for the opt-in dictionary-check feature
# (app.core.urdu_dictionary) - a plain committed asset, not a Python
# package, so it needs the same manual entry as ffmpeg above rather than
# collect_data_files().
urdu_wordlist = project_root / "resources" / "dictionaries" / "urdu_words.txt"
if urdu_wordlist.exists():
    datas.append((str(urdu_wordlist), "resources/dictionaries"))

# faster_whisper ships a non-Python data file (its Silero VAD .onnx model)
# that PyInstaller's import-based analysis can't discover on its own -
# there's no community hook for this package (unlike av/numpy/etc, which
# already get handled automatically). Without this, VAD - on by default -
# crashes every single file at runtime with a "file doesn't exist" error
# that only shows up once the frozen build actually runs, not at build time.
datas += collect_data_files("faster_whisper")

a = Analysis(  # noqa: F821
    [str(project_root / "packaging" / "run_app.py")],
    pathex=[str(project_root)],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "faster_whisper",
        "ctranslate2",
        "av",
        "huggingface_hub",
        "tokenizers",
        "docx",
        "soundfile",
        "pydub",
        "orjson",
        "anthropic",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="UrduBayanTranscriber",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="UrduBayanTranscriber",
)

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

# The bundled Quran text + surah names for the opt-in Quran-quotation check
# (app.core.quran_reference) - same reasoning as the wordlist above.
quran_dir = project_root / "resources" / "quran"
if quran_dir.is_dir():
    datas.append((str(quran_dir), "resources/quran"))

# The app icon (.ico, for the exe/shortcut) and the generated spin-box arrow
# glyphs the dark theme references (see app.gui.theme) - Qt's own built-in
# spin arrows don't render visibly against this theme, real image assets do.
icon_dir = project_root / "resources" / "icon"
if icon_dir.is_dir():
    datas.append((str(icon_dir), "resources/icon"))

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
        "openai",
        "google.genai",
        # NOT included: transformers/torch. They're only used by
        # ModelManager's lazy on-the-fly-conversion fallback (the
        # "large-v3-urdu-full" model, or a custom unconverted HF repo) - real
        # dependencies, hundreds of MB each, that would bloat every install
        # for a feature most users won't touch. That model only works when
        # running from source via Start.bat (which pip-installs them from
        # requirements.txt); the packaged .exe doesn't carry them.
        #
        # ALSO NOT included: nvidia-cublas-cu12's cublas64_12.dll (see
        # app.bootstrap.ensure_cuda_dll_directories and requirements.txt) -
        # needed for GPU transcription on ANY model, not just the fallback
        # above, but hiddenimports can't pull in a bare DLL like this since
        # nothing imports it as a Python module; PyInstaller's `binaries=`
        # would be the way in, deliberately not done here yet since it's a
        # ~550MB add to every install. Until that's decided, the packaged
        # .exe's GPU path only works on machines that already have cuBLAS
        # available system-wide (e.g. a full CUDA Toolkit install) - running
        # from source via Start.bat is the reliable GPU path today.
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
    icon=str(project_root / "resources" / "icon" / "app.ico"),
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

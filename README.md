# Urdu Bayan Transcriber

An offline Windows app that turns Urdu Islamic bayan audio into **literal**
Urdu text. It never summarizes, paraphrases, translates, or rewrites what
was said - only what was actually recognized from the audio.

## Quick Start (no technical knowledge needed)

1. Double-click **"Urdu Bayan Transcriber"** on your Desktop.
   - The very first time, a black window will appear and set itself up
     automatically (a few minutes, one-time only). Just leave it alone until
     it says setup is complete and the app window opens.
   - Every time after that, it opens straight away.
2. Drag your audio file (or a whole folder of them) into the app window.
3. Click **Start**.
4. Wait for it to finish - you'll see progress and a time estimate.
5. When it says **"Transcription complete"**, click **Open Output Folder**
   to see your text.

That's it. By default, your transcripts are saved in:
`Documents\Urdu Bayan Transcripts`

Each audio file gets its own folder there, containing a plain text file, a
Word document, a subtitle file, and a detailed JSON file - all with the
exact same wording.

You never need to touch Settings. The defaults are already tuned for
accurate Urdu transcription.

## If something goes wrong

- If double-clicking the shortcut does nothing, open the project folder
  (`urdu bayan to text` on your Desktop) and double-click `Start.bat`
  directly - it will show any error message in the black window.
- If setup fails with an internet-related message, check your connection
  and double-click the shortcut again - it will resume where it left off.
- If a specific file shows "Error" in the queue after a batch finishes,
  everything else in the batch still completes normally; hover/check that
  file's entry for the reason (often a genuinely corrupt or empty file).

---

## For technical readers

### Requirements

- Windows 10/11
- Python 3.11 (only needed the first time; `Start.bat` sets up an isolated
  environment automatically)

`Start.bat` also best-effort downloads a portable `ffmpeg` into
`tools\ffmpeg\` on first run. This is optional - faster-whisper decodes
audio on its own - it only enables an extra corrupt-file pre-check.

### Manual setup (equivalent to what Start.bat does)

```powershell
cd "urdu bayan to text"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m app.main
```

On first run, the selected model is downloaded from Hugging Face and cached
locally (several GB for `large-v3` / `large-v3-urdu`, one-time only). After
that, transcription is fully offline.

### Output layout

```
Lecture01.mp3
  -> Lecture01/
       Lecture01.txt   (plain verbatim transcript)
       Lecture01.docx  (timestamped Word document)
       Lecture01.srt   (subtitle file)
       Lecture01.json  (full structured transcript: segments, words, timing, params)
```

A batch log (`batch_<timestamp>.log`) is written to the output folder for
every run (processing time, model used, errors/warnings). A rolling app log
lives at `%APPDATA%\UrduBayanTranscriber\logs\app.log`.

### Settings reference (File -> Settings…)

| Setting | Default | Notes |
|---|---|---|
| Quality preset | Balanced | Balanced (today's defaults) or Best Accuracy (`float32`/no quantization on CPU, higher beam-search patience) - the dialog shows which one this specific machine is recommended to use |
| Processing device | Auto-detect | Auto picks GPU if a CUDA-capable NVIDIA GPU is detected, else CPU. The GPU option is disabled with a tooltip on machines with no usable GPU (this dev machine included) |
| Model | `large-v3-urdu` | tiny / base / small / medium / large-v3 / large-v3-urdu / any HF model id |
| Language | `ur` | |
| Beam size | 5 | |
| Temperature | 0 | ladders up to 1.0 automatically if a decode looks broken (see below) |
| Best of | 5 | |
| VAD filter | on | |
| Condition on previous text | off | |
| Word timestamps | on | |
| Hallucination silence threshold | 2.0s | Whisper's own silence-hallucination suppression |
| No-repeat n-gram size / repetition penalty | off | opt-in, off by default to avoid suppressing genuine dhikr repetition |
| VAD threshold / min silence / padding / max chunk | library defaults | exposed for tuning, not overridden without evidence |
| Audio preprocessing (loudness norm + high-pass) | off | experimental, opt-in |
| Custom dictionary | empty | your own recurring names/terms, fed into Whisper's `hotwords` |
| Flag words not in the Urdu dictionary | off | experimental, opt-in - a fixed ~150,000-word list will miss real proper nouns/rare words, so this is a display-only aid to try, not a default |
| Compute type | `int8` | CPU-optimized |
| Threads | CPU core count | |

Settings persist at `%APPDATA%\UrduBayanTranscriber\config.json`.

### Preventing repeated/hallucinated words

Three independent, deterministic mechanisms - never AI post-processing:

1. **Temperature fallback** - if a segment's decode looks broken (too
   repetitive or too low-confidence), Whisper automatically retries it with
   more randomness instead of returning the stuck result.
2. **`app/core/hallucination.py`** - after the fact, flags (never deletes or
   rewrites) any segment where a short phrase repeats 3+ times in a row.
   Shows as a ⚠ marker, with its own color distinct from the confidence
   colors - a stuck loop can have a deceptively *high* confidence score.
3. **Review Mode** (in the transcript panel) surfaces every flagged segment
   so you can listen and manually correct it (see below) - correcting never
   touches the raw `.txt` export, which always stays the exact original
   model output.

### Architecture

```
app/
  core/     - GUI-independent pipeline: config, models, audio validation,
              model loading, the transcription engine, exporters, batch queue
  workers/  - QThread bridge that runs the core pipeline and emits Qt signals
  gui/      - PySide6 widgets; render state and forward user intent only
```

The engine, job queue, and exporters have no Qt dependency and can be driven
from a script or test directly. `Segment`/`Word` carry an unused `speaker`
field and `exporters/base.py` defines a small `Exporter` protocol, so future
work (speaker diarization, translation, subtitle editing, OCR) can be added
as new modules alongside the existing pipeline rather than changes to it.

### Notes on the default model

`kingabzpro/whisper-large-v3-urdu` on Hugging Face is a PyTorch/transformers
checkpoint, not a CTranslate2 model, so it isn't directly loadable by
faster-whisper. This app uses the pre-converted CTranslate2 int8 build,
`kingabzpro/whisper-large-v3-urdu-ct2`, for the "large-v3-urdu" model choice.
`app/core/model_manager.py` will also attempt an on-the-fly conversion if a
custom, unconverted Hugging Face model id is ever configured.

### Running the tests

```powershell
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\pytest
```

The suite (`tests/`) never touches the real `%APPDATA%\UrduBayanTranscriber`
checkpoint database or config - everything runs against `tmp_path`, so it's
always safe to run alongside (or instead of) a real batch. The concurrency
lock tests spawn real short-lived processes rather than mocking Windows
APIs - that's what caught a real bug in `_pid_is_alive` during development.

### Building the installer

```powershell
.venv\Scripts\pip install pyinstaller
.venv\Scripts\pyinstaller packaging\UrduBayanTranscriber.spec --noconfirm --distpath packaging\dist --workpath packaging\build
# then, with Inno Setup 6 installed:
iscc packaging\UrduBayanTranscriber.iss
```

Produces `packaging\output\UrduBayanTranscriberSetup.exe` - fully
self-contained (bundled Python + all dependencies), no Python required on
the installing machine. The Whisper model itself still downloads on first
run rather than being bundled, to keep the installer a reasonable size.

**The installer isn't code-signed.** Anyone installing it will see a
Windows SmartScreen warning ("Windows protected your PC") - clicking "More
info" -> "Run anyway" gets past it, one time. This isn't something fixable
in code: removing the warning requires a code-signing certificate from a
Certificate Authority (roughly $200-500/year for a standard cert, or
Microsoft's newer Trusted Signing service at a lower monthly cost but
needing a verified Azure/business account) and then signing the built exe
as part of the release process. For sharing with family/a small circle,
the one-time SmartScreen click-through is normal for unsigned tools and
not a sign anything is wrong.

### Known limitations

- **Very long recordings and memory.** faster-whisper decodes an entire
  audio file into memory before transcribing - there's no built-in chunked/
  streaming mode. An 8-hour file needs roughly 4-5GB of RAM. `app/core/
  system_check.py` warns in the batch log if a file's estimated need is
  close to what's currently free, but doesn't block the attempt (the
  estimate is approximate, and refusing to try would be worse than a slow
  success). Properly removing this ceiling would mean splitting long audio
  into chunks and stitching results back together - a real project of its
  own, not something to bolt on without the same care given to the rest of
  this pipeline.
- **`Settings` is a single flat dataclass with 30+ fields.** Works
  correctly (covered by the test suite), but a future pass grouping it into
  sub-groups (decoding / VAD / performance) would be more maintainable as
  more parameters get added. Not done yet, since it touches every call site
  that reads settings for no functional gain - a deliberate choice not to
  add that regression risk without a clear reason to.

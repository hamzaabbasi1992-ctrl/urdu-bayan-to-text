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
| Model | `large-v3-urdu` | tiny / base / small / medium / large-v3 / large-v3-urdu |
| Language | `ur` | |
| Beam size | 5 | |
| Temperature | 0 | |
| Best of | 5 | |
| VAD filter | on | |
| Condition on previous text | off | |
| Word timestamps | on | |
| Compute type | `int8` | CPU-optimized |
| Threads | CPU core count | |

Settings persist at `%APPDATA%\UrduBayanTranscriber\config.json`.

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

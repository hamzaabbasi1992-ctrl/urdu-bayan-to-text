# Handoff

Read this first if you're picking up this project cold (a new AI session/tool,
or resuming after hitting a usage limit). Updated at the end of every major
task - if you're an AI agent finishing significant work here, update this
file before you stop, using the template at the bottom.

## Current objective

No task is currently in progress - this is a safe entry point.

## What was last completed (2026-08-07, free/local AI + accuracy-improvement suite)

User's ask: move off paid cloud AI entirely ("i cant use ai bcz of api call i
want it free"), and build out a set of accuracy-improvement ideas discussed
earlier (a pasted second-AI-opinion conversation about correction
strategies) - explicitly told to "do all these tasks", so this was built as
one large session rather than piecemeal confirmations. Five pieces landed,
all with tests, 340 tests passing overall (up from 271):

1. **Ollama provider (local, free) - now the default.** New
   `app/core/ai_providers/ollama_provider.py`: a plain `httpx` POST to
   `http://localhost:11434/api/chat` (Ollama's local server), no SDK, no
   key. The shared `request_text(api_key, ...)` interface's `api_key` slot
   is repurposed to carry the *model name* instead (`Settings.ollama_model`,
   default `"qwen2.5:7b-instruct"` - chosen for a good multilingual/Urdu-
   quality-to-size ratio, editable in Settings, not something the user was
   made to pick blind). `Settings.ai_provider` default changed from
   `"anthropic"` to `"ollama"`. Wired into `ai_correction.py`/`ai_review.py`
   `_BACKENDS` and `SettingsDialog`. **User still needs to install Ollama
   itself and `ollama pull qwen2.5:7b-instruct` (or their own model choice)
   on this machine** - confirmed via `where ollama`/`ollama list` that it
   isn't installed here yet as of this session; the app gives a friendly
   "Could not reach Ollama - make sure it's installed and running" error
   until then, it doesn't crash.
2. **Word-level audio playback.** `AudioPlayer.play_range(start, end)` (new)
   seeks and auto-pauses at a requested end point, reusing the existing
   `QMediaPlayer`-backed transport (speed control already existed). Wired
   to a new right-click "▶ Play "word" (Ns)" action per low-confidence word
   in `TranscriptView` (`word_play_requested` signal ->
   `MainWindow`->`AudioPlayer`). This is what makes "re-listen at a
   different speed" actually possible per-word, not just per-line as before.
3. **Phonetic homophone normalization** in
   `app/core/urdu_dictionary.suggest_corrections()`: Urdu has several
   letter groups that sound identical but are spelled differently (س/ص/ث,
   ز/ذ/ض/ظ, ت/ط, ہ/ح, ک/ق) - exactly where Whisper's acoustic mistakes
   land, and exactly what plain difflib spelling-similarity can miss when
   more than one such letter is wrong in the same word. Real regression
   test: "حضرت" vs a simulated mishearing "ہزرت" scores only 0.5 on raw
   spelling (below the 0.6 cutoff) but is a perfect phonetic match. **Found
   and fixed a real bug while writing that test**: the first version built a
   `{phonetic_key: word}` dict, which silently drops every word but one
   whenever two real dictionary words share a phonetic key (common) - fixed
   to a `{phonetic_key: [word, ...]}` index instead.
4. **"Re-check Low-Confidence Words…"** (new `app/core/recheck.py` +
   `app/workers/recheck_worker.py`): the user's own original idea, built
   properly. Only runs when explicitly clicked, after a file is fully
   transcribed (never mid-batch, so it never competes with a running job
   for GPU/CPU - confirmed this was fine with the user first). For each
   word Whisper itself flagged low-confidence, extracts just that word's
   own audio span (±0.4s padding) via ffmpeg, re-decodes it 4 times
   (temperatures 0.0/0.2/0.4, plus once slowed 25% via ffmpeg's `atempo`),
   and keeps whichever pass got the best `avg_logprob`. Feeds results into
   the *same* Accept/Reject review flow "AI Review Transcript" already
   used (`_ai_review_pending`) rather than building a parallel UI - nothing
   is ever auto-applied, consistent with every other signal in this app.
   `app.core.confidence.low_confidence_words` was promoted from a private
   `transcript_view.py` helper to a shared public function since both now
   need the exact same definition.
5. **Correction memory** (new `app/core/correction_memory.py`, stored at
   `%APPDATA%\UrduBayanTranscriber\correction_memory.json`): every accepted
   correction (manual edit, quick-fix, Ask AI, AI Review, Re-check - all
   funnel through `TranscriptView._apply_text_correction`) is diffed
   word-for-word (only when old/new have the same word count, so a
   structural edit like collapsing a repeat isn't misattributed) and
   logged. Two uses, both still advisory-only: (a) a word known to have
   been wrong before is now offered *first* in the right-click "Replace"
   submenu, labeled "✓ <word> (corrected before)" - the same person's
   recurring names/terms tend to get misheard the same way every time; (b)
   the 20 most-recently-used corrections are appended as few-shot examples
   to the "AI Review Transcript" system prompt. Capped at 500 entries,
   evicting least-recently-used.
   **Deliberately did NOT auto-apply repeats silently**, even though it was
   floated as a possible design earlier in conversation - every other
   correction mechanism in this entire app requires an explicit human
   Accept/Reject, and breaking that one invariant for convenience felt like
   the wrong tradeoff for religious-lecture content specifically. Flagged
   this reasoning back to the user in the final summary rather than
   silently deciding it.
   **Real test-isolation issue caught while building this**: `ai_review.py`
   and `transcript_view.py` both now transitively touch real
   `%APPDATA%\UrduBayanTranscriber\` if `recent_examples()`/
   `record_correction()`/`known_correction()` aren't mocked - added
   autouse fixtures to `test_ai_review.py` and `test_transcript_view.py`
   stubbing these by default (see
   `[[feedback-root-cause-investigation]]`'s "test suite must never touch
   real %APPDATA%" rule) plus a dedicated `test_correction_memory.py` that
   always monkeypatches `correction_memory_file()` to a tmp_path.

Also fixed two more stale single-provider mentions found while touching
this code (same pattern as the closeEvent text from the audit earlier):
`TranscriptView`'s "AI Review Transcript" tooltip and confirmation dialog
both hardcoded "Anthropic's API" - both now say "whichever AI provider is
selected in Settings."

## What was completed (2026-08-05, fixed all 3 audit findings)

User asked to fix everything flagged in the full-app audit below. All three:

- **Settings/batch concurrency fixed**: `MainWindow._open_settings()` now
  refuses to open the dialog at all while a batch is running (checked via
  the same `self._worker is not None and self._worker.isRunning()` pattern
  already used elsewhere), showing an information box telling the user to
  pause/stop first. Removes the race entirely rather than trying to make
  the mutation itself safe. `tests/test_main_window_settings_guard.py`
  (new) covers blocked/allowed/allowed-after-finish.
- **Google provider network-error message fixed**: `google_provider.py` now
  also catches `httpx.RequestError` (the shared base for connection/
  timeout/DNS failures) alongside the existing `genai_errors.APIError`
  catch, giving the same "Could not reach Google - check your internet
  connection" wording Anthropic/OpenAI already give. Root cause: unlike the
  other two SDKs, `google-genai` never wraps transport failures in its own
  exception type - `APIError` only ever wraps an actual HTTP response - so
  a real network failure was surfacing as a raw `httpx` exception and
  falling through to the worker's generic catch-all. Test added to
  `test_ai_providers_google.py`.
- **Quran candidate-tally fixed**: `quran_reference.py`'s tally-building
  loop (was inlined in `find_quran_match`) is now its own
  `_candidate_tally()` function, iterating `set(normalized_words)` instead
  of the raw list - a word repeated in a line (dhikr-style repetition) no
  longer inflates a verse's shared-word count. Never produced a wrong final
  answer (the final `difflib` ratio threshold already filtered it out), but
  now matches the "N distinct shared words" semantics `_MIN_SHARED_WORDS`
  actually intends. Regression test added directly against the new
  function (`test_candidate_tally_counts_a_repeated_word_only_once`).
- Full suite: **276 tests passing** (271 prior + 5 new across the three
  fixes above).

## What was completed (2026-08-05, full-app audit)

- User asked for a total audit of the app (not a new feature). Reviewed
  every module touched this session end-to-end: `quran_reference.py`,
  `ai_providers/*` + `ai_correction.py`/`ai_review.py` dispatch,
  `job_queue.py`'s Stop-at-50% logic, `main_window.py`'s settings-reload/
  window-geometry/pause changes, `theme.py`, and test coverage.
- **Real bug found and fixed**: `MainWindow.closeEvent()`'s confirmation
  dialog (shown when closing while a batch is running) still said the
  current file "will resume from where it stopped" unconditionally - false
  since the Stop-at-50% feature was added earlier this session (a file
  ≥50% done gets finalized as Done instead of resuming). Text now covers
  both outcomes correctly.
- **Real test-coverage gap found and fixed**: `SettingsDialog` (30+ fields,
  including this session's AI-provider dropdown + 3 API key fields) had
  *zero* dedicated tests. Added `tests/test_settings_dialog.py` covering
  construction, provider/key preselection, unknown-saved-provider fallback,
  and `apply_to()` round-tripping.
- **Flagged for the user, not fixed** (per
  [[feedback-discuss-before-major-work]] - these need a decision, not a
  unilateral fix):
  - Moderate: `MainWindow._open_settings()` mutates the live `Settings`
    object in place via `apply_to()`, and that same object is read by the
    background `TranscriptionWorker`/`JobQueue` - nothing stops opening
    Settings and applying a change mid-batch, which could hand the running
    or next-queued file an inconsistent mix of old/new parameters. Needs a
    design call (disable Settings menu while running? queue the change?).
  - Minor: `google_provider.py` has no explicit network-connection error
    mapping (unlike `anthropic_provider.py`/`openai_provider.py`, which
    both give a friendly "check your internet connection" message) - falls
    through to a generic "Unexpected error" instead. Easy one-line fix if
    wanted.
  - Low/cosmetic: `quran_reference.py`'s candidate-tally step in
    `find_quran_match()` can double-count a repeated distinctive word
    within one line, inflating a candidate's score without inflating match
    quality - self-corrects via the final `difflib` ratio threshold, so it
    never produces a wrong result, just compares a few extra candidates.
- Full suite: **271 tests passing** (266 prior + 5 new in
  `test_settings_dialog.py`).

## What was completed (2026-08-04, later session)

- **Fixed the actual root cause of a long "settings won't stick" saga**:
  `MainWindow` only ever read `Settings.load()` once, at `__init__` -
  changing `config.json` while the app was open (whether by hand or via the
  Settings dialog) had no effect on the running process, and worse,
  `closeEvent()` unconditionally saves whatever's in memory, so closing the
  app after an external edit silently overwrote that edit right back to the
  stale values. Fixed: `_start_batch()` now reloads `Settings.load()` fresh
  (and re-propagates dictionary/Quran/AI settings to `TranscriptView`)
  every time Start is clicked - a settings change now takes effect on the
  next batch, no app restart required.
- **Window geometry fix**: the app only ever did `self.resize(saved_w,
  saved_h)` with no regard for the current screen's actual bounds or
  whether the window had been maximized - closing maximized (or opening on
  a different-resolution machine) reopened as a plain, oddly-sized window.
  Added `Settings.window_maximized`; `MainWindow._restore_window_geometry()`
  now clamps saved size to the current screen and calls `showMaximized()`
  when appropriate; `closeEvent` now saves `isMaximized()` and
  `normalGeometry()` (not `width()`/`height()`, which return the
  full-screen size while maximized).
- **App icon**: user supplied `app icon.png` (project root). Converted to
  `resources/icon/app.ico` (multi-resolution). Desktop shortcut
  (`Urdu Bayan Transcriber.lnk`) now points at it; also wired into
  `packaging/UrduBayanTranscriber.spec`'s `EXE(icon=...)` for the packaged
  .exe. Not yet rebuilt/tested in an actual PyInstaller build.
- **Theme polish pass** (user asked for the existing single dark theme made
  more readable, explicitly declined a light/dark/black theme *switcher* as
  too much work for the value): found and fixed real invisible-widget bugs
  the same way as the earlier `QPlainTextEdit`/`QTabBar`/`QCheckBox` fixes -
  `QSpinBox`/`QDoubleSpinBox` up/down arrows rendered completely invisible
  (verified: Qt's native arrow glyph doesn't pick up QSS `color` on this
  style, AND the usual CSS transparent-border "triangle" trick renders as a
  solid rectangle, not a triangle, in Qt's QSS engine - neither is a known
  Qt limitation worth relitigating, just verify visually before trusting
  either approach). Fixed with real generated PNG arrow icons
  (`resources/icon/spin_{up,down}[_disabled].png`, made via a one-off PIL
  script) referenced through `image: url(...)` with an absolute path from
  `app_root()`. Also added a subtle `QListWidget::item:hover` state.
- Also fixed two accidentally-changed settings found while debugging the
  above: `condition_on_previous_text` had been switched on (risks
  compounding decode errors across segments - recommended off for this
  content) and `vad_threshold` had somehow become `0.0` (default `0.5`,
  makes VAD barely filter anything). Both reset.
- Reverted `model_name` back to `large-v3-urdu` (int8) with `beam_size`/
  `best_of` back to `5` - the `large-v3-urdu-full` (genuine float16)
  experiment from earlier in the day was reliably ~2x slower even at the
  minimum `beam_size=1` its VRAM budget required, and the user hit that
  wall twice. See `project_accuracy_tuning` memory for the fuller story if
  this gets revisited.

## Files most recently touched

New: `app/core/ai_providers/ollama_provider.py`, `app/core/recheck.py`,
`app/workers/recheck_worker.py`, `app/core/correction_memory.py`, and their
test files (`test_ai_providers_ollama.py`, `test_recheck.py`,
`test_recheck_worker.py`, `test_correction_memory.py`,
`test_main_window_recheck_context.py`). Changed: `app/core/config.py`
(`ollama_model` field, `ai_provider` default now `"ollama"`),
`app/core/ai_providers/base.py` (added to `PROVIDERS`),
`app/core/ai_providers/google_provider.py` (httpx.RequestError handling,
from the audit fix), `app/core/confidence.py` (`low_confidence_words`
promoted to public), `app/core/urdu_dictionary.py` (phonetic normalization
pass in `suggest_corrections`), `app/gui/widgets/audio_player.py`
(`play_range`), `app/gui/widgets/transcript_view.py` (word-level Play
action, Re-check button, correction-memory hooks - substantially changed),
`app/gui/widgets/settings_dialog.py` (Ollama model field),
`app/gui/main_window.py` (`set_recheck_context` wiring), `requirements.txt`
(`httpx` now explicit). Test isolation: `test_ai_review.py` and
`test_transcript_view.py` both got autouse fixtures stubbing
correction-memory functions - see the entry above for why.

## Current state of the code

- **340 tests passing** (`python -m pytest tests/ -q` from the project root
  - uses the project's own `.venv`, not a system Python).
- No known failing tests, no known crashes.
- Working tree has uncommitted changes (this project commits only when the
  user explicitly asks - check `git status` before assuming anything is
  saved to a commit). A *lot* has accumulated uncommitted across many
  sessions now - worth proactively asking the user about committing at some
  point, per [[feedback-discuss-before-major-work]] (don't just do it).

## What remains / not yet done

- **Ollama itself is not installed on this machine yet** (confirmed via
  `where ollama` / `ollama list` this session - neither found). The app's
  default provider is now Ollama, so "Ask AI"/"AI Review Transcript"/the
  model correction-memory few-shot path will show a friendly "Could not
  reach Ollama" error until the user installs it and pulls a model (e.g.
  `ollama pull qwen2.5:7b-instruct`, the configured default - editable in
  Settings if they'd rather use a different one they already have).
- **None of today's 5 features have been used end-to-end by the user yet**
  - only unit-tested with mocks (no real Ollama server, no real ffmpeg
    re-decode against real audio, no real accumulated correction-memory
    file). Worth watching for real-world surprises the mocks wouldn't catch
    - e.g. actual Ollama response latency/quality, whether the ±0.4s
    padding on Re-check clips is enough/too much in practice.
- The user has still not completed a real end-to-end test of "Ask AI" /
  "AI Review Transcript" with a cloud provider either - Anthropic account
  has no billing credit; no OpenAI/Google key added as of this update (now
  less pressing since Ollama is the free default, but the cloud providers
  are still there as an option).
- The packaged .exe icon (`EXE(icon=...)`) has not actually been rebuilt/
  verified - only the desktop shortcut icon has been confirmed working live.
- No light/dark/black theme switcher was built (user explicitly deferred
  this as not worth the effort) - don't build it without them asking again.
- Model/speed tradeoff: currently `large-v3-urdu` (int8), GPU, beam_size=5,
  best_of=5 - this is the user's original, previously-reliable setup.
  Verify against `app/core/config.py` before assuming this is still current
  if much time has passed.

## Known issues (not bugs in this codebase, just context)

- User's Anthropic API console has no billing credit (separate from any
  Claude.ai subscription) - the "anthropic" provider will fail with a
  billing error until they add credit at console.anthropic.com. No longer
  the default provider (Ollama is), so this matters less than before.
- User's GPU (Quadro T1000) has only 4GB VRAM - constrains model/beam_size
  choices; see git history around 2026-08-04 for the full reasoning already
  worked through (don't re-derive from scratch, it's already settled). Not
  a concern for Re-check/Ollama specifically - both run only after a batch
  finishes (or entirely on CPU for Ollama), never competing with a running
  transcription for GPU.
- **Important workflow fact**: the user runs this app from source via
  `Start.bat` (desktop shortcut points there), not the packaged installer -
  a source code change take effect on next launch with no rebuild. A
  *settings* change (config.json) takes effect on the next Start-click
  without even needing to close the app - but a *code* change still needs
  the app closed and reopened (Python doesn't hot-reload).

## Exact next step

None queued - wait for the user's next request. If they report Ollama
issues, first check it's actually installed/running (`ollama list` in a
terminal) before assuming it's an app bug.

---

## Template for the next update

When you (any AI agent) finish a significant task in this repo, replace the
sections above with fresh ones covering:

- **Current objective** - one line, what you were doing when you stopped.
- **What was completed** - bullet list, specific enough that a cold reader
  understands *what changed and why*, not just filenames.
- **Files most recently touched** - so the next agent knows where to look.
- **Current state of the code** - test suite status, anything broken.
- **What remains / not yet done** - the actual gap, not a vague TODO.
- **Known issues** - anything environmental/user-side worth knowing that
  isn't a code bug (API keys, hardware limits, pending user decisions).
- **Exact next step** - if there IS a queued, agreed-next action, say so
  precisely; if not, say "none queued, wait for the user."

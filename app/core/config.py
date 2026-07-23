"""Persistent user settings.

`Settings` mirrors every Whisper parameter the app exposes, plus app-level
preferences (output folder, window size). Saved as plain JSON so it's easy
to inspect or hand-edit if something goes wrong.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields

import orjson

from app.core.paths import config_file, default_output_dir

#: Shipped as the default hint dictionary - editable by the user in Settings.
#: These are recognition hints only (fed into Whisper's initial_prompt); the
#: transcript itself is never rewritten to match them. Kept to common,
#: high-frequency Arabic phrases and Islamic terminology that show up
#: constantly in bayan audio - the more of these Whisper already "expects,"
#: the less likely it is to phonetically mangle them.
DEFAULT_ISLAMIC_TERMS = (
    "صلى الله عليه وسلم, "  # ﷺ spelled form
    "رضي الله عنه, رضي الله عنها, رضي الله عنهم, "
    "رحمه الله, رحمها الله, "
    "الله تعالى, سبحانه وتعالى, "
    "رسول الله صلى الله عليه وسلم, "
    "صحابہ کرام, تابعین, "
    "بسم الله الرحمن الرحيم, "
    "الحمد لله, سبحان الله, الله أكبر, "
    "لا إله إلا الله, "
    "إن شاء الله, ما شاء الله, "
    "أستغفر الله, جزاك الله خيرا, "
    "القرآن الكريم, الحديث الشريف, السنة النبوية, "
    "أہل السنۃ والجماعۃ, "
    "تقویٰ, ایمان, عبادت, ذکر"
)


@dataclass(slots=True)
class Settings:
    # --- model / task ---------------------------------------------------
    # Kept as the Urdu-finetuned model (not plain "large-v3") since that's a
    # better match for this app's actual audio than the generic checkpoint -
    # both remain selectable, along with any custom Hugging Face model id.
    model_name: str = "large-v3-urdu"
    language: str = "ur"
    task: str = "transcribe"  # never exposed as editable to "translate"

    # --- core decoding ------------------------------------------------------
    beam_size: int = 5
    best_of: int = 5
    patience: float = 1.0
    length_penalty: float = 1.0
    temperature: float = 0.0
    initial_prompt: str = ""
    islamic_terms: str = DEFAULT_ISLAMIC_TERMS

    # --- filtering / thresholds ---------------------------------------------
    vad_filter: bool = True
    condition_on_previous_text: bool = False
    word_timestamps: bool = True
    no_speech_threshold: float = 0.6
    compression_ratio_threshold: float = 2.4
    log_prob_threshold: float = -1.0
    # On by default (0 = disabled): a real Whisper feature for detecting
    # hallucinated content that's surrounded by silence, using word
    # timestamps (already on) to find it - previously left off with no
    # strong reason to. Note this targets a *different* failure mode than
    # "stuck repeating a phrase while actually speaking" (see
    # app.core.hallucination for that one) - this one is specifically about
    # the model inventing words during silence/no-speech.
    hallucination_silence_threshold: float = 2.0

    # --- repetition controls -------------------------------------------------
    # Off by default: Islamic speech often has genuine repetition (dhikr,
    # emphasis) that the spec requires preserving, so these aggressive
    # filters are opt-in rather than on by default. The safer fixes for
    # "stuck repeating" decoding loops are temperature fallback (see
    # effective_temperature) and post-hoc detection/flagging (see
    # app.core.hallucination), neither of which can ever suppress genuine
    # repeated speech the way these two blunt instruments can.
    no_repeat_ngram_size: int = 0  # 0 = disabled; e.g. 5+ blocks long repeated phrase loops
    repetition_penalty: float = 1.0  # 1.0 = disabled

    # --- audio preprocessing -------------------------------------------------
    # Off by default - see app.core.audio_preprocess for why. Opt-in
    # experiment, not a proven fix for this specific audio.
    enable_audio_preprocessing: bool = False

    # --- voice activity detection (sub-parameters of vad_filter) -----------------
    # Exposed for experimentation, but left at faster-whisper's own
    # well-tested library defaults rather than guessed overrides - there's
    # no reference transcript to measure WER against this specific audio,
    # so changing these without evidence would be a guess dressed up as a fix.
    vad_threshold: float = 0.5
    vad_min_silence_duration_ms: int = 2000
    vad_speech_pad_ms: int = 400
    vad_max_speech_duration_s: float = 0.0  # 0 = unlimited (matches library default of inf)

    # --- performance -----------------------------------------------------
    compute_type: str = "int8"
    threads: int = field(default_factory=lambda: max(1, (os.cpu_count() or 4)))

    # --- app-level ------------------------------------------------------
    output_folder: str = field(default_factory=lambda: str(default_output_dir()))
    window_width: int = 1150
    window_height: int = 760

    def effective_initial_prompt(self) -> str | None:
        """Combine the free-text prompt and the terminology dictionary hints.

        Both are inputs to Whisper's own `initial_prompt` decoding parameter -
        a legitimate way to bias recognition toward expected vocabulary. This
        never touches the transcript after the fact.
        """
        parts = [p.strip() for p in (self.initial_prompt, self.islamic_terms) if p and p.strip()]
        return " ".join(parts) if parts else None

    def effective_hallucination_silence_threshold(self) -> float | None:
        return self.hallucination_silence_threshold if self.hallucination_silence_threshold > 0 else None

    def effective_vad_parameters(self) -> dict:
        return {
            "threshold": self.vad_threshold,
            "min_silence_duration_ms": self.vad_min_silence_duration_ms,
            "speech_pad_ms": self.vad_speech_pad_ms,
            "max_speech_duration_s": self.vad_max_speech_duration_s if self.vad_max_speech_duration_s > 0 else float("inf"),
        }

    def effective_temperature(self) -> list[float]:
        """Temperature fallback ladder, starting at the configured value.

        A single fixed temperature (especially 0.0, fully deterministic)
        has no way to recover if a segment's decode goes bad - it just
        returns the bad result, which is how "stuck repeating the same
        phrase" loops happen. Whisper's own fix for this is to retry that
        segment at a higher temperature only when compression_ratio_threshold
        or log_prob_threshold flags the decode as broken - this ladder is
        what enables that, without affecting segments that decoded fine.
        """
        ladder = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        return [t for t in ladder if t >= self.temperature] or [self.temperature]

    def decoding_fingerprint(self) -> str:
        """A short string capturing every setting that changes what gets
        recognized (not just the model name) - used to invalidate a
        checkpoint if settings changed since it was saved, so a resumed
        transcript never silently mixes segments decoded under different
        settings. See app.core.checkpoint_store.
        """
        parts = (
            self.model_name, self.language, self.task, self.beam_size, self.best_of,
            self.patience, self.length_penalty, self.temperature, self.effective_initial_prompt(),
            self.vad_filter, self.condition_on_previous_text, self.no_speech_threshold,
            self.compression_ratio_threshold, self.log_prob_threshold,
            self.effective_hallucination_silence_threshold(), self.no_repeat_ngram_size,
            self.repetition_penalty, self.vad_threshold, self.vad_min_silence_duration_ms,
            self.vad_speech_pad_ms, self.vad_max_speech_duration_s, self.enable_audio_preprocessing,
        )
        return "|".join(str(p) for p in parts)

    def save(self) -> None:
        config_file().write_bytes(orjson.dumps(asdict(self), option=orjson.OPT_INDENT_2))

    @classmethod
    def load(cls) -> "Settings":
        path = config_file()
        if not path.exists():
            settings = cls()
            settings.save()
            return settings
        try:
            raw = orjson.loads(path.read_bytes())
        except orjson.JSONDecodeError:
            return cls()
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in known}
        return cls(**filtered)

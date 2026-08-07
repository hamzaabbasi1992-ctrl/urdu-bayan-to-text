"""Settings dialog: every configurable Whisper parameter, split into a Basic
tab (what most users need) and an Advanced tab (full parameter control).

Task is intentionally not exposed here - it stays fixed at "transcribe" so
the app can never be pointed at Whisper's translate mode.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.ai_providers import PROVIDER_DISPLAY_NAMES, PROVIDERS
from app.core.config import Settings
from app.core.hardware import cuda_available
from app.core.model_registry import SUPPORTED_MODELS
from app.core.presets import BALANCED, BEST, PRESET_DISPLAY_NAMES, preset_values, recommend_preset

_COMPUTE_TYPES = ["int8", "int8_float16", "int16", "float16", "float32"]


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(480)
        self.resize(480, 640)  # tall enough for most fields, but never taller than most laptop screens

        tabs = QTabWidget()
        tabs.addTab(self._scrollable(self._build_basic_tab(settings)), "Basic")
        tabs.addTab(self._scrollable(self._build_advanced_tab(settings)), "Advanced")

        # Connected only after both tabs exist (patience/compute-type widgets
        # live on the Advanced tab) - and only now, so the initial values
        # loaded from `settings` are shown as-is, not silently snapped to
        # the preset's canonical values the moment the dialog opens.
        self._preset_box.currentIndexChanged.connect(self._on_preset_or_device_changed)
        self._device_box.currentIndexChanged.connect(self._on_preset_or_device_changed)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        layout.addWidget(buttons)

    # --- Basic tab -----------------------------------------------------------
    def _build_basic_tab(self, settings: Settings) -> QWidget:
        self._preset_box = QComboBox()
        for name in (BALANCED, BEST):
            self._preset_box.addItem(PRESET_DISPLAY_NAMES[name], name)
        preset_index = self._preset_box.findData(settings.quality_preset)
        self._preset_box.setCurrentIndex(preset_index if preset_index >= 0 else 0)

        self._device_box = QComboBox()
        self._device_box.addItem("Auto-detect", "auto")
        self._device_box.addItem("CPU", "cpu")
        self._device_box.addItem("GPU (NVIDIA/CUDA)", "cuda")
        if not cuda_available():
            gpu_index = self._device_box.findData("cuda")
            self._device_box.model().item(gpu_index).setEnabled(False)
            self._device_box.setItemData(
                gpu_index, "No CUDA GPU detected on this machine.", Qt.ItemDataRole.ToolTipRole
            )
        device_index = self._device_box.findData(settings.device)
        self._device_box.setCurrentIndex(device_index if device_index >= 0 else 0)

        recommended_name, recommended_reason = recommend_preset()
        preset_hint = QLabel(
            f"Recommended for this machine: {PRESET_DISPLAY_NAMES[recommended_name]} — {recommended_reason}"
        )
        preset_hint.setWordWrap(True)

        self._model_box = QComboBox()
        self._model_box.setEditable(True)  # allows typing any Hugging Face model id
        self._model_box.addItems(list(SUPPORTED_MODELS))
        self._model_box.setCurrentText(settings.model_name)

        self._output_edit = QLineEdit(settings.output_folder)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_output_folder)
        output_row = QHBoxLayout()
        output_row.addWidget(self._output_edit, 1)
        output_row.addWidget(browse_btn)

        self._language_edit = QLineEdit(settings.language)

        self._vad_check = QCheckBox("Enable voice activity detection (VAD)")
        self._vad_check.setChecked(settings.vad_filter)

        self._preprocess_check = QCheckBox("Preprocess audio (loudness normalization + high-pass filter)")
        self._preprocess_check.setChecked(settings.enable_audio_preprocessing)
        self._preprocess_check.setToolTip(
            "Experimental - off by default. May help with quiet/uneven recordings, but hasn't been\n"
            "measured against a reference transcript for your specific audio. Try it and compare."
        )

        self._beam_spin = QSpinBox()
        self._beam_spin.setRange(1, 20)
        self._beam_spin.setValue(settings.beam_size)

        self._best_of_spin = QSpinBox()
        self._best_of_spin.setRange(1, 20)
        self._best_of_spin.setValue(settings.best_of)

        self._temperature_spin = QDoubleSpinBox()
        self._temperature_spin.setRange(0.0, 1.0)
        self._temperature_spin.setSingleStep(0.1)
        self._temperature_spin.setValue(settings.temperature)

        self._threads_spin = QSpinBox()
        self._threads_spin.setRange(1, 64)
        self._threads_spin.setValue(settings.threads)

        self._compute_type_box = QComboBox()
        self._compute_type_box.addItems(_COMPUTE_TYPES)
        self._compute_type_box.setCurrentText(settings.compute_type)

        form = QFormLayout()
        form.addRow("Quality preset", self._preset_box)
        form.addRow(preset_hint)
        form.addRow("Processing device", self._device_box)
        form.addRow("Model (or a Hugging Face model id)", self._model_box)
        form.addRow("Output folder", output_row)
        form.addRow("Language", self._language_edit)
        form.addRow(self._vad_check)
        form.addRow(self._preprocess_check)
        form.addRow("Beam size", self._beam_spin)
        form.addRow("Best of", self._best_of_spin)
        form.addRow("Temperature", self._temperature_spin)
        form.addRow("CPU threads", self._threads_spin)
        form.addRow("Compute type", self._compute_type_box)

        widget = QWidget()
        widget.setLayout(form)
        return widget

    # --- Advanced tab --------------------------------------------------------
    def _build_advanced_tab(self, settings: Settings) -> QWidget:
        self._condition_check = QCheckBox("Condition on previous text")
        self._condition_check.setChecked(settings.condition_on_previous_text)

        self._word_ts_check = QCheckBox("Word-level timestamps")
        self._word_ts_check.setChecked(settings.word_timestamps)

        self._patience_spin = QDoubleSpinBox()
        self._patience_spin.setRange(0.1, 10.0)
        self._patience_spin.setSingleStep(0.1)
        self._patience_spin.setValue(settings.patience)

        self._length_penalty_spin = QDoubleSpinBox()
        self._length_penalty_spin.setRange(0.1, 5.0)
        self._length_penalty_spin.setSingleStep(0.1)
        self._length_penalty_spin.setValue(settings.length_penalty)

        self._no_speech_spin = QDoubleSpinBox()
        self._no_speech_spin.setRange(0.0, 1.0)
        self._no_speech_spin.setSingleStep(0.05)
        self._no_speech_spin.setValue(settings.no_speech_threshold)

        self._compression_ratio_spin = QDoubleSpinBox()
        self._compression_ratio_spin.setRange(0.5, 10.0)
        self._compression_ratio_spin.setSingleStep(0.1)
        self._compression_ratio_spin.setValue(settings.compression_ratio_threshold)

        self._log_prob_spin = QDoubleSpinBox()
        self._log_prob_spin.setRange(-10.0, 0.0)
        self._log_prob_spin.setSingleStep(0.1)
        self._log_prob_spin.setValue(settings.log_prob_threshold)

        self._hallucination_spin = QDoubleSpinBox()
        self._hallucination_spin.setRange(0.0, 30.0)
        self._hallucination_spin.setSingleStep(0.5)
        self._hallucination_spin.setValue(settings.hallucination_silence_threshold)
        self._hallucination_spin.setToolTip("0 = disabled")

        self._no_repeat_ngram_spin = QSpinBox()
        self._no_repeat_ngram_spin.setRange(0, 20)
        self._no_repeat_ngram_spin.setValue(settings.no_repeat_ngram_size)
        self._no_repeat_ngram_spin.setToolTip(
            "0 = disabled. Blocks a repeated phrase loop of this many tokens or longer.\n"
            "Leave at 0 unless you're seeing stuck repetition - a low value can also\n"
            "suppress genuine repetition (e.g. dhikr like \"سبحان اللہ سبحان اللہ\")."
        )

        self._repetition_penalty_spin = QDoubleSpinBox()
        self._repetition_penalty_spin.setRange(1.0, 2.0)
        self._repetition_penalty_spin.setSingleStep(0.05)
        self._repetition_penalty_spin.setValue(settings.repetition_penalty)
        self._repetition_penalty_spin.setToolTip(
            "1.0 = disabled. Higher values discourage repeated words generally - same\n"
            "genuine-repetition caveat as the setting above."
        )

        self._initial_prompt_edit = QPlainTextEdit(settings.initial_prompt)
        self._initial_prompt_edit.setPlaceholderText("Optional free-text hint for the model (not shown in output).")
        self._initial_prompt_edit.setFixedHeight(50)

        self._islamic_terms_edit = QPlainTextEdit(settings.islamic_terms)
        self._islamic_terms_edit.setFixedHeight(70)
        terms_note = QLabel(
            "Recognition hints only (fed into Whisper's initial prompt) - never rewrites the transcript."
        )
        terms_note.setWordWrap(True)

        self._custom_dictionary_edit = QPlainTextEdit(settings.custom_dictionary)
        self._custom_dictionary_edit.setFixedHeight(70)
        self._custom_dictionary_edit.setPlaceholderText(
            "Names, places, book titles that come up often in your own recordings…"
        )
        custom_dictionary_note = QLabel(
            "Your own recurring words - fed into Whisper's `hotwords` parameter, a more direct "
            "match-bias than the Islamic terms hint above. Never rewrites the transcript."
        )
        custom_dictionary_note.setWordWrap(True)

        self._dictionary_check_check = QCheckBox("Flag words not in the Urdu dictionary (experimental)")
        self._dictionary_check_check.setChecked(settings.enable_dictionary_check)
        self._dictionary_check_check.setToolTip(
            "Off by default. A fixed ~150,000-word dictionary WILL miss real proper nouns, rare, and\n"
            "regional words - those will often get flagged even though they're correct. Words already\n"
            "in the Islamic terms/Custom dictionary boxes above are never flagged. Purely advisory -\n"
            "never rewrites the transcript."
        )

        self._quran_check_check = QCheckBox("Flag likely-misquoted Quranic verses (experimental)")
        self._quran_check_check.setChecked(settings.enable_quran_check)
        self._quran_check_check.setToolTip(
            "Off by default. Fuzzy-matches a line against the actual Quran text (6236 verses) to "
            "catch a misrecognized word inside an otherwise-correct ayat - more targeted than the "
            "dictionary check above, since the Quran's text is fixed and known. Still advisory only -\n"
            "never rewrites the transcript, and won't catch every short verse or a quote split across\n"
            "two lines."
        )

        self._vad_threshold_spin = QDoubleSpinBox()
        self._vad_threshold_spin.setRange(0.0, 1.0)
        self._vad_threshold_spin.setSingleStep(0.05)
        self._vad_threshold_spin.setValue(settings.vad_threshold)
        self._vad_threshold_spin.setToolTip("Higher = stricter about what counts as speech (may drop soft/quiet speech).")

        self._vad_min_silence_spin = QSpinBox()
        self._vad_min_silence_spin.setRange(0, 10000)
        self._vad_min_silence_spin.setSingleStep(100)
        self._vad_min_silence_spin.setValue(settings.vad_min_silence_duration_ms)
        self._vad_min_silence_spin.setToolTip("How long a pause must be before it's treated as a break between segments.")

        self._vad_speech_pad_spin = QSpinBox()
        self._vad_speech_pad_spin.setRange(0, 5000)
        self._vad_speech_pad_spin.setSingleStep(50)
        self._vad_speech_pad_spin.setValue(settings.vad_speech_pad_ms)
        self._vad_speech_pad_spin.setToolTip("Padding added around detected speech, so words at the edges aren't clipped.")

        self._vad_max_speech_spin = QDoubleSpinBox()
        self._vad_max_speech_spin.setRange(0.0, 600.0)
        self._vad_max_speech_spin.setSingleStep(5.0)
        self._vad_max_speech_spin.setValue(settings.vad_max_speech_duration_s)
        self._vad_max_speech_spin.setToolTip("0 = unlimited. Caps how long one continuous speech chunk can run before a forced split.")

        vad_note = QLabel("VAD (voice activity detection) fine-tuning - left at faster-whisper's own defaults unless you change them.")
        vad_note.setWordWrap(True)

        self._ai_provider_box = QComboBox()
        for provider in PROVIDERS:
            self._ai_provider_box.addItem(PROVIDER_DISPLAY_NAMES[provider], userData=provider)
        provider_index = self._ai_provider_box.findData(settings.ai_provider)
        self._ai_provider_box.setCurrentIndex(provider_index if provider_index >= 0 else 0)
        ai_provider_note = QLabel(
            "Which provider the \"Ask AI\" panel and \"AI Review Transcript\" use. Ollama runs "
            "locally and free - no account, key, or internet needed, just the Ollama app "
            "(ollama.com) installed with a model pulled. The other three are cloud providers: "
            "using one sends transcript text to that provider's servers, and each keeps its own "
            "key below so you can switch without re-entering one."
        )
        ai_provider_note.setWordWrap(True)

        self._ollama_model_edit = QLineEdit(settings.ollama_model)
        self._ollama_model_edit.setPlaceholderText("qwen2.5:7b-instruct - the model name as shown by `ollama list`")

        self._anthropic_key_edit = QLineEdit(settings.anthropic_api_key)
        self._anthropic_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._anthropic_key_edit.setPlaceholderText("sk-ant-… - get one at console.anthropic.com")

        self._openai_key_edit = QLineEdit(settings.openai_api_key)
        self._openai_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._openai_key_edit.setPlaceholderText("sk-… - get one at platform.openai.com")

        self._google_key_edit = QLineEdit(settings.google_api_key)
        self._google_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._google_key_edit.setPlaceholderText("AIza… - get one at aistudio.google.com (has a free tier)")

        form = QFormLayout()
        form.addRow(self._condition_check)
        form.addRow(self._word_ts_check)
        form.addRow("Patience", self._patience_spin)
        form.addRow("Length penalty", self._length_penalty_spin)
        form.addRow("No speech threshold", self._no_speech_spin)
        form.addRow("Compression ratio threshold", self._compression_ratio_spin)
        form.addRow("Log probability threshold", self._log_prob_spin)
        form.addRow("Hallucination silence threshold (s)", self._hallucination_spin)
        form.addRow("No-repeat n-gram size", self._no_repeat_ngram_spin)
        form.addRow("Repetition penalty", self._repetition_penalty_spin)
        form.addRow("Initial prompt", self._initial_prompt_edit)
        form.addRow("Islamic terms dictionary", self._islamic_terms_edit)
        form.addRow(terms_note)
        form.addRow("Custom dictionary", self._custom_dictionary_edit)
        form.addRow(custom_dictionary_note)
        form.addRow(self._dictionary_check_check)
        form.addRow(self._quran_check_check)
        form.addRow(vad_note)
        form.addRow("VAD speech threshold", self._vad_threshold_spin)
        form.addRow("VAD min silence (ms)", self._vad_min_silence_spin)
        form.addRow("VAD speech padding (ms)", self._vad_speech_pad_spin)
        form.addRow("VAD max chunk length (s)", self._vad_max_speech_spin)
        form.addRow("AI provider", self._ai_provider_box)
        form.addRow(ai_provider_note)
        form.addRow("Ollama model", self._ollama_model_edit)
        form.addRow("Anthropic API key", self._anthropic_key_edit)
        form.addRow("OpenAI API key", self._openai_key_edit)
        form.addRow("Google AI API key", self._google_key_edit)

        widget = QWidget()
        widget.setLayout(form)
        return widget

    @staticmethod
    def _scrollable(widget: QWidget) -> QScrollArea:
        """Wrap a tab's content so it's usable on shorter laptop screens -
        the Advanced tab alone has well over a dozen fields, which doesn't
        reliably fit a fixed-height dialog without this.
        """
        area = QScrollArea()
        area.setWidget(widget)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        return area

    def _resolve_device_for_preset(self) -> str:
        device_choice = self._device_box.currentData()
        if device_choice != "auto":
            return device_choice
        return "cuda" if cuda_available() else "cpu"

    def _on_preset_or_device_changed(self) -> None:
        preset_name = self._preset_box.currentData()
        device = self._resolve_device_for_preset()
        patience, compute_type = preset_values(preset_name, device)
        self._patience_spin.setValue(patience)
        self._compute_type_box.setCurrentText(compute_type)

    def _browse_output_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select output folder", self._output_edit.text())
        if folder:
            self._output_edit.setText(folder)

    def apply_to(self, settings: Settings) -> None:
        settings.quality_preset = self._preset_box.currentData()
        settings.device = self._device_box.currentData()
        settings.model_name = self._model_box.currentText().strip()
        settings.output_folder = self._output_edit.text()
        settings.language = self._language_edit.text().strip() or "ur"
        settings.vad_filter = self._vad_check.isChecked()
        settings.enable_audio_preprocessing = self._preprocess_check.isChecked()
        settings.beam_size = self._beam_spin.value()
        settings.best_of = self._best_of_spin.value()
        settings.temperature = self._temperature_spin.value()
        settings.threads = self._threads_spin.value()
        settings.compute_type = self._compute_type_box.currentText()

        settings.condition_on_previous_text = self._condition_check.isChecked()
        settings.word_timestamps = self._word_ts_check.isChecked()
        settings.patience = self._patience_spin.value()
        settings.length_penalty = self._length_penalty_spin.value()
        settings.no_speech_threshold = self._no_speech_spin.value()
        settings.compression_ratio_threshold = self._compression_ratio_spin.value()
        settings.log_prob_threshold = self._log_prob_spin.value()
        settings.hallucination_silence_threshold = self._hallucination_spin.value()
        settings.no_repeat_ngram_size = self._no_repeat_ngram_spin.value()
        settings.repetition_penalty = self._repetition_penalty_spin.value()
        settings.initial_prompt = self._initial_prompt_edit.toPlainText().strip()
        settings.islamic_terms = self._islamic_terms_edit.toPlainText().strip()
        settings.custom_dictionary = self._custom_dictionary_edit.toPlainText().strip()
        settings.enable_dictionary_check = self._dictionary_check_check.isChecked()
        settings.enable_quran_check = self._quran_check_check.isChecked()
        settings.vad_threshold = self._vad_threshold_spin.value()
        settings.vad_min_silence_duration_ms = self._vad_min_silence_spin.value()
        settings.vad_speech_pad_ms = self._vad_speech_pad_spin.value()
        settings.vad_max_speech_duration_s = self._vad_max_speech_spin.value()
        settings.ai_provider = self._ai_provider_box.currentData()
        settings.ollama_model = self._ollama_model_edit.text().strip()
        settings.anthropic_api_key = self._anthropic_key_edit.text().strip()
        settings.openai_api_key = self._openai_key_edit.text().strip()
        settings.google_api_key = self._google_key_edit.text().strip()

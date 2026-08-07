"""SettingsDialog had zero dedicated tests despite being the app's largest
widget (30+ fields across two tabs) - found during a full-app audit. This
covers construction (both tabs build without crashing) and apply_to()'s
round-trip for the fields most likely to regress silently: the AI provider
picker and its three per-provider API keys, added this session.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import pytest
from PySide6.QtWidgets import QApplication

from app.core.ai_providers import PROVIDERS
from app.core.config import Settings
from app.gui.widgets.settings_dialog import SettingsDialog


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


def test_dialog_builds_from_defaults(qapp):
    dialog = SettingsDialog(Settings())
    assert dialog._ai_provider_box.count() == len(PROVIDERS)
    dialog.deleteLater()


def test_dialog_preselects_saved_provider_and_keys(qapp):
    settings = Settings(ai_provider="google", anthropic_api_key="sk-ant-x", google_api_key="AIza-y")
    dialog = SettingsDialog(settings)

    assert dialog._ai_provider_box.currentData() == "google"
    assert dialog._anthropic_key_edit.text() == "sk-ant-x"
    assert dialog._google_key_edit.text() == "AIza-y"
    assert dialog._openai_key_edit.text() == ""
    dialog.deleteLater()


def test_dialog_preselects_saved_ollama_model(qapp):
    settings = Settings(ai_provider="ollama", ollama_model="llama3.1:8b")
    dialog = SettingsDialog(settings)

    assert dialog._ai_provider_box.currentData() == "ollama"
    assert dialog._ollama_model_edit.text() == "llama3.1:8b"
    dialog.deleteLater()


def test_dialog_falls_back_to_first_provider_for_unknown_saved_value(qapp):
    """A future removed/renamed provider left over in an old config.json
    shouldn't crash the dialog or leave the combo box on -1 (no selection)."""
    settings = Settings(ai_provider="not-a-real-provider")
    dialog = SettingsDialog(settings)

    assert dialog._ai_provider_box.currentIndex() == 0
    dialog.deleteLater()


def test_apply_to_writes_provider_and_keys_back(qapp):
    settings = Settings()
    dialog = SettingsDialog(settings)

    google_index = dialog._ai_provider_box.findData("google")
    dialog._ai_provider_box.setCurrentIndex(google_index)
    dialog._anthropic_key_edit.setText("  sk-ant-changed  ")
    dialog._openai_key_edit.setText("sk-openai-changed")
    dialog._google_key_edit.setText("AIza-changed")

    dialog.apply_to(settings)

    assert settings.ai_provider == "google"
    assert settings.anthropic_api_key == "sk-ant-changed"  # stripped, like every other text field
    assert settings.openai_api_key == "sk-openai-changed"
    assert settings.google_api_key == "AIza-changed"
    dialog.deleteLater()


def test_apply_to_writes_ollama_model_back(qapp):
    settings = Settings()
    dialog = SettingsDialog(settings)

    dialog._ollama_model_edit.setText("  qwen2.5:14b  ")
    dialog.apply_to(settings)

    assert settings.ollama_model == "qwen2.5:14b"


def test_apply_to_round_trips_core_basic_and_advanced_fields(qapp):
    """A lighter-weight sanity net for the rest of the dialog: change one
    field per tab and confirm apply_to() actually reaches Settings, rather
    than asserting all 30+ fields individually."""
    settings = Settings()
    dialog = SettingsDialog(settings)

    dialog._language_edit.setText("ar")
    dialog._beam_spin.setValue(3)
    dialog._quran_check_check.setChecked(True)
    dialog._initial_prompt_edit.setPlainText("  a hint  ")

    dialog.apply_to(settings)

    assert settings.language == "ar"
    assert settings.beam_size == 3
    assert settings.enable_quran_check is True
    assert settings.initial_prompt == "a hint"
    dialog.deleteLater()

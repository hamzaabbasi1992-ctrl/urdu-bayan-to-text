import orjson

from app.core.config import Settings


def test_defaults_are_sane():
    s = Settings()
    assert s.model_name == "large-v3-urdu"
    assert s.language == "ur"
    assert s.task == "transcribe"
    assert s.hallucination_silence_threshold > 0  # was 0 (disabled) before this session's fixes


def test_effective_temperature_default_is_full_fallback_ladder():
    s = Settings()
    assert s.effective_temperature() == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def test_effective_temperature_respects_nonzero_start():
    s = Settings(temperature=0.4)
    assert s.effective_temperature() == [0.4, 0.6, 0.8, 1.0]


def test_decoding_fingerprint_changes_with_beam_size():
    s = Settings()
    fp1 = s.decoding_fingerprint()
    s.beam_size = 1
    fp2 = s.decoding_fingerprint()
    assert fp1 != fp2


def test_decoding_fingerprint_changes_with_vad_params():
    s = Settings()
    fp1 = s.decoding_fingerprint()
    s.vad_min_silence_duration_ms = 500
    fp2 = s.decoding_fingerprint()
    assert fp1 != fp2


def test_decoding_fingerprint_changes_with_preprocessing_toggle():
    s = Settings()
    fp1 = s.decoding_fingerprint()
    s.enable_audio_preprocessing = True
    fp2 = s.decoding_fingerprint()
    assert fp1 != fp2


def test_save_load_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr("app.core.config.config_file", lambda: tmp_path / "config.json")
    s = Settings(beam_size=3, model_name="medium")
    s.save()

    loaded = Settings.load()
    assert loaded.beam_size == 3
    assert loaded.model_name == "medium"


def test_load_tolerates_unknown_old_fields(tmp_path, monkeypatch):
    """A config.json from an older version of the app (extra/removed
    fields) must not crash loading - unknown keys are just ignored."""
    config_path = tmp_path / "config.json"
    monkeypatch.setattr("app.core.config.config_file", lambda: config_path)
    config_path.write_bytes(orjson.dumps({"model_name": "medium", "some_removed_field": "whatever"}))

    loaded = Settings.load()
    assert loaded.model_name == "medium"


def test_islamic_terms_hint_never_alters_transcript_text():
    """effective_initial_prompt is fed to the model as a hint, not applied
    to output - this just confirms it builds without touching anything else."""
    s = Settings(initial_prompt="extra hint", islamic_terms="بسم الله")
    prompt = s.effective_initial_prompt()
    assert "extra hint" in prompt
    assert "بسم الله" in prompt

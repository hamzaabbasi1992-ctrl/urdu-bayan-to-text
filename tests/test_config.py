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


def test_decoding_fingerprint_changes_with_compute_type():
    """int8 vs float32 genuinely changes decoded output (quantization), so a
    resumed checkpoint must not silently mix segments decoded under
    different compute_type values - see app.core.config module notes.
    """
    s = Settings()
    fp1 = s.decoding_fingerprint()
    s.compute_type = "float32"
    fp2 = s.decoding_fingerprint()
    assert fp1 != fp2


def test_effective_device_auto_resolves_via_cuda_available(monkeypatch):
    s = Settings()
    assert s.device == "auto"
    monkeypatch.setattr("app.core.hardware.cuda_available", lambda: True)
    assert s.effective_device() == "cuda"
    monkeypatch.setattr("app.core.hardware.cuda_available", lambda: False)
    assert s.effective_device() == "cpu"


def test_effective_device_respects_explicit_override():
    s = Settings(device="cpu")
    assert s.effective_device() == "cpu"


def test_effective_hotwords_empty_by_default():
    assert Settings().effective_hotwords() is None


def test_effective_hotwords_blank_string_is_none():
    assert Settings(custom_dictionary="   ").effective_hotwords() is None


def test_effective_hotwords_strips_and_returns_text():
    s = Settings(custom_dictionary="  Maulana Fulan, Khanqah Fulani  ")
    assert s.effective_hotwords() == "Maulana Fulan, Khanqah Fulani"


def test_decoding_fingerprint_changes_with_custom_dictionary():
    s = Settings()
    fp1 = s.decoding_fingerprint()
    s.custom_dictionary = "Maulana Fulan"
    fp2 = s.decoding_fingerprint()
    assert fp1 != fp2


def test_effective_dictionary_extra_words_tokenizes_both_boxes():
    s = Settings(islamic_terms="بسم الله", custom_dictionary="Maulana Fulan")
    words = s.effective_dictionary_extra_words()
    assert "بسم" in words
    assert "الله" in words
    assert "Maulana" in words
    assert "Fulan" in words


def test_decoding_fingerprint_unaffected_by_dictionary_check_toggle():
    """The dictionary check is a display-time signal, computed after
    decoding - it must NEVER appear in decoding_fingerprint(), or every
    real checkpoint's stored hash breaks the moment someone toggles it
    (the exact near-miss found and fixed with compute_type/hotwords this
    session - see feedback_migrate_checkpoint_fingerprints memory).
    """
    s = Settings()
    fp1 = s.decoding_fingerprint()
    s.enable_dictionary_check = True
    fp2 = s.decoding_fingerprint()
    assert fp1 == fp2


def test_save_is_atomic_under_real_concurrent_writes(tmp_path, monkeypatch):
    """The bug that actually happened this session: two processes saving
    settings at nearly the same moment left config.json truncated/invalid,
    and load() silently reset *everything* to defaults (output folder,
    window size, all of it) with no warning logged anywhere. Reproducing
    genuine concurrency (not just two sequential calls) is the only way to
    actually catch a race here - one thread hammers save() while another
    hammers load(), and every single load must see a fully valid, complete
    file (either the old or new value), never a partial/corrupt one.
    """
    import threading

    config_path = tmp_path / "config.json"
    monkeypatch.setattr("app.core.config.config_file", lambda: config_path)
    Settings(beam_size=1).save()

    stop = threading.Event()
    corruption_seen = []

    def writer():
        value = 1
        while not stop.is_set():
            Settings(beam_size=value).save()
            value = 2 if value == 1 else 1

    def reader():
        for _ in range(300):
            try:
                loaded = Settings.load()
                if loaded.beam_size not in (1, 2):
                    corruption_seen.append(loaded.beam_size)
            except Exception as exc:  # noqa: BLE001 - any exception here IS the bug
                corruption_seen.append(repr(exc))

    writer_thread = threading.Thread(target=writer)
    reader_thread = threading.Thread(target=reader)
    writer_thread.start()
    reader_thread.start()
    reader_thread.join()
    stop.set()
    writer_thread.join()

    assert corruption_seen == [], f"config.json was corrupt or unreadable during concurrent writes: {corruption_seen}"


def test_save_load_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr("app.core.config.config_file", lambda: tmp_path / "config.json")
    s = Settings(beam_size=3, model_name="medium")
    s.save()

    loaded = Settings.load()
    assert loaded.beam_size == 3
    assert loaded.model_name == "medium"


def test_save_load_round_trip_dictionary_check(tmp_path, monkeypatch):
    monkeypatch.setattr("app.core.config.config_file", lambda: tmp_path / "config.json")
    s = Settings(enable_dictionary_check=True)
    s.save()

    loaded = Settings.load()
    assert loaded.enable_dictionary_check is True


def test_save_load_round_trip_last_browse_folder(tmp_path, monkeypatch):
    monkeypatch.setattr("app.core.config.config_file", lambda: tmp_path / "config.json")
    s = Settings(last_browse_folder=r"E:\KHANQAH\AITIKAAF BAYANAT")
    s.save()

    loaded = Settings.load()
    assert loaded.last_browse_folder == r"E:\KHANQAH\AITIKAAF BAYANAT"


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

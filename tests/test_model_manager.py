"""ModelManager's own caching/device-plumbing logic is what's under test here,
not real model loading (a multi-GB download/decode) - so WhisperModel
construction itself is mocked, the one genuinely heavy/external boundary,
matching this repo's FakeEngine convention in test_job_queue.py. Everything
else (the manager, the cache key, the lock) is real.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from app.core.model_manager import ModelManager


def test_get_model_reuses_cached_instance_for_identical_key():
    with patch("app.core.model_manager.WhisperModel") as mock_whisper:
        manager = ModelManager()
        first = manager.get_model("large-v3-urdu", "int8", 4, device="cpu")
        second = manager.get_model("large-v3-urdu", "int8", 4, device="cpu")
        assert first is second
        assert mock_whisper.call_count == 1


def test_get_model_reloads_when_device_changes():
    """The real bug this guards against: a preset switching device (cpu <->
    cuda) without a code change here would silently keep serving a model
    loaded on the old device.
    """
    with patch("app.core.model_manager.WhisperModel") as mock_whisper:
        manager = ModelManager()
        manager.get_model("large-v3-urdu", "int8", 4, device="cpu")
        manager.get_model("large-v3-urdu", "float16", 4, device="cuda")
        assert mock_whisper.call_count == 2
        second_call_kwargs = mock_whisper.call_args.kwargs
        assert second_call_kwargs["device"] == "cuda"
        assert second_call_kwargs["compute_type"] == "float16"


def test_get_model_reloads_when_compute_type_changes():
    with patch("app.core.model_manager.WhisperModel") as mock_whisper:
        manager = ModelManager()
        manager.get_model("large-v3-urdu", "int8", 4, device="cpu")
        manager.get_model("large-v3-urdu", "float32", 4, device="cpu")
        assert mock_whisper.call_count == 2


def test_get_model_defaults_to_cpu_device():
    with patch("app.core.model_manager.WhisperModel") as mock_whisper:
        manager = ModelManager()
        manager.get_model("large-v3-urdu", "int8", 4)
        assert mock_whisper.call_args.kwargs["device"] == "cpu"


def test_get_model_converts_at_the_requested_compute_type(tmp_path):
    """large-v3-urdu-full (see model_registry.py) resolves to an unconverted
    transformers repo, so the direct WhisperModel load always fails and the
    on-the-fly conversion fallback runs - and it must convert at the caller's
    own compute_type, not a hardcoded quantization, or a GPU/Best run would
    silently get a lower-precision model than it asked for.
    """
    fake_upstream_tokenizer = tmp_path / "fake_upstream_tokenizer.json"
    fake_upstream_tokenizer.write_text("{}")

    with (
        patch("app.core.model_manager.WhisperModel", side_effect=[RuntimeError("not CT2"), "loaded-model"]) as mock_whisper,
        patch("app.core.model_manager.model_cache_dir", return_value=tmp_path),
        patch("ctranslate2.converters.TransformersConverter") as mock_converter_cls,
        patch("huggingface_hub.hf_hub_download", return_value=str(fake_upstream_tokenizer)) as mock_hf_download,
    ):
        manager = ModelManager()
        result = manager.get_model("large-v3-urdu-full", "float16", 4, device="cuda")

        assert result == "loaded-model"
        mock_converter_cls.assert_called_once_with(
            "kingabzpro/whisper-large-v3-urdu",
            copy_files=["preprocessor_config.json", "tokenizer_config.json"],
        )
        convert_call = mock_converter_cls.return_value.convert
        convert_call.assert_called_once()
        output_dir = convert_call.call_args.args[0]
        assert output_dir.endswith("kingabzpro__whisper-large-v3-urdu-ct2-float16")
        assert convert_call.call_args.kwargs["quantization"] == "float16"

        # The source repo has no tokenizer.json of its own (converter.convert()
        # is mocked above so it never materializes one) - ModelManager must
        # fall back to fetching openai/whisper-large-v3's tokenizer rather
        # than leaving faster_whisper to default to whisper-tiny's incompatible
        # one (see the code comment: confirmed by direct reproduction to
        # decode as fluent English/garbled Latin instead of Urdu).
        mock_hf_download.assert_called_once_with("openai/whisper-large-v3", "tokenizer.json")
        assert (Path(output_dir) / "tokenizer.json").read_text() == "{}"

        second_load_kwargs = mock_whisper.call_args.kwargs
        assert second_load_kwargs["compute_type"] == "float16"
        assert second_load_kwargs["device"] == "cuda"


def test_get_model_conversion_reuses_existing_output_dir(tmp_path):
    cached = tmp_path / "kingabzpro__whisper-large-v3-urdu-ct2-float16"
    cached.mkdir()
    (cached / "model.bin").write_text("already converted")

    with (
        patch("app.core.model_manager.WhisperModel", side_effect=[RuntimeError("not CT2"), "loaded-model"]),
        patch("app.core.model_manager.model_cache_dir", return_value=tmp_path),
        patch("ctranslate2.converters.TransformersConverter") as mock_converter_cls,
    ):
        manager = ModelManager()
        manager.get_model("large-v3-urdu-full", "float16", 4, device="cuda")

        mock_converter_cls.assert_not_called()

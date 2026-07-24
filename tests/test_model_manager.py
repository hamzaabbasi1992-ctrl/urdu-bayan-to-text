"""ModelManager's own caching/device-plumbing logic is what's under test here,
not real model loading (a multi-GB download/decode) - so WhisperModel
construction itself is mocked, the one genuinely heavy/external boundary,
matching this repo's FakeEngine convention in test_job_queue.py. Everything
else (the manager, the cache key, the lock) is real.
"""

from __future__ import annotations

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

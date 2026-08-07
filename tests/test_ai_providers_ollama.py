"""app.core.ai_providers.ollama_provider - no real network calls: httpx.post
is monkeypatched, same "fake the transport, not the assertion" spirit as the
other provider test files. Unlike the cloud providers, there's no SDK client
object here (just a plain HTTP call to a local Ollama server), so the fakes
are a bit more minimal.
"""

from __future__ import annotations

import httpx
import pytest

from app.core.ai_providers import ProviderError
from app.core.ai_providers import ollama_provider


class _FakeResponse:
    def __init__(self, status_code: int = 200, json_body: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._json_body = json_body or {}
        self.text = text

    def json(self):
        return self._json_body


def _install_fake_post(monkeypatch, response=None, exception=None):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        if exception is not None:
            raise exception
        return response

    monkeypatch.setattr(ollama_provider.httpx, "post", fake_post)
    return captured


def test_empty_model_name_falls_back_to_default(monkeypatch):
    captured = _install_fake_post(
        monkeypatch, response=_FakeResponse(json_body={"message": {"content": "درست لفظ"}})
    )

    ollama_provider.request_text("", "system", "user", max_tokens=1024)

    assert captured["json"]["model"] == ollama_provider._DEFAULT_MODEL


def test_successful_response_returns_stripped_text(monkeypatch):
    _install_fake_post(monkeypatch, response=_FakeResponse(json_body={"message": {"content": "  درست لفظ  "}}))

    result = ollama_provider.request_text("qwen2.5:7b-instruct", "system", "user", max_tokens=1024)

    assert result == "درست لفظ"


def test_request_includes_model_and_messages(monkeypatch):
    captured = _install_fake_post(monkeypatch, response=_FakeResponse(json_body={"message": {"content": "ok"}}))

    ollama_provider.request_text("my-model", "my system prompt", "my user message", max_tokens=1024)

    body = captured["json"]
    assert body["model"] == "my-model"
    assert body["messages"] == [
        {"role": "system", "content": "my system prompt"},
        {"role": "user", "content": "my user message"},
    ]
    assert body["options"]["num_predict"] == 1024
    assert body["stream"] is False


def test_empty_response_text_raises(monkeypatch):
    _install_fake_post(monkeypatch, response=_FakeResponse(json_body={"message": {"content": ""}}))

    with pytest.raises(ProviderError, match="empty response"):
        ollama_provider.request_text("my-model", "system", "user", max_tokens=1024)


def test_connection_refused_gives_a_friendly_setup_hint(monkeypatch):
    _install_fake_post(monkeypatch, exception=httpx.ConnectError("refused"))

    with pytest.raises(ProviderError, match="Could not reach Ollama"):
        ollama_provider.request_text("my-model", "system", "user", max_tokens=1024)


def test_missing_model_gives_a_pull_hint(monkeypatch):
    _install_fake_post(monkeypatch, response=_FakeResponse(status_code=404, text="model not found"))

    with pytest.raises(ProviderError, match="ollama pull my-model"):
        ollama_provider.request_text("my-model", "system", "user", max_tokens=1024)


def test_generic_error_status_maps_to_friendly_message(monkeypatch):
    _install_fake_post(monkeypatch, response=_FakeResponse(status_code=500, text="internal error"))

    with pytest.raises(ProviderError, match="HTTP 500"):
        ollama_provider.request_text("my-model", "system", "user", max_tokens=1024)


def test_malformed_response_body_raises(monkeypatch):
    _install_fake_post(monkeypatch, response=_FakeResponse(json_body={"unexpected": "shape"}))

    with pytest.raises(ProviderError, match="expected format"):
        ollama_provider.request_text("my-model", "system", "user", max_tokens=1024)

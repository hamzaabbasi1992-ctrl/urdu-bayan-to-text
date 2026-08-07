"""app.core.ai_providers.anthropic_provider - no real network calls:
anthropic.Anthropic is monkeypatched with a fake client so these tests
exercise our own error mapping and request-shaping logic, not Anthropic's
actual service.
"""

from __future__ import annotations

import httpx
import pytest

from app.core.ai_providers import ProviderError
from app.core.ai_providers import anthropic_provider


class _FakeTextBlock:
    def __init__(self, text: str) -> None:
        self.type = "text"
        self.text = text


class _FakeResponse:
    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self.content = [_FakeTextBlock(text)] if text else []
        self.stop_reason = stop_reason


class _FakeMessages:
    def __init__(self, response=None, exception=None) -> None:
        self._response = response
        self._exception = exception
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        if self._exception is not None:
            raise self._exception
        return self._response


class _FakeClient:
    def __init__(self, response=None, exception=None) -> None:
        self.messages = _FakeMessages(response, exception)


def _install_fake_client(monkeypatch, response=None, exception=None):
    captured = {}

    def fake_anthropic(api_key):
        captured["api_key"] = api_key
        client = _FakeClient(response=response, exception=exception)
        captured["client"] = client
        return client

    monkeypatch.setattr(anthropic_provider.anthropic, "Anthropic", fake_anthropic)
    return captured


def _status_error(cls, message: str, status_code: int = 400):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status_code, request=request)
    return cls(message, response=response, body=None)


def test_missing_api_key_raises_without_calling_the_client(monkeypatch):
    captured = _install_fake_client(monkeypatch, response=_FakeResponse("should not be reached"))

    with pytest.raises(ProviderError, match="No Anthropic API key"):
        anthropic_provider.request_text("", "system", "user", max_tokens=1024)

    assert captured == {}  # anthropic.Anthropic() was never constructed


def test_successful_response_returns_stripped_text(monkeypatch):
    _install_fake_client(monkeypatch, response=_FakeResponse("  درست لفظ  "))

    result = anthropic_provider.request_text("sk-ant-fake", "system", "user", max_tokens=1024)

    assert result == "درست لفظ"


def test_request_includes_system_prompt_and_user_message(monkeypatch):
    captured = _install_fake_client(monkeypatch, response=_FakeResponse("درست لفظ"))

    anthropic_provider.request_text("sk-ant-fake", "my system prompt", "my user message", max_tokens=1024)

    kwargs = captured["client"].messages.last_kwargs
    assert kwargs["model"] == "claude-opus-5"
    assert kwargs["system"] == "my system prompt"
    assert kwargs["messages"][0]["content"] == "my user message"
    assert kwargs["max_tokens"] == 1024


def test_refusal_stop_reason_raises(monkeypatch):
    _install_fake_client(monkeypatch, response=_FakeResponse("", stop_reason="refusal"))

    with pytest.raises(ProviderError, match="declined"):
        anthropic_provider.request_text("sk-ant-fake", "system", "user", max_tokens=1024)


def test_empty_response_text_raises(monkeypatch):
    _install_fake_client(monkeypatch, response=_FakeResponse(""))

    with pytest.raises(ProviderError, match="empty response"):
        anthropic_provider.request_text("sk-ant-fake", "system", "user", max_tokens=1024)


def test_authentication_error_maps_to_friendly_message(monkeypatch):
    exc = _status_error(anthropic_provider.anthropic.AuthenticationError, "invalid x-api-key", 401)
    _install_fake_client(monkeypatch, exception=exc)

    with pytest.raises(ProviderError, match="rejected the API key"):
        anthropic_provider.request_text("sk-ant-bad", "system", "user", max_tokens=1024)


def test_rate_limit_error_maps_to_friendly_message(monkeypatch):
    exc = _status_error(anthropic_provider.anthropic.RateLimitError, "rate limited", 429)
    _install_fake_client(monkeypatch, exception=exc)

    with pytest.raises(ProviderError, match="Rate limited"):
        anthropic_provider.request_text("sk-ant-fake", "system", "user", max_tokens=1024)


def test_connection_error_maps_to_friendly_message(monkeypatch):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    exc = anthropic_provider.anthropic.APIConnectionError(message="boom", request=request)
    _install_fake_client(monkeypatch, exception=exc)

    with pytest.raises(ProviderError, match="Could not reach Anthropic"):
        anthropic_provider.request_text("sk-ant-fake", "system", "user", max_tokens=1024)


def test_generic_status_error_maps_to_friendly_message(monkeypatch):
    exc = _status_error(anthropic_provider.anthropic.APIStatusError, "server exploded", 500)
    _install_fake_client(monkeypatch, exception=exc)

    with pytest.raises(ProviderError, match="Anthropic API error"):
        anthropic_provider.request_text("sk-ant-fake", "system", "user", max_tokens=1024)

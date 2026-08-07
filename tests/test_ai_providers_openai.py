"""app.core.ai_providers.openai_provider - no real network calls:
openai.OpenAI is monkeypatched with a fake client, same pattern as
test_ai_providers_anthropic.py.
"""

from __future__ import annotations

import httpx
import pytest

from app.core.ai_providers import ProviderError
from app.core.ai_providers import openai_provider


class _FakeResponse:
    def __init__(self, output_text: str) -> None:
        self.output_text = output_text


class _FakeResponses:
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
        self.responses = _FakeResponses(response, exception)


def _install_fake_client(monkeypatch, response=None, exception=None):
    captured = {}

    def fake_openai(api_key):
        captured["api_key"] = api_key
        client = _FakeClient(response=response, exception=exception)
        captured["client"] = client
        return client

    monkeypatch.setattr(openai_provider.openai, "OpenAI", fake_openai)
    return captured


def _make_status_error(cls, message: str, status_code: int = 400):
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx.Response(status_code, request=request)
    return cls(message=message, response=response, body=None)


def test_missing_api_key_raises_without_calling_the_client(monkeypatch):
    captured = _install_fake_client(monkeypatch, response=_FakeResponse("should not be reached"))

    with pytest.raises(ProviderError, match="No OpenAI API key"):
        openai_provider.request_text("", "system", "user", max_tokens=1024)

    assert captured == {}


def test_successful_response_returns_stripped_text(monkeypatch):
    _install_fake_client(monkeypatch, response=_FakeResponse("  درست لفظ  "))

    result = openai_provider.request_text("sk-fake", "system", "user", max_tokens=1024)

    assert result == "درست لفظ"


def test_request_includes_instructions_and_input(monkeypatch):
    captured = _install_fake_client(monkeypatch, response=_FakeResponse("درست لفظ"))

    openai_provider.request_text("sk-fake", "my system prompt", "my user message", max_tokens=1024)

    kwargs = captured["client"].responses.last_kwargs
    assert kwargs["instructions"] == "my system prompt"
    assert kwargs["input"] == "my user message"
    assert kwargs["max_output_tokens"] == 1024


def test_empty_response_text_raises(monkeypatch):
    _install_fake_client(monkeypatch, response=_FakeResponse(""))

    with pytest.raises(ProviderError, match="empty response"):
        openai_provider.request_text("sk-fake", "system", "user", max_tokens=1024)


def test_authentication_error_maps_to_friendly_message(monkeypatch):
    exc = _make_status_error(openai_provider.openai.AuthenticationError, "invalid api key", 401)
    _install_fake_client(monkeypatch, exception=exc)

    with pytest.raises(ProviderError, match="rejected the API key"):
        openai_provider.request_text("sk-bad", "system", "user", max_tokens=1024)


def test_rate_limit_error_maps_to_friendly_message(monkeypatch):
    exc = _make_status_error(openai_provider.openai.RateLimitError, "rate limited", 429)
    _install_fake_client(monkeypatch, exception=exc)

    with pytest.raises(ProviderError, match="Rate limited"):
        openai_provider.request_text("sk-fake", "system", "user", max_tokens=1024)


def test_connection_error_maps_to_friendly_message(monkeypatch):
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    exc = openai_provider.openai.APIConnectionError(message="boom", request=request)
    _install_fake_client(monkeypatch, exception=exc)

    with pytest.raises(ProviderError, match="Could not reach OpenAI"):
        openai_provider.request_text("sk-fake", "system", "user", max_tokens=1024)


def test_generic_status_error_maps_to_friendly_message(monkeypatch):
    exc = _make_status_error(openai_provider.openai.APIStatusError, "server exploded", 500)
    _install_fake_client(monkeypatch, exception=exc)

    with pytest.raises(ProviderError, match="OpenAI API error"):
        openai_provider.request_text("sk-fake", "system", "user", max_tokens=1024)

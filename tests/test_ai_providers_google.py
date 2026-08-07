"""app.core.ai_providers.google_provider - no real network calls:
google.genai.Client is monkeypatched with a fake client, same pattern as
the other provider test files.
"""

from __future__ import annotations

import httpx
import pytest

from app.core.ai_providers import ProviderError
from app.core.ai_providers import google_provider
from google.genai import errors as genai_errors


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeModels:
    def __init__(self, response=None, exception=None) -> None:
        self._response = response
        self._exception = exception
        self.last_kwargs = None

    def generate_content(self, **kwargs):
        self.last_kwargs = kwargs
        if self._exception is not None:
            raise self._exception
        return self._response


class _FakeClient:
    def __init__(self, response=None, exception=None) -> None:
        self.models = _FakeModels(response, exception)


def _install_fake_client(monkeypatch, response=None, exception=None):
    captured = {}

    def fake_client(api_key):
        captured["api_key"] = api_key
        client = _FakeClient(response=response, exception=exception)
        captured["client"] = client
        return client

    monkeypatch.setattr(google_provider.genai, "Client", fake_client)
    return captured


def _api_error(code: int, message: str):
    return genai_errors.APIError(code, {"error": {"message": message}})


def test_missing_api_key_raises_without_calling_the_client(monkeypatch):
    captured = _install_fake_client(monkeypatch, response=_FakeResponse("should not be reached"))

    with pytest.raises(ProviderError, match="No Google AI API key"):
        google_provider.request_text("", "system", "user", max_tokens=1024)

    assert captured == {}


def test_successful_response_returns_stripped_text(monkeypatch):
    _install_fake_client(monkeypatch, response=_FakeResponse("  درست لفظ  "))

    result = google_provider.request_text("fake-key", "system", "user", max_tokens=1024)

    assert result == "درست لفظ"


def test_request_includes_system_instruction_and_contents(monkeypatch):
    captured = _install_fake_client(monkeypatch, response=_FakeResponse("درست لفظ"))

    google_provider.request_text("fake-key", "my system prompt", "my user message", max_tokens=1024)

    kwargs = captured["client"].models.last_kwargs
    assert kwargs["contents"] == "my user message"
    assert kwargs["config"].system_instruction == "my system prompt"
    assert kwargs["config"].max_output_tokens == 1024


def test_empty_response_text_raises(monkeypatch):
    _install_fake_client(monkeypatch, response=_FakeResponse(""))

    with pytest.raises(ProviderError, match="empty response"):
        google_provider.request_text("fake-key", "system", "user", max_tokens=1024)


def test_authentication_error_maps_to_friendly_message(monkeypatch):
    _install_fake_client(monkeypatch, exception=_api_error(401, "invalid api key"))

    with pytest.raises(ProviderError, match="rejected the API key"):
        google_provider.request_text("bad-key", "system", "user", max_tokens=1024)


def test_forbidden_error_maps_to_friendly_message(monkeypatch):
    _install_fake_client(monkeypatch, exception=_api_error(403, "forbidden"))

    with pytest.raises(ProviderError, match="rejected the API key"):
        google_provider.request_text("bad-key", "system", "user", max_tokens=1024)


def test_rate_limit_error_maps_to_friendly_message(monkeypatch):
    _install_fake_client(monkeypatch, exception=_api_error(429, "quota exceeded"))

    with pytest.raises(ProviderError, match="Rate limited"):
        google_provider.request_text("fake-key", "system", "user", max_tokens=1024)


def test_generic_status_error_maps_to_friendly_message(monkeypatch):
    _install_fake_client(monkeypatch, exception=_api_error(500, "server exploded"))

    with pytest.raises(ProviderError, match="Google AI API error"):
        google_provider.request_text("fake-key", "system", "user", max_tokens=1024)


def test_connection_failure_maps_to_friendly_message(monkeypatch):
    """Unlike anthropic/openai, google-genai never wraps a raw network
    failure in its own exception type - it surfaces as a bare httpx
    exception instead, since APIError only ever wraps an actual HTTP
    response. Without a dedicated catch for this, it used to fall through to
    the worker's generic "Unexpected error" message instead of the same
    friendly wording the other two providers give for a network outage."""
    _install_fake_client(monkeypatch, exception=httpx.ConnectError("connection refused"))

    with pytest.raises(ProviderError, match="Could not reach Google"):
        google_provider.request_text("fake-key", "system", "user", max_tokens=1024)

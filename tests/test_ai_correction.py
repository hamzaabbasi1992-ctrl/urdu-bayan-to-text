"""app.core.ai_correction - no real network calls: anthropic.Anthropic is
monkeypatched with a fake client so these tests exercise our own error
mapping and request-shaping logic, not Anthropic's actual service.
"""

from __future__ import annotations

import httpx
import pytest

from app.core import ai_correction
from app.core.ai_correction import AICorrectionError, request_correction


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

    monkeypatch.setattr(ai_correction.anthropic, "Anthropic", fake_anthropic)
    return captured


def _status_error(cls, message: str, status_code: int = 400):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status_code, request=request)
    return cls(message, response=response, body=None)


def test_missing_api_key_raises_without_calling_the_client(monkeypatch):
    captured = _install_fake_client(monkeypatch, response=_FakeResponse("should not be reached"))

    with pytest.raises(AICorrectionError, match="No Anthropic API key"):
        request_correction("", "غلط لفظ", "fix the spelling")

    assert captured == {}  # anthropic.Anthropic() was never constructed


def test_missing_instruction_raises_without_calling_the_client(monkeypatch):
    captured = _install_fake_client(monkeypatch, response=_FakeResponse("should not be reached"))

    with pytest.raises(AICorrectionError, match="Type an instruction"):
        request_correction("sk-ant-fake", "غلط لفظ", "   ")

    assert captured == {}


def test_successful_correction_returns_stripped_text(monkeypatch):
    _install_fake_client(monkeypatch, response=_FakeResponse("  درست لفظ  "))

    result = request_correction("sk-ant-fake", "غلط لفظ", "fix the spelling")

    assert result == "درست لفظ"


def test_request_includes_original_text_and_instruction(monkeypatch):
    captured = _install_fake_client(monkeypatch, response=_FakeResponse("درست لفظ"))

    request_correction("sk-ant-fake", "غلط لفظ", "fix the spelling")

    kwargs = captured["client"].messages.last_kwargs
    assert kwargs["model"] == "claude-opus-5"
    user_message = kwargs["messages"][0]["content"]
    assert "غلط لفظ" in user_message
    assert "fix the spelling" in user_message


def test_refusal_stop_reason_raises(monkeypatch):
    _install_fake_client(monkeypatch, response=_FakeResponse("", stop_reason="refusal"))

    with pytest.raises(AICorrectionError, match="declined"):
        request_correction("sk-ant-fake", "غلط لفظ", "fix the spelling")


def test_empty_response_text_raises(monkeypatch):
    _install_fake_client(monkeypatch, response=_FakeResponse(""))

    with pytest.raises(AICorrectionError, match="empty response"):
        request_correction("sk-ant-fake", "غلط لفظ", "fix the spelling")


def test_authentication_error_maps_to_friendly_message(monkeypatch):
    exc = _status_error(ai_correction.anthropic.AuthenticationError, "invalid x-api-key", 401)
    _install_fake_client(monkeypatch, exception=exc)

    with pytest.raises(AICorrectionError, match="rejected the API key"):
        request_correction("sk-ant-bad", "غلط لفظ", "fix the spelling")


def test_rate_limit_error_maps_to_friendly_message(monkeypatch):
    exc = _status_error(ai_correction.anthropic.RateLimitError, "rate limited", 429)
    _install_fake_client(monkeypatch, exception=exc)

    with pytest.raises(AICorrectionError, match="Rate limited"):
        request_correction("sk-ant-fake", "غلط لفظ", "fix the spelling")


def test_connection_error_maps_to_friendly_message(monkeypatch):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    exc = ai_correction.anthropic.APIConnectionError(message="boom", request=request)
    _install_fake_client(monkeypatch, exception=exc)

    with pytest.raises(AICorrectionError, match="Could not reach Anthropic"):
        request_correction("sk-ant-fake", "غلط لفظ", "fix the spelling")


def test_generic_status_error_maps_to_friendly_message(monkeypatch):
    exc = _status_error(ai_correction.anthropic.APIStatusError, "server exploded", 500)
    _install_fake_client(monkeypatch, exception=exc)

    with pytest.raises(AICorrectionError, match="Anthropic API error"):
        request_correction("sk-ant-fake", "غلط لفظ", "fix the spelling")

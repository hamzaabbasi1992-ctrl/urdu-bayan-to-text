"""app.core.ai_correction - dispatch/prompt-building logic only. Each real
provider's own request/error-mapping behavior is covered by
tests/test_ai_providers_*.py; here a fake backend stands in for whichever
provider is selected, so these tests exercise instruction validation,
provider selection, and prompt shaping without depending on any one
provider's SDK.
"""

from __future__ import annotations

import pytest

from app.core import ai_correction
from app.core.ai_correction import AICorrectionError, request_correction
from app.core.ai_providers import ProviderError


class _FakeBackend:
    def __init__(self, result=None, error=None) -> None:
        self.result = result
        self.error = error
        self.last_call = None

    def request_text(self, api_key, system_prompt, user_message, max_tokens):
        self.last_call = (api_key, system_prompt, user_message, max_tokens)
        if self.error is not None:
            raise self.error
        return self.result


def _install_fake_backend(monkeypatch, provider="anthropic", result=None, error=None):
    backend = _FakeBackend(result=result, error=error)
    monkeypatch.setitem(ai_correction._BACKENDS, provider, backend)
    return backend


def test_missing_instruction_raises_without_calling_the_backend(monkeypatch):
    backend = _install_fake_backend(monkeypatch, result="should not be reached")

    with pytest.raises(AICorrectionError, match="Type an instruction"):
        request_correction("anthropic", "sk-fake", "غلط لفظ", "   ")

    assert backend.last_call is None


def test_unknown_provider_raises_without_calling_any_backend(monkeypatch):
    backend = _install_fake_backend(monkeypatch, provider="anthropic", result="should not be reached")

    with pytest.raises(AICorrectionError, match="Unknown AI provider"):
        request_correction("carrier-pigeon", "sk-fake", "غلط لفظ", "fix the spelling")

    assert backend.last_call is None


def test_successful_correction_returns_backend_result(monkeypatch):
    _install_fake_backend(monkeypatch, provider="google", result="درست لفظ")

    result = request_correction("google", "fake-key", "غلط لفظ", "fix the spelling")

    assert result == "درست لفظ"


def test_request_routes_to_the_selected_provider(monkeypatch):
    anthropic_backend = _install_fake_backend(monkeypatch, provider="anthropic", result="from anthropic")
    openai_backend = _install_fake_backend(monkeypatch, provider="openai", result="from openai")

    result = request_correction("openai", "sk-fake", "غلط لفظ", "fix the spelling")

    assert result == "from openai"
    assert openai_backend.last_call is not None
    assert anthropic_backend.last_call is None


def test_request_includes_original_text_and_instruction(monkeypatch):
    backend = _install_fake_backend(monkeypatch, result="درست لفظ")

    request_correction("anthropic", "sk-fake", "غلط لفظ", "fix the spelling")

    api_key, system_prompt, user_message, max_tokens = backend.last_call
    assert api_key == "sk-fake"
    assert "غلط لفظ" in user_message
    assert "fix the spelling" in user_message
    assert max_tokens == 1024


def test_provider_error_is_reraised_as_ai_correction_error(monkeypatch):
    _install_fake_backend(monkeypatch, error=ProviderError("Anthropic rejected the API key - check it in Settings."))

    with pytest.raises(AICorrectionError, match="rejected the API key"):
        request_correction("anthropic", "sk-bad", "غلط لفظ", "fix the spelling")

"""app.core.ai_review - dispatch/batch-prompt/JSON-parsing logic only. Each
real provider's own request/error-mapping behavior is covered by
tests/test_ai_providers_*.py; here a fake backend stands in for whichever
provider is selected.
"""

from __future__ import annotations

import json

import pytest

from app.core import ai_review
from app.core.ai_providers import ProviderError
from app.core.ai_review import AIReviewError, request_batch_corrections


@pytest.fixture(autouse=True)
def _no_correction_memory(monkeypatch):
    """recent_examples() reads app.core.correction_memory, which touches
    real %APPDATA% - never acceptable from the test suite (see
    feedback_root_cause_investigation). Every test in this file gets the
    pre-few-shot prompt unless it opts into examples explicitly."""
    monkeypatch.setattr(ai_review, "recent_examples", lambda limit=20: [])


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
    monkeypatch.setitem(ai_review._BACKENDS, provider, backend)
    return backend


def test_empty_batch_returns_empty_without_calling_the_backend(monkeypatch):
    backend = _install_fake_backend(monkeypatch, result="should not be reached")

    assert request_batch_corrections("anthropic", "sk-fake", []) == {}
    assert backend.last_call is None


def test_unknown_provider_raises_without_calling_any_backend(monkeypatch):
    backend = _install_fake_backend(monkeypatch, provider="anthropic", result="should not be reached")

    with pytest.raises(AIReviewError, match="Unknown AI provider"):
        request_batch_corrections("carrier-pigeon", "sk-fake", ["ٹھیک لفظ"])

    assert backend.last_call is None


def test_flagged_line_is_returned_zero_indexed(monkeypatch):
    payload = json.dumps({"corrections": [{"line": 2, "corrected": "درست لفظ"}]})
    _install_fake_backend(monkeypatch, result=payload)

    result = request_batch_corrections("anthropic", "sk-fake", ["ٹھیک لفظ", "غلط لفظ", "ٹھیک لفظ"])

    assert result == {1: "درست لفظ"}


def test_no_corrections_returns_empty_dict(monkeypatch):
    _install_fake_backend(monkeypatch, result='{"corrections": []}')

    result = request_batch_corrections("anthropic", "sk-fake", ["ٹھیک لفظ", "ٹھیک بھی"])

    assert result == {}


def test_no_op_correction_that_echoes_original_text_is_dropped(monkeypatch):
    payload = json.dumps({"corrections": [{"line": 1, "corrected": "  ٹھیک لفظ  "}]})
    _install_fake_backend(monkeypatch, result=payload)

    result = request_batch_corrections("anthropic", "sk-fake", ["ٹھیک لفظ"])

    assert result == {}


def test_out_of_range_line_number_is_dropped(monkeypatch):
    payload = json.dumps({"corrections": [{"line": 99, "corrected": "درست لفظ"}]})
    _install_fake_backend(monkeypatch, result=payload)

    result = request_batch_corrections("anthropic", "sk-fake", ["ٹھیک لفظ"])

    assert result == {}


def test_markdown_code_fence_around_json_is_stripped(monkeypatch):
    """Observed from more than one provider during development, despite the
    prompt explicitly saying not to - must not break parsing."""
    payload = "```json\n" + json.dumps({"corrections": [{"line": 1, "corrected": "درست لفظ"}]}) + "\n```"
    _install_fake_backend(monkeypatch, result=payload)

    result = request_batch_corrections("anthropic", "sk-fake", ["غلط لفظ"])

    assert result == {0: "درست لفظ"}


def test_request_includes_every_line_numbered(monkeypatch):
    backend = _install_fake_backend(monkeypatch, result='{"corrections": []}')

    request_batch_corrections("anthropic", "sk-fake", ["پہلی سطر", "دوسری سطر"])

    api_key, system_prompt, user_message, max_tokens = backend.last_call
    assert api_key == "sk-fake"
    assert "1. پہلی سطر" in user_message
    assert "2. دوسری سطر" in user_message
    assert max_tokens == 8192


def test_request_routes_to_the_selected_provider(monkeypatch):
    anthropic_backend = _install_fake_backend(monkeypatch, provider="anthropic", result='{"corrections": []}')
    google_backend = _install_fake_backend(monkeypatch, provider="google", result='{"corrections": []}')

    request_batch_corrections("google", "fake-key", ["ٹھیک لفظ"])

    assert google_backend.last_call is not None
    assert anthropic_backend.last_call is None


def test_malformed_json_response_raises(monkeypatch):
    _install_fake_backend(monkeypatch, result="not json at all")

    with pytest.raises(AIReviewError, match="wasn't in the expected format"):
        request_batch_corrections("anthropic", "sk-fake", ["ٹھیک لفظ"])


def test_provider_error_is_reraised_as_ai_review_error(monkeypatch):
    _install_fake_backend(monkeypatch, error=ProviderError("Rate limited by Anthropic - wait a moment and try again."))

    with pytest.raises(AIReviewError, match="Rate limited"):
        request_batch_corrections("anthropic", "sk-fake", ["ٹھیک لفظ"])


# --- correction-memory few-shot examples ---


def test_no_examples_leaves_the_base_prompt_unchanged(monkeypatch):
    backend = _install_fake_backend(monkeypatch, result='{"corrections": []}')

    request_batch_corrections("anthropic", "sk-fake", ["ٹھیک لفظ"])

    assert backend.last_call[1] == ai_review._SYSTEM_PROMPT


def test_examples_are_appended_to_the_system_prompt(monkeypatch):
    monkeypatch.setattr(ai_review, "recent_examples", lambda limit=20: [("غلط", "درست")])
    backend = _install_fake_backend(monkeypatch, result='{"corrections": []}')

    request_batch_corrections("anthropic", "sk-fake", ["ٹھیک لفظ"])

    system_prompt = backend.last_call[1]
    assert ai_review._SYSTEM_PROMPT in system_prompt
    assert '"غلط" -> "درست"' in system_prompt

"""Shared contract every provider module implements."""

from __future__ import annotations

PROVIDERS: tuple[str, ...] = ("ollama", "anthropic", "openai", "google")

PROVIDER_DISPLAY_NAMES: dict[str, str] = {
    "ollama": "Ollama (local, free)",
    "anthropic": "Anthropic (Claude)",
    "openai": "OpenAI (ChatGPT)",
    "google": "Google (Gemini)",
}


class ProviderError(Exception):
    """Raised by a provider module with a message safe to show directly to
    the user. Caught by app.core.ai_correction/ai_review and re-raised as
    their own public error type, so callers never need to know or care
    which provider actually produced the failure."""

"""Anthropic (Claude) backend - see app.core.ai_providers.base for the
shared interface every provider module implements.
"""

from __future__ import annotations

import anthropic

from app.core.ai_providers.base import ProviderError

_MODEL = "claude-opus-5"


def request_text(api_key: str, system_prompt: str, user_message: str, max_tokens: int) -> str:
    if not api_key.strip():
        raise ProviderError("No Anthropic API key set - add one in Settings first.")

    client = anthropic.Anthropic(api_key=api_key)
    try:
        response = client.messages.create(
            model=_MODEL,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
    except anthropic.AuthenticationError as exc:
        raise ProviderError("Anthropic rejected the API key - check it in Settings.") from exc
    except anthropic.RateLimitError as exc:
        raise ProviderError("Rate limited by Anthropic - wait a moment and try again.") from exc
    except anthropic.APIConnectionError as exc:
        raise ProviderError(f"Could not reach Anthropic - check your internet connection ({exc}).") from exc
    except anthropic.APIStatusError as exc:
        raise ProviderError(f"Anthropic API error: {exc.message}") from exc

    if response.stop_reason == "refusal":
        raise ProviderError("The AI declined to process this request.")

    text = next((block.text for block in response.content if block.type == "text"), "")
    if not text.strip():
        raise ProviderError("The AI returned an empty response - nothing was changed.")
    return text.strip()

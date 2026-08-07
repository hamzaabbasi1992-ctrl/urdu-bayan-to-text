"""OpenAI (ChatGPT) backend - see app.core.ai_providers.base for the shared
interface every provider module implements.

Uses the Responses API (client.responses.create), OpenAI's current
recommended interface for new integrations, rather than the older Chat
Completions API. Model choice (gpt-5.6-luna) is deliberately the cheapest
tier in the current lineup: this app's correction/review tasks are short,
single-line text edits, not complex reasoning, so there's no need to pay
frontier-model prices for it - same reasoning as picking gemini-3.5-flash-lite
for the Google backend. The existing Anthropic backend keeps its original
model choice untouched, since that was already working and wasn't part of
what the user asked to change.
"""

from __future__ import annotations

import openai

from app.core.ai_providers.base import ProviderError

_MODEL = "gpt-5.6-luna"


def request_text(api_key: str, system_prompt: str, user_message: str, max_tokens: int) -> str:
    if not api_key.strip():
        raise ProviderError("No OpenAI API key set - add one in Settings first.")

    client = openai.OpenAI(api_key=api_key)
    try:
        response = client.responses.create(
            model=_MODEL,
            instructions=system_prompt,
            input=user_message,
            max_output_tokens=max_tokens,
        )
    # AuthenticationError/RateLimitError are themselves APIStatusError
    # subclasses - must be caught first or the broader except below would
    # swallow them with a generic message.
    except openai.AuthenticationError as exc:
        raise ProviderError("OpenAI rejected the API key - check it in Settings.") from exc
    except openai.RateLimitError as exc:
        raise ProviderError("Rate limited by OpenAI (or out of credits) - check your usage/billing.") from exc
    except openai.APIConnectionError as exc:
        raise ProviderError(f"Could not reach OpenAI - check your internet connection ({exc}).") from exc
    except openai.APIStatusError as exc:
        raise ProviderError(f"OpenAI API error: {exc.message}") from exc

    text = (response.output_text or "").strip()
    if not text:
        raise ProviderError("The AI returned an empty response - nothing was changed.")
    return text

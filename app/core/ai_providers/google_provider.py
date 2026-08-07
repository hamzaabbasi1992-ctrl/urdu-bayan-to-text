"""Google (Gemini) backend - see app.core.ai_providers.base for the shared
interface every provider module implements.

Model choice (gemini-3.5-flash-lite) is deliberately Google's cheapest/
fastest current tier - see openai_provider.py's docstring for why that's
the right call for this app's short, single-line correction tasks. Also
notable: unlike Anthropic and OpenAI, Google offers a genuine free tier for
this API (rate-limited, not just a trial credit) - the reason this backend
exists at all, per the user's own request to move off a paid-only setup.
"""

from __future__ import annotations

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.core.ai_providers.base import ProviderError

_MODEL = "gemini-3.5-flash-lite"


def request_text(api_key: str, system_prompt: str, user_message: str, max_tokens: int) -> str:
    if not api_key.strip():
        raise ProviderError("No Google AI API key set - add one in Settings first.")

    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=_MODEL,
            contents=user_message,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=max_tokens,
            ),
        )
    except genai_errors.APIError as exc:
        if exc.code in (401, 403):
            raise ProviderError("Google rejected the API key - check it in Settings.") from exc
        if exc.code == 429:
            raise ProviderError("Rate limited by Google (or free-tier quota used up) - wait a moment and try again.") from exc
        raise ProviderError(f"Google AI API error: {exc.message}") from exc
    except httpx.RequestError as exc:
        # Unlike anthropic/openai, google-genai doesn't wrap connection
        # failures in its own exception type - APIError only ever wraps an
        # actual HTTP response (see errors.APIError.__init__), so a DNS
        # failure/timeout/refused connection surfaces as a raw httpx
        # exception instead. Caught here so it gets the same friendly
        # message as the other two providers rather than falling through to
        # the worker's generic "Unexpected error" catch-all.
        raise ProviderError(f"Could not reach Google - check your internet connection ({exc}).") from exc

    text = (response.text or "").strip()
    if not text:
        raise ProviderError("The AI returned an empty response - nothing was changed.")
    return text

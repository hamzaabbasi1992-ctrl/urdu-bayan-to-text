"""Ollama backend - see app.core.ai_providers.base for the shared interface
every provider module implements.

Unlike the other three providers, this one is local and free: it talks to
an Ollama server (https://ollama.com) running on this same machine, so
nothing leaves the computer and there's no API key or billing involved -
added specifically at the user's request to move off paid cloud APIs
entirely. Ollama has no notion of a credential, so the shared `api_key`
parameter is repurposed to carry the *model name* instead (see
Settings.ollama_model/effective_ai_api_key) - every other provider module
in this package treats that slot as a secret, this one treats it as "which
locally-installed model to ask."
"""

from __future__ import annotations

import httpx

from app.core.ai_providers.base import ProviderError

_DEFAULT_MODEL = "qwen2.5:7b-instruct"
_ENDPOINT = "http://localhost:11434/api/chat"
_TIMEOUT_SECONDS = 300  # local CPU inference on a modest machine can be slow


def request_text(api_key: str, system_prompt: str, user_message: str, max_tokens: int) -> str:
    model = api_key.strip() or _DEFAULT_MODEL
    try:
        response = httpx.post(
            _ENDPOINT,
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                "stream": False,
                "options": {"num_predict": max_tokens},
            },
            timeout=_TIMEOUT_SECONDS,
        )
    except httpx.ConnectError as exc:
        raise ProviderError(
            "Could not reach Ollama - make sure it's installed and running (the Ollama app, or "
            "`ollama serve` in a terminal). Get it at ollama.com."
        ) from exc
    except httpx.TimeoutException as exc:
        raise ProviderError("Ollama took too long to respond - it may be overloaded or the model is very large.") from exc
    except httpx.RequestError as exc:
        raise ProviderError(f"Could not reach Ollama ({exc}).") from exc

    if response.status_code == 404:
        raise ProviderError(
            f'Ollama doesn\'t have the model "{model}" - pull it first with: ollama pull {model}'
        )
    if response.status_code != 200:
        raise ProviderError(f"Ollama returned an error (HTTP {response.status_code}): {response.text[:300]}")

    try:
        text = response.json()["message"]["content"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ProviderError(f"Ollama's response wasn't in the expected format ({exc}).") from exc

    text = text.strip()
    if not text:
        raise ProviderError("The AI returned an empty response - nothing was changed.")
    return text

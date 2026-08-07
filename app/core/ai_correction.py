"""Optional AI-assisted correction: sends one transcript line plus a
user-typed instruction to a cloud AI provider and returns a suggested
replacement - never applied automatically. The GUI (see TranscriptView's
"Ask AI" panel) shows the suggestion for the user to Accept or Reject,
reusing the same _apply_text_correction path as the right-click quick
fixes and double-click editing.

Unlike every other signal in this app, this one is cloud-based and opt-in:
it requires the user's own API key for their chosen provider
(Settings.ai_provider / effective_ai_api_key(), empty by default) and sends
the one selected line - never the whole transcript - to that provider's
servers. Nothing here runs unless the user explicitly asks for a
correction. See app.core.ai_providers for the actual per-provider request
logic (Anthropic/OpenAI/Google) - this module only builds the prompt and
maps a provider-agnostic failure to the error type callers already expect.
"""

from __future__ import annotations

from app.core.ai_providers import ProviderError
from app.core.ai_providers import anthropic_provider, google_provider, ollama_provider, openai_provider

_SYSTEM_PROMPT = (
    "You are correcting one line of a literal, word-for-word transcript of an Urdu "
    "Islamic lecture (bayan). The transcript's whole purpose is to record exactly what "
    "was said - never summarize, paraphrase, translate, or rewrite beyond what the user "
    "explicitly asks you to fix. Apply only the specific correction the user describes; "
    "leave every other word exactly as given, including spelling, word order, and any "
    "Arabic phrases. Reply with ONLY the corrected line of text - no explanation, no "
    "quotation marks, no commentary."
)

_BACKENDS = {
    "ollama": ollama_provider,
    "anthropic": anthropic_provider,
    "openai": openai_provider,
    "google": google_provider,
}


class AICorrectionError(Exception):
    """Raised with a message that's safe to show directly to the user."""


def request_correction(provider: str, api_key: str, original_text: str, instruction: str) -> str:
    """Ask `provider` to apply `instruction` to `original_text` and return
    the corrected line. Raises AICorrectionError (message safe to display)
    on any failure - a missing/bad key, a network problem, a refusal, or an
    empty response.
    """
    if not instruction.strip():
        raise AICorrectionError('Type an instruction first (e.g. "fix the spelling of the last word").')

    backend = _BACKENDS.get(provider)
    if backend is None:
        raise AICorrectionError(f"Unknown AI provider: {provider!r}")

    user_message = f'Line: "{original_text}"\n\nInstruction: {instruction.strip()}'
    try:
        return backend.request_text(api_key, _SYSTEM_PROMPT, user_message, max_tokens=1024)
    except ProviderError as exc:
        raise AICorrectionError(str(exc)) from exc

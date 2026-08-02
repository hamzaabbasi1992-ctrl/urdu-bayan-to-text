"""Optional AI-assisted correction: sends one transcript line plus a
user-typed instruction to the Anthropic API and returns a suggested
replacement - never applied automatically. The GUI (see TranscriptView's
"Ask AI" panel) shows the suggestion for the user to Accept or Reject,
reusing the same _apply_text_correction path as the right-click quick
fixes and double-click editing.

Unlike every other signal in this app, this one is cloud-based and opt-in:
it requires the user's own Anthropic API key (Settings.anthropic_api_key,
empty by default) and sends the one selected line - never the whole
transcript - to Anthropic's servers. Nothing here runs unless the user
explicitly asks for a correction.
"""

from __future__ import annotations

import anthropic

_MODEL = "claude-opus-5"

_SYSTEM_PROMPT = (
    "You are correcting one line of a literal, word-for-word transcript of an Urdu "
    "Islamic lecture (bayan). The transcript's whole purpose is to record exactly what "
    "was said - never summarize, paraphrase, translate, or rewrite beyond what the user "
    "explicitly asks you to fix. Apply only the specific correction the user describes; "
    "leave every other word exactly as given, including spelling, word order, and any "
    "Arabic phrases. Reply with ONLY the corrected line of text - no explanation, no "
    "quotation marks, no commentary."
)


class AICorrectionError(Exception):
    """Raised with a message that's safe to show directly to the user."""


def request_correction(api_key: str, original_text: str, instruction: str) -> str:
    """Ask Claude to apply `instruction` to `original_text` and return the
    corrected line. Raises AICorrectionError (message safe to display) on
    any failure - a missing/bad key, a network problem, a refusal, or an
    empty response.
    """
    if not api_key.strip():
        raise AICorrectionError("No Anthropic API key set - add one in Settings first.")
    if not instruction.strip():
        raise AICorrectionError("Type an instruction first (e.g. \"fix the spelling of the last word\").")

    client = anthropic.Anthropic(api_key=api_key)
    user_message = f'Line: "{original_text}"\n\nInstruction: {instruction.strip()}'

    try:
        response = client.messages.create(
            model=_MODEL,
            max_tokens=1024,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
    except anthropic.AuthenticationError as exc:
        raise AICorrectionError("Anthropic rejected the API key - check it in Settings.") from exc
    except anthropic.RateLimitError as exc:
        raise AICorrectionError("Rate limited by Anthropic - wait a moment and try again.") from exc
    except anthropic.APIConnectionError as exc:
        raise AICorrectionError(f"Could not reach Anthropic - check your internet connection ({exc}).") from exc
    except anthropic.APIStatusError as exc:
        raise AICorrectionError(f"Anthropic API error: {exc.message}") from exc

    if response.stop_reason == "refusal":
        raise AICorrectionError("The AI declined to process this request.")

    text = next((block.text for block in response.content if block.type == "text"), "")
    if not text.strip():
        raise AICorrectionError("The AI returned an empty response - nothing was changed.")
    return text.strip()

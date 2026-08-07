"""Optional, cloud-based full-transcript AI proofreading pass: sends the
transcript's lines to the user's chosen AI provider in batches and asks it
to flag only the ones that look like a recognition error, with a corrected
version of each. Nothing is ever applied automatically - see the "AI Review
Transcript" button in TranscriptView, which shows every flagged line for
the user to Accept or Reject individually, same as the single-line "Ask AI"
panel (see app.core.ai_correction) reuses the same Segment.corrected_text
path.

The AI is proofreading *text only* - it never hears the audio, so it can
only catch things that look wrong in the text itself (a misspelled or
out-of-place word), not verify against what was actually said. That's why
every flagged line still requires an explicit human Accept/Reject rather
than being applied on its own.

See app.core.ai_providers for the actual per-provider request logic
(Anthropic/OpenAI/Google) - this module only builds the batch prompt, asks
for JSON, and parses whatever text comes back, regardless of provider.
"""

from __future__ import annotations

import json
import re

from app.core.ai_providers import ProviderError
from app.core.ai_providers import anthropic_provider, google_provider, ollama_provider, openai_provider
from app.core.correction_memory import recent_examples

_SYSTEM_PROMPT = (
    "You are proofreading a literal, word-for-word transcript of an Urdu Islamic lecture "
    "(bayan), produced by automatic speech recognition. You will be given a numbered list of "
    "lines. For each line, decide whether it likely contains a recognition error - a wrong, "
    "misspelled, or nonsensical Urdu word that doesn't fit the surrounding sentence - as opposed "
    "to genuinely correct but unusual content (Arabic phrases, proper nouns, informal spoken "
    "wording). Never flag a line just because it is repetitive - spoken lectures are naturally "
    "repetitive (dhikr, emphasis) and that is correct, not an error. Only flag lines you are "
    "reasonably confident contain an actual transcription error, and when you do, change only "
    "the specific wrong word(s) - never paraphrase, summarize, or rewrite a line beyond fixing "
    "the error. Respond with ONLY a JSON object of the exact form "
    '{"corrections": [{"line": <line number>, "corrected": "<full corrected line>"}, ...]}, '
    "including an entry ONLY for lines that need a change. If no lines need a change, respond "
    'with {"corrections": []}. No other text, no markdown code fences.'
)

_BACKENDS = {
    "ollama": ollama_provider,
    "anthropic": anthropic_provider,
    "openai": openai_provider,
    "google": google_provider,
}

# Some providers wrap JSON in a markdown code fence despite being told not
# to (observed reliably from more than one provider during development) -
# stripped before parsing rather than trusting every provider to follow the
# "no code fences" instruction literally every time.
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class AIReviewError(Exception):
    """Raised with a message that's safe to show directly to the user."""


def _build_system_prompt() -> str:
    """The base prompt, plus a few-shot list of words this project has
    already corrected before (see app.core.correction_memory) - the same
    reciter's recurring names/terms tend to get misheard the same way every
    time, so a correction made once is worth nudging the model toward again
    rather than having it guess fresh on every single review."""
    examples = recent_examples(limit=20)
    if not examples:
        return _SYSTEM_PROMPT
    example_lines = "\n".join(f'- "{wrong}" -> "{right}"' for wrong, right in examples)
    return (
        f"{_SYSTEM_PROMPT}\n\n"
        "Words already corrected before in this same project's transcripts, most recent first - "
        "if one of these exact wrong words appears again, that same fix is very likely still "
        "right, but still judge it against the surrounding context rather than applying it blindly:\n"
        f"{example_lines}"
    )


def request_batch_corrections(provider: str, api_key: str, texts: list[str]) -> dict[int, str]:
    """Ask `provider` to proofread one batch of lines, returning
    {local_index: corrected_text} only for the ones it flagged - most of a
    well-recognized transcript should come back empty. `texts` is already a
    single batch; the caller (AIReviewWorker) is responsible for chunking a
    full transcript into batches small enough to review reliably and
    cheaply rather than one API call per line. Raises AIReviewError
    (message safe to display) on any failure.
    """
    if not texts:
        return {}

    backend = _BACKENDS.get(provider)
    if backend is None:
        raise AIReviewError(f"Unknown AI provider: {provider!r}")

    numbered = "\n".join(f"{i + 1}. {text}" for i, text in enumerate(texts))
    try:
        raw = backend.request_text(api_key, _build_system_prompt(), numbered, max_tokens=8192)
    except ProviderError as exc:
        raise AIReviewError(str(exc)) from exc

    cleaned = _CODE_FENCE_RE.sub("", raw.strip()).strip()
    try:
        parsed = json.loads(cleaned)
        corrections = {int(item["line"]) - 1: str(item["corrected"]) for item in parsed["corrections"]}
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise AIReviewError(f"The AI's response wasn't in the expected format ({exc}).") from exc

    # Drop out-of-range line numbers (a hallucinated line count) and no-op
    # "corrections" that just echo the original text back unchanged.
    return {
        i: text.strip()
        for i, text in corrections.items()
        if 0 <= i < len(texts) and text.strip() and text.strip() != texts[i].strip()
    }

"""Maps the user-facing model choices to the ids faster-whisper actually loads.

faster-whisper resolves its own short names ("tiny", "base", ... "large-v3")
to Systran's official CTranslate2 mirrors on Hugging Face automatically.
"large-v3-urdu" is not one of those, so it is mapped explicitly to a
ready-made CTranslate2 (int8) conversion of kingabzpro/whisper-large-v3-urdu.

"large-v3-urdu-full" points at that same finetune's original (uncoverted)
checkpoint instead, so ModelManager's conversion fallback (see
model_manager.py) builds a local CTranslate2 copy at whatever precision the
active compute_type calls for (float16 on a GPU, float32 on CPU) rather than
the pre-made mirror's fixed int8 - worth the one-time conversion cost and
larger cache entry when the extra accuracy matters more than load time.
"""

from __future__ import annotations

SUPPORTED_MODELS: tuple[str, ...] = (
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
    "large-v3-urdu",
    "large-v3-urdu-full",
)

DEFAULT_MODEL = "large-v3-urdu"

_EXPLICIT_REPO_MAP: dict[str, str] = {
    "large-v3-urdu": "kingabzpro/whisper-large-v3-urdu-ct2",
    "large-v3-urdu-full": "kingabzpro/whisper-large-v3-urdu",
}


def resolve_model_id(model_name: str) -> str:
    """Return the id to hand to faster_whisper.WhisperModel(...).

    For the standard Whisper sizes this is just the size name (faster-whisper
    resolves it internally). For "large-v3-urdu" it is the pre-converted
    CTranslate2 repo id. Anything else is passed through unchanged, so a
    custom Hugging Face repo id or local path can be used directly.
    """
    return _EXPLICIT_REPO_MAP.get(model_name, model_name)


def is_known_model(model_name: str) -> bool:
    return model_name in SUPPORTED_MODELS

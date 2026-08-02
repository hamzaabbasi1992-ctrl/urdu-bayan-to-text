from __future__ import annotations

from app.core.model_registry import resolve_model_id


def test_large_v3_urdu_resolves_to_the_premade_int8_ct2_mirror():
    assert resolve_model_id("large-v3-urdu") == "kingabzpro/whisper-large-v3-urdu-ct2"


def test_large_v3_urdu_full_resolves_to_the_unconverted_checkpoint():
    """Deliberately NOT a CTranslate2 repo - this is what makes ModelManager's
    conversion fallback run, converting fresh at whatever compute_type the
    caller asks for instead of a fixed precision."""
    assert resolve_model_id("large-v3-urdu-full") == "kingabzpro/whisper-large-v3-urdu"


def test_unknown_model_name_passes_through_unchanged():
    assert resolve_model_id("some-org/custom-repo") == "some-org/custom-repo"

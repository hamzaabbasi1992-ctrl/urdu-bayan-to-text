"""Quality presets: named bundles of decoding settings trading accuracy for
speed (or vice versa), plus a machine-aware recommendation.

Two presets only - "balanced" (today's actual defaults) and "best" (a more
thorough, unquantized decode). A third "fast, lower-accuracy" tier was
deliberately left out: this app's whole premise is literal-transcription
accuracy, so a preset that trades accuracy away isn't something to default
anyone into.

Both presets keep beam_size/best_of at 5 - raising them further isn't
evidence-backed. What actually differs:
- `patience`: a well-documented beam-search thoroughness knob (1.0 vs 2.0).
- `compute_type`: `int8` (quantized, CPU-only) vs `float32` (unquantized,
  slower) on CPU; `float16` on GPU either way, since float16 is the standard
  high-quality format for these GPUs and true float32 on GPU trades a lot of
  speed for a difference not worth it here.

Device resolution ("cpu" vs "cuda") is passed in explicitly rather than
looked up here, so this module has no dependency on `app.core.config` and
stays trivially testable - the caller resolves `Settings.effective_device()`
first (see app.core.config).
"""

from __future__ import annotations

from app.core.hardware import cuda_available

BALANCED = "balanced"
BEST = "best"

PRESET_NAMES = (BALANCED, BEST)

# Single source of truth for how a preset name is shown to the user - reused
# by both the Settings dialog and the main window status bar.
PRESET_DISPLAY_NAMES = {BALANCED: "Balanced", BEST: "Best Accuracy"}

_PATIENCE = {
    BALANCED: 1.0,
    BEST: 2.0,
}

_COMPUTE_TYPE = {
    BALANCED: {"cpu": "int8", "cuda": "float16"},
    BEST: {"cpu": "float32", "cuda": "float16"},
}


def preset_values(preset_name: str, device: str) -> tuple[float, str]:
    """(patience, compute_type) a preset resolves to for a given device.

    A pure lookup, no mutation - lets the Settings dialog preview what a
    preset selection would do before the user confirms it.
    """
    if preset_name not in _PATIENCE:
        raise ValueError(f"Unknown quality preset: {preset_name!r}")
    return _PATIENCE[preset_name], _COMPUTE_TYPE[preset_name][device]


def apply_preset(settings, preset_name: str, device: str) -> None:
    """Mutate `settings.patience`/`compute_type`/`quality_preset` in place.

    `device` must already be resolved to "cpu" or "cuda" (see
    `Settings.effective_device()`), not the "auto" stored setting.
    """
    patience, compute_type = preset_values(preset_name, device)
    settings.quality_preset = preset_name
    settings.patience = patience
    settings.compute_type = compute_type


def recommend_preset() -> tuple[str, str]:
    """Which preset this machine should default to, and why (shown in the UI)."""
    if cuda_available():
        return BEST, "GPU detected - Best Accuracy runs efficiently on this machine."
    return (
        BALANCED,
        "No GPU detected - Best Accuracy still works but runs noticeably slower on CPU. "
        "Balanced matches this machine's current defaults.",
    )

from app.core.config import Settings
from app.core.presets import BALANCED, BEST, apply_preset, recommend_preset


def test_balanced_matches_todays_defaults_on_cpu():
    s = Settings()
    apply_preset(s, BALANCED, device="cpu")
    assert s.quality_preset == "balanced"
    assert s.patience == 1.0
    assert s.compute_type == "int8"


def test_best_is_unquantized_on_cpu():
    s = Settings()
    apply_preset(s, BEST, device="cpu")
    assert s.patience == 2.0
    assert s.compute_type == "float32"


def test_both_presets_use_float16_on_cuda():
    s = Settings()
    apply_preset(s, BALANCED, device="cuda")
    assert s.compute_type == "float16"
    apply_preset(s, BEST, device="cuda")
    assert s.compute_type == "float16"


def test_unknown_preset_name_raises():
    s = Settings()
    try:
        apply_preset(s, "ultra", device="cpu")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_recommend_preset_on_this_real_machine():
    """This machine (Dell Precision 7750) has a real GPU, so the
    recommendation must be Best - see test_hardware.py for the underlying
    check."""
    name, reason = recommend_preset()
    assert name == BEST
    assert "GPU detected" in reason


def test_recommend_preset_with_gpu(monkeypatch):
    monkeypatch.setattr("app.core.presets.cuda_available", lambda: True)
    name, reason = recommend_preset()
    assert name == BEST
    assert "GPU detected" in reason

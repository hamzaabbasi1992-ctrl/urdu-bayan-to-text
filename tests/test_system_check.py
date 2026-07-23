from app.core.system_check import (
    available_memory_bytes,
    estimate_required_memory_bytes,
    memory_warning,
)


def test_available_memory_returns_a_plausible_value_on_this_real_machine():
    available = available_memory_bytes()
    assert available is not None
    # Sanity bounds - not a precise number, just "this looks like real RAM"
    assert 100_000_000 < available < 1_000_000_000_000  # between 100MB and 1TB


def test_estimate_scales_with_duration():
    short = estimate_required_memory_bytes(60)
    long = estimate_required_memory_bytes(8 * 3600)
    assert long > short


def test_no_warning_for_a_short_clip():
    # A 30-second clip should never trigger a memory warning on any real machine.
    assert memory_warning(30) is None


def test_warning_fires_when_required_exceeds_available(monkeypatch):
    monkeypatch.setattr("app.core.system_check.available_memory_bytes", lambda: 1_000_000_000)  # 1GB free
    warning = memory_warning(8 * 3600)  # an 8-hour file
    assert warning is not None
    assert "RAM" in warning

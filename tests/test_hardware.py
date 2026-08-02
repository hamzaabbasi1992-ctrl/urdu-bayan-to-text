from app.core.hardware import cuda_available


def test_cuda_available_on_this_real_machine():
    """This machine (Dell Precision 7750, migrated to 2026-08) is confirmed
    to have a working NVIDIA GPU and CUDA driver (checked directly via
    ctranslate2.get_cuda_device_count() during development: returns >= 1).
    Calling the real function - not a mock - is what actually proves the
    detection path works, per this project's convention of exercising real
    hardware checks against the real machine.
    """
    assert cuda_available() is True


def test_cuda_available_true_when_a_device_is_reported(monkeypatch):
    monkeypatch.setattr("app.core.hardware.ctranslate2.get_cuda_device_count", lambda: 1)
    assert cuda_available() is True


def test_cuda_available_false_on_unexpected_error(monkeypatch):
    def boom():
        raise RuntimeError("CUDA driver version is insufficient for CUDA runtime version")

    monkeypatch.setattr("app.core.hardware.ctranslate2.get_cuda_device_count", boom)
    assert cuda_available() is False

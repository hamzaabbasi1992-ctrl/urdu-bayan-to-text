"""GPU detection.

A single, narrow question - "is there a usable CUDA GPU right now?" - used by
`app.core.presets` to resolve the "auto" device/compute_type choice. Kept
separate from `system_check.py` (RAM) since this queries a different
subsystem (CTranslate2/CUDA) with its own failure modes.
"""

from __future__ import annotations

import ctranslate2


def cuda_available() -> bool:
    """True if CTranslate2 can see at least one usable CUDA device.

    `ctranslate2.get_cuda_device_count()` returns 0 rather than raising when
    there's no GPU or no usable driver (confirmed on this machine) - unlike
    `get_supported_compute_types("cuda")`, which raises in that case. The
    try/except here only guards against an unexpected environment (e.g. a
    CTranslate2 build with CUDA support compiled out entirely) rather than
    the ordinary "no GPU" case, which the function already reports as 0.
    """
    try:
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False

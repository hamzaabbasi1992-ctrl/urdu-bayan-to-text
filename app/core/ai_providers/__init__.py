"""Backends for the opt-in, cloud-based AI correction/review features
(app.core.ai_correction, app.core.ai_review) - one module per provider,
each exposing the same request_text(api_key, system_prompt, user_message,
max_tokens) -> str interface and raising the shared ProviderError (see
base.py) so the orchestration layer above never needs to know which
provider is actually selected.
"""

from __future__ import annotations

from app.core.ai_providers.base import PROVIDER_DISPLAY_NAMES, PROVIDERS, ProviderError

__all__ = ["PROVIDERS", "PROVIDER_DISPLAY_NAMES", "ProviderError"]

"""Merge slow vision-model reads into fast local-CV state.

VLM reads are opinions: they're merged into state extras with a TTL and a
confidence, and they never override a hard CV number (exact elixir, a
confirmed card, a seen spell).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class VlmExtra:
    """A single VLM-sourced observation, stamped so it expires."""

    source: str
    value: object
    confidence: float
    ttl_seconds: float
    _expires_at: float = field(init=False)

    def __post_init__(self) -> None:
        self._expires_at = time.time() + self.ttl_seconds

    def expired(self) -> bool:
        return time.time() > self._expires_at


def merge_into(extras: dict[str, object], key: str, extra: VlmExtra) -> None:
    """Record ``extra`` under ``key`` unless a harder CV value is present.

    An existing non-expired VLM extra with equal or higher confidence wins;
    anything else (older, weaker, or missing) is replaced.
    """
    existing = extras.get(key)
    if (
        isinstance(existing, VlmExtra)
        and not existing.expired()
        and existing.confidence >= extra.confidence
    ):
        return
    extras[key] = extra

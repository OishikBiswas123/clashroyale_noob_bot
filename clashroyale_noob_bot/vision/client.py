"""Slow NVIDIA vision-model client, off the critical path.

Talks to the NVIDIA OpenAI-compatible chat/completions endpoint with a
base64 data-URL image. Mode-gated (off|shadow|active): ``off`` never calls
the model. Best-effort: when the model is unreachable or returns an error,
callers fall back to local CV. The API key is never logged or returned.
"""

from __future__ import annotations

import base64
import contextlib
import json
import time
import urllib.error
import urllib.request
from typing import Any

from clashroyale_noob_bot.vision.config import (
    VlmConfig,
    load_vlm_config,
)

DEFAULT_TIMEOUT = 20.0
MAX_RETRIES = 2
BACKOFF_BASE = 1.0
# How long a health probe result is cached before being re-checked.
HEALTH_CACHE_SECONDS = 60.0


def _image_data_url(image: bytes) -> str:
    encoded = base64.b64encode(image).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


class VlmClient:
    """A single-shot vision-model client with retries and backoff."""

    def __init__(self, config: VlmConfig | None = None) -> None:
        self.config = config or load_vlm_config()
        self._healthy: bool | None = None
        self._last_error: str | None = None
        self._health_at: float = 0.0

    def available(self) -> bool:
        """Whether the VLM is configured and this process may call it."""
        return self.config.mode != "off" and bool(self.config.api_key)

    def scene_reader(self, image: bytes) -> list[str] | None:
        """Ask the model to name the cards visible in ``image``.

        Returns ``None`` when the model is off, unavailable, or unreadable —
        never raises, so callers always fall back to local CV.
        """
        if not self.available():
            return None
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Name every Clash Royale card visible in this "
                                "image, as a comma-separated list of card names "
                                "using snake_case (e.g. knight, arrows, "
                                "fireball). Return only the list, nothing else."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": _image_data_url(image)},
                        },
                    ],
                }
            ],
            "max_tokens": 64,
            "temperature": 0,
        }
        body = json.dumps(payload).encode("utf-8")
        last_error = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                req = urllib.request.Request(
                    self.config.base_url,
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.config.api_key}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(
                    req, timeout=DEFAULT_TIMEOUT
                ) as response:
                    data = json.loads(response.read().decode("utf-8"))
                text = ""
                with contextlib.suppress(KeyError, IndexError, TypeError):
                    text = data["choices"][0]["message"]["content"]  # type: ignore[index]
                names = [
                    part.strip().lower().replace(" ", "_").replace("-", "_")
                    for part in str(text).split(",")
                    if part.strip()
                ]
                self._healthy = True
                self._last_error = None
                return names or None
            except urllib.error.HTTPError as error:
                last_error = f"HTTP {error.code}: {error.reason}"
                with contextlib.suppress(Exception):
                    last_error += f" {error.read().decode('utf-8')[:200]}"
                # Don't burn retries on 4xx (bad key / bad request).
                if 400 <= error.code < 500 and error.code != 429:
                    break
            except Exception as error:  # network, timeout, ...
                last_error = str(error)
            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_BASE * (2**attempt))
        self._healthy = False
        self._last_error = last_error or "the vision model didn't respond"
        return None

    def _set_health(self, healthy: bool, last_error: str | None) -> None:
        self._healthy = healthy
        self._last_error = last_error
        self._health_at = time.time()

    def _health_report(self) -> dict[str, object]:
        return {
            "mode": self.config.mode,
            "model": self.config.model,
            "configured": self.config.configured,
            "healthy": bool(self._healthy),
            "key_configured": bool(self.config.api_key),
            "key_masked": self.config.key_masked,
            "last_error": self._last_error,
        }

    def health(self, force: bool = False) -> dict[str, object]:
        """Status of the vision model: mode, model, configured, healthy.

        Results are cached for :data:`HEALTH_CACHE_SECONDS` so polling the
        dashboard doesn't repeatedly call the model.
        """
        now = time.time()
        if (
            not force
            and self._healthy is not None
            and now - self._health_at < HEALTH_CACHE_SECONDS
        ):
            return self._health_report()
        if self.config.mode == "off":
            self._set_health(False, "vision model is off")
        elif not self.config.configured:
            self._set_health(False, "no NVIDIA API key configured")
        else:
            # A real probe is the honest health check, but it may hit the
            # model's content screening; cache the outcome so it's only done
            # rarely. A blank image is enough to learn whether the endpoint
            # responds at all.
            self.scene_reader(b"")
            if self._healthy is None:
                self._set_health(False, "the vision model didn't respond")
        return self._health_report()

"""A single shared frame source for the whole bot.

The ``ScreenCapture`` runs on its own daemon thread and continuously pulls
frames from the device's JPEG server. This module exposes a module-level
``frame_source`` singleton so that:

* The dashboard WebSocket gets the newest frame without waiting on the bot's
  perception loop.
* The bot's ``StateReader`` consumes frames from the same source instead of
  making its own screenshot request every step.
* Any future consumer (replay, recording, etc.) can subscribe.

Both consumers and producers share one JPEG server connection - there is never
more than one socket to the device.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

from loguru import logger

from clashroyale_noob_bot.capture import Frame, ScreenCapture

# How long to wait for the first frame before giving up.
FIRST_FRAME_TIMEOUT = 15.0


class FrameSource:
    """Single source of truth for screen frames.

    The ``ScreenCapture`` runs on its own daemon thread and continuously pulls
    frames from the device's JPEG server. This module exposes a module-level
    ``frame_source`` singleton so that:

    * The dashboard WebSocket gets the newest frame without waiting on the bot's
      perception loop.
    * The bot's ``StateReader`` consumes frames from the same source instead of
      making its own screenshot request every step.
    * Any future consumer (replay, recording, etc.) can subscribe.

    Both consumers and producers share one JPEG server connection - there is
    never more than one socket to the device.
    """

    _instance: FrameSource | None = None
    _lock = threading.Lock()

    def __init__(self, device_serial: str, width: int, height: int, quality: int = 80) -> None:
        self._capture = ScreenCapture(device_serial, width, height, quality)
        self._listeners: list[Callable[[Frame], None]] = []
        self._listeners_lock = threading.Lock()

    @classmethod
    def instance(
        cls,
        device_serial: str | None = None,
        width: int | None = None,
        height: int | None = None,
        quality: int = 80,
    ) -> FrameSource:
        """Get or create the singleton frame source.

        The first call with device_serial/width/height creates the source;
        later calls ignore arguments and return the same instance.
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    from clashroyale_noob_bot.constants.screenshot import (
                        SCREENSHOT_HEIGHT,
                        SCREENSHOT_WIDTH,
                    )
                    cls._instance = cls(
                        device_serial=device_serial or "",
                        width=width or SCREENSHOT_WIDTH,
                        height=height or SCREENSHOT_HEIGHT,
                        quality=quality,
                    )
        return cls._instance

    def start(self) -> None:
        """Start the capture thread."""
        self._capture.start()

    def stop(self) -> None:
        """Stop the capture thread."""
        self._capture.stop()

    def get_latest(self) -> Frame | None:
        """Return the newest frame, or None if none has arrived yet."""
        return self._capture.latest()

    def subscribe(self, callback: Callable[[Frame], None]) -> None:
        """Call ``callback`` on the capture thread whenever a new frame
        arrives. Callbacks should be fast; slow callbacks delay frame
        capture."""
        with self._listeners_lock:
            self._listeners.append(callback)

    def unsubscribe(self, callback: Callable[[Frame], None]) -> None:
        with self._listeners_lock:
            self._listeners = [c for c in self._listeners if c is not callback]

    def _dispatch(self, frame: Frame) -> None:
        with self._listeners_lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(frame)
            except Exception:
                logger.exception("Frame listener failed")


# Module-level convenience functions for the common case where you don't want
# to manage a FrameSource instance directly.
_instance: FrameSource | None = None
_instance_lock = threading.Lock()


def frame_source(
    device_serial: str | None = None,
    width: int | None = None,
    height: int | None = None,
    quality: int = 80,
) -> FrameSource:
    """Get the module-level FrameSource, creating it on first use."""
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                _instance = FrameSource(
                    device_serial=device_serial or "",
                    width=width or 368,
                    height=height or 652,
                    quality=quality,
                )
    return _instance


def start_frame_source() -> None:
    """Start the capture thread on the module-level source."""
    frame_source().start()


def stop_frame_source() -> None:
    """Stop the capture thread on the module-level source."""
    if _instance is not None:
        _instance.stop()


def latest_frame() -> Frame | None:
    """Get the newest frame from the module-level source, or None."""
    if _instance is None:
        return None
    return _instance.get_latest()

"""Continuous screen capture from the device via the JPEG server.

The bot previously took screenshots one at a time: ``Emulator.take_screenshot()``
sent an ADB socket request and blocked until a JPEG came back. That means every
frame capture was a round-trip, and both the dashboard and the bot's perception
pipeline were throttled by the slowest consumer.

This module replaces that with a single continuous capture thread:

- One thread keeps asking the screen server for frames as fast as it can.
- The newest frame is always available via :class:`FrameSource.get_latest()`.
- If consumers fall behind, stale frames are dropped (bounded buffer of one).
- Reconnection happens automatically if the device disconnects.

The JPEG server on the device still does the JPEG encoding; this module just
asks for frames continuously instead of one at a time.
"""

from __future__ import annotations

import contextlib
import socket
import struct
import subprocess
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from loguru import logger

from clashroyale_noob_bot.constants.paths import ADB_PATH
from clashroyale_noob_bot.constants.screenshot import (
    SCREENSHOT_HEIGHT,
    SCREENSHOT_WIDTH,
)

REMOTE_PATH = "/data/local/tmp/crbab-jpeg-server.jar"
SOCKET_NAME = "jpeg_server"
VERSION = 1
QUALITY = 80
START_TIMEOUT = 10
REPLY_TIMEOUT = 5

HEADER = struct.Struct(">4siiiii")
FRAME = struct.Struct(">qqi")
NO_NEW_IMAGE = 0
DISPLAY_OFF = -1


class ScreenServerError(Exception):
    """The screen server couldn't be started or reached."""


@dataclass(frozen=True)
class Frame:
    """A single screen capture.

    ``image`` is an (H, W, 3) RGB numpy array, or ``None`` when the status
    isn't a JPEG length (no new image, or display off).
    ``captured`` is when the device captured it, in seconds (monotonic clock).
    ``seq`` is a monotonically increasing sequence number assigned by this
    client, so consumers can detect skipped frames.
    """

    image: np.ndarray | None
    captured: float
    seq: int
    width: int
    height: int
    display_width: int
    display_height: int


class ScreenCapture:
    """Continuously captures frames from the device's JPEG server.

    Runs on its own daemon thread. Calls ``frame()`` sends a request and
    waits for the reply as fast as the device can send it; the newest result
    is always available via :meth:`latest`. If consumers can't keep up,
    old frames are dropped (bounded buffer of one).
    """

    def __init__(
        self,
        device_serial: str,
        width: int = SCREENSHOT_WIDTH,
        height: int = SCREENSHOT_HEIGHT,
        quality: int = QUALITY,
    ) -> None:
        self.device_serial = device_serial
        self.width = width
        self.height = height
        self.quality = quality
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._latest: Frame | None = None
        self._latest_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._closed = threading.Event()
        self._started = False
        self._port: int | None = None

    def start(self) -> None:
        """Start the capture thread. Idempotent."""
        if self._started:
            return
        self._started = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="capture")
        self._thread.start()

    def stop(self) -> None:
        """Stop the capture thread. Safe to call multiple times."""
        self._stop.set()
        self._closed.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)

    def _next_seq(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq

    def latest(self) -> Frame | None:
        """Return the newest frame, or None if none has arrived yet."""
        with self._latest_lock:
            return self._latest

    def get_latest(self) -> Frame | None:
        """Alias for :meth:`latest`, for compatibility with ``FrameSource``."""
        return self.latest()

    def _publish(self, frame: Frame) -> None:
        with self._latest_lock:
            self._latest = frame

    def _run(self) -> None:
        """Runs on the capture thread: repeatedly asks for frames as fast as
        the device can send them."""
        while not self._stop.is_set():
            try:
                client = self._connect_once()
                try:
                    while not self._stop.is_set():
                        frame = client.frame()
                        if frame.image is not None:
                            self._publish(frame)
                        elif frame.status == DISPLAY_OFF:
                            self._stop.wait(0.5)
                        # status == 0 means no new image; just ask again.
                except (OSError, EOFError, ScreenServerError):
                    if self._stop.is_set():
                        break
                    logger.warning("Screen connection lost; reconnecting...")
                    time.sleep(0.5)
                finally:
                    with contextlib.suppress(Exception):
                        client.close()
                if not self._stop.is_set():
                    time.sleep(0.1)
            except Exception:
                if not self._stop.is_set():
                    logger.exception("Screen capture thread error")
                    time.sleep(0.5)

    def _connect_once(self) -> socket.socket:
        """Connect to the screen server. Retries until successful or stopped."""
        while not self._stop.is_set():
            sock = self._try_connect()
            if sock is not None:
                return sock
            time.sleep(0.5)
        raise ScreenServerError("Stopped while connecting")

    def _try_connect(self) -> socket.socket | None:
        """Attempt one connection to the screen server."""
        if self._port is None:
            self._port = self._forward_port()
            if self._port is None:
                return None
        try:
            sock = socket.create_connection(("127.0.0.1", self._port), timeout=REPLY_TIMEOUT)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return JpegScreenClient(sock)
        except (OSError, EOFError, ScreenServerError):
            return None

    def _forward_port(self) -> int | None:
        """Forward a local port to the device's abstract socket and return the
        local port number."""
        result = subprocess.run(
            [
                ADB_PATH,
                "-s",
                self.device_serial,
                "forward",
                "tcp:0",
                f"localabstract:{SOCKET_NAME}",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            logger.warning(
                f"adb forward failed for {self.device_serial}: {result.stderr.strip()}"
            )
            return None
        return int(result.stdout.strip())

    def close(self) -> None:
        """Stop the capture thread. Safe to call multiple times."""
        self.stop()


class JpegScreenClient:
    """Asks a running server for frames over a socket. Same protocol as the
    original JpegScreenClient but separated so Capture can own its own
    connection."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(REPLY_TIMEOUT)
        magic, version, width, height, display_w, display_h = HEADER.unpack(
            self._read(HEADER.size)
        )
        if magic != b"JPGS" or version != VERSION:
            raise ScreenServerError(
                f"Unexpected screen server: {magic!r}, version {version}"
            )
        self.size = (width, height)
        self.display_size = (display_w, display_h)

    def _read(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("The screen server closed the connection.")
            buf += chunk
        return bytes(buf)

    def frame(self) -> Frame:
        self.sock.sendall(b"f")
        captured_ns, _sent_ns, status = FRAME.unpack(self._read(FRAME.size))
        image = None
        if status > 0:
            data = np.frombuffer(self._read(status), np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR_RGB)
            if image is None:
                raise ScreenServerError("The screen server sent a bad JPEG.")
        return Frame(
            image=image,
            captured=captured_ns / 1e9,
            seq=0,
            width=self.size[0],
            height=self.size[1],
            display_width=self.display_size[0],
            display_height=self.display_size[1],
        )

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)
        self.sock.close()

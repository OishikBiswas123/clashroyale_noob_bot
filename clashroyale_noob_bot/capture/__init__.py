"""Continuous screen capture from the device via the JPEG server.

The bot previously took screenshots one at a time: ``Emulator.take_screenshot()``
sent an ADB socket request and blocked until a JPEG came back. That means every
frame capture was a round-trip, and both the dashboard and the bot's perception
pipeline were throttled by the slowest consumer.

This module replaces that with a single continuous capture thread:

- One thread keeps asking the screen server for frames as fast as it can.
- The newest frame is always available via :meth:`ScreenCapture.get_latest()`.
- If consumers fall behind, stale frames are dropped (bounded buffer of one).
- Reconnection happens automatically if the device disconnects.
- Every captured frame gets a unique, monotonically increasing sequence number
  so consumers can detect skipped or stale frames.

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

from clashroyale_noob_bot.constants.paths import ADB_PATH, JPEG_SERVER_PATH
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
# How many failed connection attempts before a warning is logged, so a
# missing or dead screen server doesn't fail silently.
CONNECT_WARN_ATTEMPTS = 10

HEADER = struct.Struct(">4siiiii")
FRAME = struct.Struct(">qqi")

# Response status codes from the screen server.
NO_NEW_IMAGE = 0  # Server has no newer frame than the last one sent.
DISPLAY_OFF = -1  # The device's screen is off.


class ScreenServerError(Exception):
    """The screen server couldn't be started or reached."""


@dataclass(frozen=True)
class Frame:
    """A single screen capture.

    ``image`` is an (H, W, 3) RGB numpy array, or ``None`` when the status
    isn't a valid image (status <= 0).
    ``captured`` is when the device captured it, in seconds (device monotonic
    clock, from the JPEG server protocol).
    ``server_received`` is when the capture client received the frame, in
    Python ``time.time()`` epoch seconds. This is the timestamp browsers can
    compare against ``performance.now()`` to measure capture-to-display
    latency.
    ``seq`` is a monotonically increasing sequence number assigned by this
    client, so consumers can detect skipped or stale frames.
    ``status`` is the server response code: > 0 for a valid image (JPEG
    length in bytes), NO_NEW_IMAGE, or DISPLAY_OFF.
    """

    image: np.ndarray | None
    captured: float
    server_received: float
    seq: int
    width: int
    height: int
    display_width: int
    display_height: int
    status: int


class ScreenCapture:
    """Continuously captures frames from the device's JPEG server.

    Runs on its own daemon thread. Calls ``frame()`` sends a request and
    waits for the reply as fast as the device can send it; the newest result
    is always available via :meth:`get_latest`. If consumers can't keep up,
    old frames are dropped (bounded buffer of one).

    Only one ADB port forwarding rule is active at a time. It is created on
    first connect and removed when :meth:`stop` or :meth:`close` is called.
    This class also owns the screen server process on the device: it pushes
    and launches it in :meth:`start` and shuts it down in :meth:`stop`, so
    callers never need to start a separate JPEG server.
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
        self._sock: socket.socket | None = None
        self._sock_lock = threading.Lock()
        self._server_process: subprocess.Popen | None = None
        self._server_started = False
        self._capture_fps = 0.0
        self._capture_frame_count = 0
        self._capture_fps_start = time.monotonic()

    def start(self) -> None:
        """Start the capture thread. Idempotent."""
        if self._started:
            return
        self._started = True
        self._stop.clear()
        self._closed.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="capture")
        self._thread.start()

    def stop(self) -> None:
        """Stop the capture thread and release all resources.

        Safe to call multiple times. Removes the ADB port forward, closes
        the active socket and stops the screen server on the device so the
        capture thread cannot remain alive after shutdown.
        """
        self._stop.set()
        self._closed.set()
        # Wake up the socket so a blocking recv returns and the thread exits.
        with self._sock_lock:
            sock = self._sock
            self._sock = None
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                with contextlib.suppress(OSError):
                    sock.close()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)
        self._remove_forward()
        self._stop_device_server()
        self._thread = None
        self._started = False

    def close(self) -> None:
        """Stop the capture thread. Safe to call multiple times."""
        self.stop()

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

    def _remove_forward(self) -> None:
        """Remove the ADB port forwarding rule for this capture instance."""
        if self._port is None:
            return
        with contextlib.suppress(subprocess.SubprocessError, OSError):
            subprocess.run(
                [
                    ADB_PATH,
                    "-s",
                    self.device_serial,
                    "forward",
                    "--remove",
                    f"tcp:{self._port}",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        self._port = None

    def _run(self) -> None:
        """Runs on the capture thread: starts the device screen server if
        needed, then repeatedly asks it for frames as fast as the device can
        send them."""
        while not self._stop.is_set():
            try:
                # Own the screen server lifecycle: the device-side server
                # must be running before a connection can return frames.
                if (
                    self._server_process is None
                    or self._server_process.poll() is not None
                ):
                    if self._server_started:
                        logger.warning(
                            "The screen server on the device stopped; "
                            "restarting it."
                        )
                        self._stop_device_server()
                    self._start_device_server()
                client = self._connect_once()
                try:
                    while not self._stop.is_set():
                        frame = client.frame()
                        # Always assign a unique sequence number, even for
                        # NO_NEW_IMAGE and DISPLAY_OFF responses, so consumers
                        # can detect gaps and staleness.
                        seq = self._next_seq()
                        frame = Frame(
                            image=frame.image,
                            captured=frame.captured,
                            server_received=frame.server_received,
                            seq=seq,
                            width=frame.width,
                            height=frame.height,
                            display_width=frame.display_width,
                            display_height=frame.display_height,
                            status=frame.status,
                        )
                        if frame.status > 0 and frame.image is not None:
                            self._publish(frame)
                            self._update_capture_fps()
                        elif frame.status == DISPLAY_OFF:
                            # Screen off: wait briefly, then try again.
                            self._stop.wait(0.5)
                        # status == NO_NEW_IMAGE: just ask again immediately.
                except (OSError, EOFError, ScreenServerError) as e:
                    if self._stop.is_set():
                        break
                    logger.warning(
                        f"Screen connection lost ({e}); reconnecting..."
                    )
                    time.sleep(0.5)
                finally:
                    with contextlib.suppress(Exception):
                        client.close()
                    with self._sock_lock:
                        if self._sock is not None:
                            with contextlib.suppress(OSError):
                                self._sock.close()
                            self._sock = None
                    client = None
                if not self._stop.is_set():
                    time.sleep(0.1)
            except ScreenServerError as e:
                if self._stop.is_set():
                    break
                logger.warning(
                    f"Screen server error: {e}. Retrying in 1 second..."
                )
                self._stop_device_server()
                if self._stop.wait(1.0):
                    break
            except Exception:
                if not self._stop.is_set():
                    logger.exception("Screen capture thread error")
                    time.sleep(0.5)

    def _update_capture_fps(self) -> None:
        self._capture_frame_count += 1
        now = time.monotonic()
        elapsed = now - self._capture_fps_start
        if elapsed >= 1.0:
            self._capture_fps = self._capture_frame_count / elapsed
            self._capture_frame_count = 0
            self._capture_fps_start = now

    def capture_fps(self) -> float:
        """Return the measured capture frames per second."""
        return self._capture_fps

    def _adb_best_effort(self, *args: str, timeout: float = 5) -> None:
        """Run an adb command during cleanup; failures are only logged."""
        try:
            subprocess.run(
                [ADB_PATH, "-s", self.device_serial, *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as e:
            logger.debug(f"Screen server cleanup adb {args} failed: {e}")

    @staticmethod
    def _log_server_output(process: subprocess.Popen) -> None:
        if process.stdout is None:
            return
        try:
            for line in process.stdout:
                logger.debug(f"Screen server: {line.rstrip()}")
        except (OSError, ValueError):
            # The pipe was closed when the process stopped. That is expected.
            pass

    def _start_device_server(self) -> None:
        """Start the JPEG screen server on the device.

        The server is pushed and run with app_process over adb (the same
        protocol as ``jpeg_screen.JpegScreen``). It must be alive before
        ``_connect_once`` can open a connection through the port forward.
        """
        if self._stop.is_set():
            raise ScreenServerError("Stopped before starting the screen server")
        logger.info(f"Starting the screen server on {self.device_serial}...")
        # A server left by a bot that didn't shut down cleanly still holds
        # the socket name.
        self._adb_best_effort("shell", "pkill -f JpegServer", timeout=10)
        pushed = subprocess.run(
            [
                ADB_PATH,
                "-s",
                self.device_serial,
                "push",
                JPEG_SERVER_PATH,
                REMOTE_PATH,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if pushed.returncode != 0:
            raise ScreenServerError(
                f"Couldn't copy the screen server to the device: "
                f"{pushed.stderr.strip()}"
            )
        command = (
            f"CLASSPATH={REMOTE_PATH} app_process / JpegServer "
            f"{self.width} {self.height} {self.quality}"
        )
        process = subprocess.Popen(
            [ADB_PATH, "-s", self.device_serial, "shell", command],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if self._stop.is_set():
            # stop() ran while the server was launching; don't leak it.
            with contextlib.suppress(OSError):
                process.terminate()
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                process.wait(timeout=5)
            if process.stdout is not None:
                with contextlib.suppress(Exception):
                    process.stdout.close()
            self._adb_best_effort("shell", "pkill -f JpegServer")
            raise ScreenServerError("Stopped while starting the screen server")
        self._server_process = process
        self._server_started = True
        threading.Thread(
            target=self._log_server_output,
            args=(process,),
            daemon=True,
            name="screen-server-log",
        ).start()

    def _stop_device_server(self) -> None:
        """Stop the device-side screen server and its adb shell wrapper."""
        process, self._server_process = self._server_process, None
        started, self._server_started = self._server_started, False
        if process is not None and process.poll() is None:
            with contextlib.suppress(OSError):
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=5)
        if process is not None and process.stdout is not None:
            # While the server runs, a daemon thread drains this pipe; closing
            # it after the process stopped releases the handle.
            with contextlib.suppress(Exception):
                process.stdout.close()
        if started:
            # Terminating adb doesn't always stop the server on the device.
            self._adb_best_effort("shell", "pkill -f JpegServer")

    def _connect_once(self) -> JpegScreenClient:
        """Connect to the screen server. Retries until successful or stopped."""
        attempts = 0
        while not self._stop.is_set():
            process = self._server_process
            if process is not None and process.poll() is not None:
                raise ScreenServerError(
                    "The screen server stopped on the device (its output "
                    "is in the debug log)."
                )
            sock = self._try_connect()
            if sock is not None:
                if attempts:
                    logger.info(
                        f"Connected to the screen server after "
                        f"{attempts} attempt(s)."
                    )
                return sock
            attempts += 1
            if attempts == CONNECT_WARN_ATTEMPTS or attempts % 20 == 0:
                logger.warning(
                    f"Waiting for the screen server on {self.device_serial} "
                    f"({attempts} attempts so far)..."
                )
            self._stop.wait(0.5)
        raise ScreenServerError("Stopped while connecting")

    def _try_connect(self) -> JpegScreenClient | None:
        """Attempt one connection to the screen server."""
        if self._port is None:
            self._port = self._forward_port()
            if self._port is None:
                return None
        sock: socket.socket | None = None
        try:
            sock = socket.create_connection(
                ("127.0.0.1", self._port), timeout=REPLY_TIMEOUT
            )
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._sock_lock:
                if self._stop.is_set():
                    sock.close()
                    return None
                self._sock = sock
            return JpegScreenClient(sock)
        except (OSError, EOFError, ScreenServerError):
            if sock is not None:
                with self._sock_lock:
                    if self._sock is sock:
                        self._sock = None
                with contextlib.suppress(OSError):
                    sock.close()
            return None

    def _forward_port(self) -> int | None:
        """Forward a local port to the device's abstract socket and return the
        local port number. Removes any existing forward first."""
        self._remove_forward()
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


class JpegScreenClient:
    """Asks a running server for frames over a socket. Same protocol as the
    original JpegScreenClient but separated so Capture can own its own
    connection.

    The server reply contains a captured timestamp and a status code, but
    does NOT include a sequence number. The sequence number is assigned by
    ScreenCapture when it publishes the frame.
    """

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
        """Request one frame from the server and return the raw response.

        The returned Frame has ``seq=0``; ScreenCapture assigns the real
        sequence number when it publishes the frame.
        """
        self.sock.sendall(b"f")
        captured_ns, _sent_ns, status = FRAME.unpack(self._read(FRAME.size))
        image = None
        if status > 0:
            data = np.frombuffer(self._read(status), np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR_RGB)
            if image is None:
                raise ScreenServerError("The screen server sent a bad JPEG.")
        elif status in (NO_NEW_IMAGE, DISPLAY_OFF):
            image = None
        else:
            raise ScreenServerError(
                f"The screen server sent an unknown status: {status}"
            )
        return Frame(
            image=image,
            captured=captured_ns / 1e9,
            server_received=time.time(),
            seq=0,
            width=self.size[0],
            height=self.size[1],
            display_width=self.display_size[0],
            display_height=self.display_size[1],
            status=status,
        )

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)
        self.sock.close()

"""Tests that ScreenCapture owns the device-side JPEG screen server.

Regression tests for the Phase 6 bug where the shared capture connected to
``localabstract:jpeg_server`` without ever starting the server on the device,
so no frames ever arrived.
"""

import io
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from clashroyale_noob_bot.capture import (
    REMOTE_PATH,
    ScreenCapture,
    ScreenServerError,
)
from clashroyale_noob_bot.constants.paths import ADB_PATH, JPEG_SERVER_PATH
from clashroyale_noob_bot.emulator import Emulator


class FakeProcess:
    def __init__(self, poll_value: int | None = None) -> None:
        self.stdout = io.StringIO("serving 368x652 at quality 80\n")
        self._poll = poll_value
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self._poll

    def terminate(self) -> None:
        self.terminated = True
        if self._poll is None:
            self._poll = -1

    def kill(self) -> None:
        self.killed = True
        self._poll = -9

    def wait(self, timeout: float | None = None) -> int:
        return 0


class FakeSocket:
    def __init__(self, responses: list[bytes]) -> None:
        self._responses = list(responses)
        self._buffer = b""
        self.closed = False

    def settimeout(self, timeout: float) -> None:
        pass

    def setsockopt(self, level: int, optname: int, value: int) -> None:
        pass

    def sendall(self, data: bytes) -> None:
        pass

    def recv(self, n: int) -> bytes:
        while len(self._buffer) < n and self._responses:
            self._buffer += self._responses.pop(0)
        if not self._buffer:
            raise EOFError("no more responses")
        data, self._buffer = self._buffer[:n], self._buffer[n:]
        return data

    def shutdown(self, how: int) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def _header() -> bytes:
    import struct

    return struct.pack(">4siiiii", b"JPGS", 1, 368, 652, 720, 1280)


def _frame(jpeg: bytes) -> bytes:
    import struct

    return struct.pack(">qqi", 1_000_000_000, 0, len(jpeg)) + jpeg


def _ok_result(stdout: str = "45678") -> MagicMock:
    result = MagicMock()
    result.returncode = 0
    result.stdout = stdout
    result.stderr = ""
    return result


def test_capture_starts_and_stops_device_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []
    popen_calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(args: list[str], **kwargs: object) -> MagicMock:
        commands.append(args)
        return _ok_result()

    process = FakeProcess()

    def fake_popen(
        args: list[str], **kwargs: object
    ) -> FakeProcess:
        popen_calls.append((args, kwargs))
        return process

    monkeypatch.setattr(
        "clashroyale_noob_bot.capture.subprocess.run", fake_run
    )
    monkeypatch.setattr(
        "clashroyale_noob_bot.capture.subprocess.Popen", fake_popen
    )

    capture = ScreenCapture("test-device")
    capture._start_device_server()

    assert capture._server_process is process
    assert capture._server_started
    assert [
        ADB_PATH,
        "-s",
        "test-device",
        "shell",
        "pkill -f JpegServer",
    ] in commands
    assert [
        ADB_PATH,
        "-s",
        "test-device",
        "push",
        JPEG_SERVER_PATH,
        REMOTE_PATH,
    ] in commands
    args, kwargs = popen_calls[0]
    assert args == [
        ADB_PATH,
        "-s",
        "test-device",
        "shell",
        f"CLASSPATH={REMOTE_PATH} app_process / JpegServer 368 652 80",
    ]
    assert kwargs["stdout"] is not None

    capture._stop_device_server()
    assert process.terminated
    assert capture._server_process is None
    assert not capture._server_started
    assert commands[-1] == [
        ADB_PATH,
        "-s",
        "test-device",
        "shell",
        "pkill -f JpegServer",
    ]


def test_start_device_server_raises_when_push_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failed = MagicMock()
    failed.returncode = 1
    failed.stdout = ""
    failed.stderr = "device offline"
    monkeypatch.setattr(
        "clashroyale_noob_bot.capture.subprocess.run",
        lambda *a, **k: failed,
    )
    with pytest.raises(ScreenServerError, match="Couldn't copy the screen server"):
        ScreenCapture("test-device")._start_device_server()


def test_capture_run_starts_server_before_connecting_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, object]] = []
    process = FakeProcess()
    jpeg = b"\xff\xd8\xff\xd9"
    sock = FakeSocket([_header(), _frame(jpeg)])

    def fake_run(args: list[str], **kwargs: object) -> MagicMock:
        return _ok_result()

    def fake_popen(
        args: list[str], **kwargs: object
    ) -> FakeProcess:
        events.append(("popen", args))
        return process

    def fake_connect(
        address: tuple[str, int], timeout: float | None = None
    ) -> FakeSocket:
        events.append(("connect", address))
        return sock

    monkeypatch.setattr(
        "clashroyale_noob_bot.capture.subprocess.run", fake_run
    )
    monkeypatch.setattr(
        "clashroyale_noob_bot.capture.subprocess.Popen", fake_popen
    )
    monkeypatch.setattr(
        "clashroyale_noob_bot.capture.socket.create_connection", fake_connect
    )
    monkeypatch.setattr(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        lambda *a, **k: np.zeros((652, 368, 3), dtype=np.uint8),
    )

    capture = ScreenCapture("test-device")
    capture.start()
    try:
        deadline = time.monotonic() + 5
        frame = None
        while frame is None and time.monotonic() < deadline:
            frame = capture.latest()
            time.sleep(0.01)
    finally:
        capture.stop()

    assert frame is not None
    assert frame.status > 0
    assert [name for name, _ in events] == ["popen", "connect"]
    assert "JpegServer" in events[0][1][-1]
    assert process.terminated
    assert sock.closed
    assert capture._thread is None or not capture._thread.is_alive()


def test_connect_raises_when_device_server_died() -> None:
    capture = ScreenCapture("test-device")
    capture._server_process = FakeProcess(poll_value=1)
    capture._port = 12345
    with pytest.raises(ScreenServerError, match="screen server stopped"):
        capture._connect_once()


def test_emulator_skips_own_jpeg_screen_with_shared_capture() -> None:
    started: list[bool] = []
    with (
        patch.object(
            Emulator, "_get_valid_device_serial", return_value="test-device"
        ),
        patch.object(Emulator, "_check_adb"),
        patch.object(Emulator, "_restart_server"),
        patch.object(Emulator, "_check_android_version"),
        patch.object(Emulator, "_set_display"),
        patch.object(
            Emulator, "_start_jpeg_screen", lambda self: started.append(True)
        ),
    ):
        emulator = Emulator("test-device", screen_capture=MagicMock())
        emulator.close()
    assert started == []

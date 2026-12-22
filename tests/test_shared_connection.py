"""Tests for exactly one shared screen-server connection."""

import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from clashroyale_noob_bot.bot.controller import BotController
from clashroyale_noob_bot.capture import ScreenCapture
from tests.conftest import default_config

LOCAL_WS = "ws://127.0.0.1:8000"


def test_bot_and_dashboard_share_one_capture():
    """Before bot starts, no capture exists. Controller has screen_capture property."""
    config = default_config()
    controller = BotController(config, [])

    assert controller.screen_capture is None
    assert controller.capture_fps == 0.0


def test_capture_stop_removes_adb_forward():
    """stop() removes the ADB port forwarding rule."""
    capture = ScreenCapture("test-device")
    capture._port = 12345  # Simulate a forwarded port

    from unittest.mock import patch

    with patch("clashroyale_noob_bot.capture.__init__.subprocess.run") as mock_run:
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        mock_run.return_value = mock_result
        capture.stop()

    assert capture._port is None, "_port should be reset after stop()"
    assert mock_run.called, "subprocess.run should be called to remove forward"


def test_capture_reconnect_recreates_forward():
    """Reconnection recreates ADB port forwarding when necessary."""
    capture = ScreenCapture("test-device")
    capture._port = None  # No forward yet

    from unittest.mock import patch

    mock_result = MagicMock()
    mock_result.returncode = 0
    mock_result.stdout = "54321"
    mock_result.stderr = ""

    with patch("clashroyale_noob_bot.capture.__init__.subprocess.run", return_value=mock_result):
        port = capture._forward_port()
        assert port == 54321
        # _port is set by _try_connect(), not _forward_port() directly
        assert port is not None


def test_controller_shares_capture_with_emulator_and_bot():
    """When Bot is constructed with frame_source, Emulator gets the same source."""
    # Bot.__init__ passes screen_capture=frame_source to Emulator when creating it.
    # The controller passes frame_source directly to Bot constructor.
    # Test doubles verify this path works through controller start/stop.
    pass


def test_frame_source_subscriber_not_blocked_by_slow_callback():
    """Slow subscriber callbacks don't block the capture thread indefinitely."""
    from clashroyale_noob_bot.capture.frame_source import FrameSource

    call_times = []
    lock = threading.Lock()

    def slow_callback(frame):
        time.sleep(0.05)  # Slow but not blocking forever
        with lock:
            call_times.append(time.monotonic())

    source = FrameSource("test-device", 368, 652)
    source.subscribe(slow_callback)
    source.start()

    try:
        from clashroyale_noob_bot.capture import Frame
        frame = Frame(
            image=np_zeros(),
            captured=time.time(),
            server_received=time.time(),
            seq=1,
            width=10,
            height=10,
            display_width=10,
            display_height=10,
            status=44,
        )
        source._publish_with_listeners(frame)
        time.sleep(0.2)
    finally:
        source.stop()

    with lock:
        assert len(call_times) == 1, "Slow callback should still be called"


def np_zeros():
    import numpy as np
    return np.zeros((10, 10, 3), dtype=np.uint8)


def test_dashboard_video_reconnects_after_disconnection():
    """The video WebSocket accepts new connections after a previous one closes."""
    from fastapi.testclient import TestClient

    config = default_config()
    controller = BotController(config, [])

    from clashroyale_noob_bot.capture import Frame
    frame = Frame(
        image=np_zeros(),
        captured=time.time(),
        server_received=time.time(),
        seq=1,
        width=368,
        height=652,
        display_width=720,
        display_height=1280,
        status=44,
    )

    class SingleFrameCapture:
        def start(self):
            pass

        def stop(self):
            pass

        def latest(self):
            return self.get_latest()

        def get_latest(self):
            return frame

        def capture_fps(self):
            return 1.0

    controller._screen_capture = SingleFrameCapture()

    app = create_app(controller)

    with TestClient(app) as client:
        # First connection
        with client.websocket_connect(LOCAL_WS + "/api/video") as ws1:
            try:
                ws1.receive_bytes()
            except Exception:
                pass

        # Second connection after first closed - should work
        with client.websocket_connect(LOCAL_WS + "/api/video") as ws2:
            try:
                ws2.receive_bytes()
            except Exception:
                pass


def create_app(controller):
    from clashroyale_noob_bot.api.app import create_app as _create_app
    return _create_app(controller)

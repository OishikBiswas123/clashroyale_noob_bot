"""Tests for the /api/video WebSocket endpoint."""

import json
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from clashroyale_noob_bot.api.app import create_app
from clashroyale_noob_bot.bot.controller import BotController
from clashroyale_noob_bot.capture import Frame
from tests.conftest import default_config

LOCAL_WS = "ws://127.0.0.1:8000"


def make_capture_frame(seq, captured_ts, image=None):
    """Create a Frame with given seq and captured timestamp."""
    if image is None:
        image = np.zeros((652, 368, 3), dtype=np.uint8)
    return Frame(
        image=image,
        captured=captured_ts,
        server_received=time.time(),
        seq=seq,
        width=368,
        height=652,
        display_width=720,
        display_height=1280,
        status=44,
    )


class FakeScreenCapture:
    """A fake ScreenCapture for testing the video WebSocket."""

    def __init__(self, frames=None):
        self.frames = frames or []
        self._index = 0
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def latest(self):
        """Alias for get_latest()."""
        return self.get_latest()

    def get_latest(self):
        if self._index < len(self.frames):
            f = self.frames[self._index]
            self._index += 1
            return f
        return None

    def capture_fps(self):
        return 10.0


def test_video_websocket_transmits_multiple_frames():
    """The /api/video WebSocket sends frames with increasing sequence numbers."""
    config = default_config()
    controller = BotController(config, [])

    frames = [
        make_capture_frame(seq=1, captured_ts=100.0),
        make_capture_frame(seq=2, captured_ts=200.0),
        make_capture_frame(seq=3, captured_ts=300.0),
    ]
    fake_capture = FakeScreenCapture(frames)
    controller._screen_capture = fake_capture

    app = create_app(controller)

    with TestClient(app) as client:
        with client.websocket_connect(LOCAL_WS + "/api/video") as ws:
            received = []
            # Collect up to 3 frames, with timeout via receive
            for _ in range(10):
                try:
                    data = ws.receive_bytes()
                except Exception:
                    break
                if not data:
                    break
                header_len = (data[0] << 8) | data[1]
                header = json.loads(data[2:2 + header_len])
                received.append(header)
                if len(received) >= 3:
                    break

    assert len(received) >= 3, f"Expected at least 3 frames, got {len(received)}"
    seqs = [r["seq"] for r in received]
    assert seqs == sorted(seqs), f"Frame seqs not increasing: {seqs}"
    assert len(set(seqs)) == len(seqs), f"Duplicate seqs: {seqs}"
    assert all("capture_ts" in r for r in received)
    assert all("server_received_ts" in r for r in received)
    assert all("jpeg_len" in r for r in received)
    assert all("width" in r and "height" in r for r in received)


def test_video_websocket_no_capture_returns_error():
    """The /api/video WebSocket closes with an error if no capture is running."""
    config = default_config()
    controller = BotController(config, [])
    # _screen_capture is None by default

    app = create_app(controller)

    with TestClient(app) as client:
        with client.websocket_connect(LOCAL_WS + "/api/video") as ws:
            # Server should close with code 1011
            with pytest.raises(Exception):
                ws.receive_bytes()


def test_video_websocket_has_capture_and_inference_fps():
    """The controller exposes capture_fps and inference_fps metrics."""
    config = default_config()
    controller = BotController(config, [])

    assert controller.capture_fps == 0.0
    assert controller.inference_fps == 0.0
    assert controller.last_inference_duration is None

    fake_capture = MagicMock()
    fake_capture.capture_fps.return_value = 15.5
    controller._screen_capture = fake_capture
    assert controller.capture_fps == 15.5


def test_video_websocket_does_not_use_mono_ts():
    """The video header uses server_received_ts, not transmission-time mono_ts."""
    config = default_config()
    controller = BotController(config, [])
    frames = [make_capture_frame(seq=1, captured_ts=100.0)]
    fake_capture = FakeScreenCapture(frames)
    controller._screen_capture = fake_capture

    app = create_app(controller)

    with TestClient(app) as client:
        with client.websocket_connect(LOCAL_WS + "/api/video") as ws:
            data = ws.receive_bytes()
            header_len = (data[0] << 8) | data[1]
            header = json.loads(data[2:2 + header_len])

    assert "server_received_ts" in header
    assert "mono_ts" not in header, "mono_ts should not be in the header"
    assert header["capture_ts"] == 100.0

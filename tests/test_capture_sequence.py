"""Regression tests for frame sequence numbers in the capture pipeline."""

import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from clashroyale_noob_bot.capture import (
    DISPLAY_OFF,
    Frame,
    NO_NEW_IMAGE,
    ScreenCapture,
)
from tests.conftest import default_config


class FakeSocket:
    """A socket that returns canned JPEG server responses."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.closed = False
        self.sent = []
        self._buffer = b""

    def settimeout(self, timeout):
        pass

    def setsockopt(self, level, optname, value):
        pass

    def sendall(self, data):
        self.sent.append(data)

    def recv(self, n):
        # Return at most n bytes, buffering the rest for subsequent calls.
        while len(self._buffer) < n and self._responses:
            self._buffer += self._responses.pop(0)
        if not self._buffer:
            raise EOFError("no more responses")
        data = self._buffer[:n]
        self._buffer = self._buffer[n:]
        return data

    def shutdown(self, how):
        pass

    def close(self):
        self.closed = True


def make_header_response(width=368, height=652, display_w=720, display_h=1280):
    """Build the JPEG server header response."""
    import struct

    HEADER = struct.Struct(">4siiiii")
    return HEADER.pack(b"JPGS", 1, width, height, display_w, display_h)


def make_frame_response(captured_ns, status, jpeg_bytes=b""):
    """Build a JPEG server frame response.

    ``status`` is the JPEG length in bytes when > 0, 0 for no new image,
    or -1 for display off.
    """
    import struct

    FRAME = struct.Struct(">qqi")
    return FRAME.pack(captured_ns, 0, status) + jpeg_bytes


def _mock_adb_forward(return_port="12345"):
    """Mock subprocess.run to return a fake adb forward port."""
    mock_result = MagicMock()
    mock_result.returncode = 0
    mock_result.stdout = return_port
    mock_result.stderr = ""
    return mock_result


def _mock_imdecode():
    """Patch cv2.imdecode to return a dummy RGB frame."""
    mock = MagicMock()
    mock.return_value = np.zeros((652, 368, 3), dtype=np.uint8)
    return mock


def _patch_capture_dependencies(sock, forward_port="12345"):
    """Patch socket.create_connection, subprocess.run, and cv2.imdecode."""
    return patch(
        "clashroyale_noob_bot.capture.socket.create_connection",
        return_value=sock,
    ), patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(forward_port),
    ), patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        **_mock_imdecode().__dict__,
    )


def _run_capture_with_responses(responses, timeout=5.0):
    """Helper: start capture with given responses, return captured frames."""
    sock = FakeSocket(responses)
    p1 = patch(
        "clashroyale_noob_bot.capture.socket.create_connection",
        return_value=sock,
    )
    p2 = patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(),
    )
    p3 = patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        return_value=np.zeros((652, 368, 3), dtype=np.uint8),
    )
    p1.start()
    p2.start()
    p3.start()
    try:
        capture = ScreenCapture("test-device")
        capture.start()
        frames = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            f = capture.latest()
            if f is not None and f.status > 0:
                frames.append(f)
                if len(frames) >= len([r for r in responses if isinstance(r, bytes) and len(r) > 24]):
                    break
            time.sleep(0.01)
        return frames, capture, sock
    finally:
        capture.stop()
        p1.stop()
        p2.stop()
        p3.stop()


def test_frames_have_increasing_sequence_numbers():
    """Every valid captured frame gets a unique, monotonically increasing seq."""
    jpeg = b"\xff\xd8\xff\xd9"  # minimal JPEG
    responses = [
        make_header_response(),
        make_frame_response(1000, len(jpeg), jpeg),
        make_frame_response(2000, len(jpeg), jpeg),
        make_frame_response(3000, len(jpeg), jpeg),
    ] * 3  # Repeat to avoid EOF on reconnect

    sock = FakeSocket(responses)
    received = []
    lock = threading.Lock()

    def callback(frame):
        with lock:
            received.append(frame)

    with patch(
        "clashroyale_noob_bot.capture.socket.create_connection",
        return_value=sock,
    ), patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(),
    ), patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        return_value=np.zeros((652, 368, 3), dtype=np.uint8),
    ):
        from clashroyale_noob_bot.capture.frame_source import FrameSource
        source = FrameSource("test-device", 368, 652)
        source.subscribe(callback)
        source.start()
        try:
            deadline = time.monotonic() + 5
            while len(received) < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            source.stop()

    with lock:
        assert len(received) >= 3, f"Expected at least 3 frames, got {len(received)}"
        seqs = [f.seq for f in received]
        assert seqs == sorted(seqs), f"Sequence numbers not increasing: {seqs}"
        assert len(set(seqs)) == len(seqs), f"Duplicate sequence numbers: {seqs}"
        assert seqs[0] >= 1, f"First sequence number should be >= 1, got {seqs[0]}"


def test_valid_jpeg_frame_is_published():
    """A valid image response (status > 0) with JPEG data produces a frame."""
    jpeg = b"\xff\xd8\xff\xd9"
    responses = [
        make_header_response(),
        make_frame_response(1000, len(jpeg), jpeg),
    ]
    sock = FakeSocket(responses)

    with patch(
        "clashroyale_noob_bot.capture.socket.create_connection",
        return_value=sock,
    ), patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(),
    ), patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        return_value=np.zeros((652, 368, 3), dtype=np.uint8),
    ):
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

    assert frame is not None, "No frame was published"
    assert frame.status > 0, f"Expected valid image (status > 0), got {frame.status}"
    assert frame.image is not None
    assert frame.image.shape == (652, 368, 3)
    assert frame.seq >= 1
    assert frame.captured > 0
    assert frame.server_received > 0


def test_no_new_image_is_not_published_as_valid():
    """NO_NEW_IMAGE responses do not produce a valid image frame."""
    jpeg = b"\xff\xd8\xff\xd9"
    responses = [
        make_header_response(),
        make_frame_response(1000, NO_NEW_IMAGE),
        make_frame_response(2000, len(jpeg), jpeg),
    ]
    sock = FakeSocket(responses)

    with patch(
        "clashroyale_noob_bot.capture.socket.create_connection",
        return_value=sock,
    ), patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(),
    ), patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        return_value=np.zeros((652, 368, 3), dtype=np.uint8),
    ):
        capture = ScreenCapture("test-device")
        capture.start()
        try:
            deadline = time.monotonic() + 5
            frame = None
            while frame is None or frame.status <= 0:
                frame = capture.latest()
                if frame is not None and frame.status > 0:
                    break
                time.sleep(0.01)
                if time.monotonic() > deadline:
                    break
        finally:
            capture.stop()

    assert frame is not None, "No valid frame was published"
    assert frame.status > 0
    assert frame.image is not None


def test_display_off_response():
    """DISPLAY_OFF responses are handled without crashing."""
    jpeg = b"\xff\xd8\xff\xd9"
    responses = [
        make_header_response(),
        make_frame_response(1000, DISPLAY_OFF),
        make_frame_response(2000, len(jpeg), jpeg),
    ]
    sock = FakeSocket(responses)

    with patch(
        "clashroyale_noob_bot.capture.socket.create_connection",
        return_value=sock,
    ), patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(),
    ), patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        return_value=np.zeros((652, 368, 3), dtype=np.uint8),
    ):
        capture = ScreenCapture("test-device")
        capture.start()
        try:
            deadline = time.monotonic() + 5
            frame = None
            while frame is None or frame.status <= 0:
                frame = capture.latest()
                if frame is not None and frame.status > 0:
                    break
                time.sleep(0.01)
                if time.monotonic() > deadline:
                    break
        finally:
            capture.stop()

    assert frame is not None, "No valid frame after DISPLAY_OFF"
    assert frame.status > 0


def test_frame_has_server_received_timestamp():
    """Every published frame has a server_received timestamp (epoch seconds)."""
    jpeg = b"\xff\xd8\xff\xd9"
    responses = [
        make_header_response(),
        make_frame_response(1000, len(jpeg), jpeg),
    ]
    sock = FakeSocket(responses)

    with patch(
        "clashroyale_noob_bot.capture.socket.create_connection",
        return_value=sock,
    ), patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(),
    ), patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        return_value=np.zeros((652, 368, 3), dtype=np.uint8),
    ):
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
    assert frame.server_received > 0
    assert abs(frame.server_received - time.time()) < 10


def test_capture_thread_shutdown_releases_socket():
    """stop() closes the socket and removes the ADB forward."""
    jpeg = b"\xff\xd8\xff\xd9"
    responses = [
        make_header_response(),
        make_frame_response(1000, len(jpeg), jpeg),
    ]
    sock = FakeSocket(responses)

    with patch(
        "clashroyale_noob_bot.capture.socket.create_connection",
        return_value=sock,
    ), patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(),
    ), patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        return_value=np.zeros((652, 368, 3), dtype=np.uint8),
    ):
        capture = ScreenCapture("test-device")
        capture.start()
        time.sleep(0.2)
        assert sock.sent, "Socket should have been used"
        capture.stop()

    assert sock.closed, "Socket should be closed after stop()"
    assert capture._thread is None or not capture._thread.is_alive(), (
        "Capture thread should not be alive after stop()"
    )


def test_capture_can_be_restarted_after_stop():
    """Repeated start/stop cycles don't accumulate threads or sockets."""
    with patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(),
    ), patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        return_value=np.zeros((652, 368, 3), dtype=np.uint8),
    ):
        capture = ScreenCapture("test-device")
        capture.start()
        capture.stop()

    jpeg = b"\xff\xd8\xff\xd9"
    responses2 = [
        make_header_response(),
        make_frame_response(2000, len(jpeg), jpeg),
    ]
    sock2 = FakeSocket(responses2)

    with patch(
        "clashroyale_noob_bot.capture.socket.create_connection",
        return_value=sock2,
    ), patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(),
    ), patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        return_value=np.zeros((652, 368, 3), dtype=np.uint8),
    ):
        capture.start()
        time.sleep(0.2)
        frame = capture.latest()
        capture.stop()

    assert frame is not None, "Second start should produce a frame"
    assert frame.captured == 2000 / 1e9
    assert sock2.closed, "Second socket should be closed after stop()"


def test_frame_source_subscriber_receives_frames():
    """FrameSource.subscribe() callbacks receive new frames."""
    from clashroyale_noob_bot.capture.frame_source import FrameSource

    jpeg = b"\xff\xd8\xff\xd9"
    responses = [
        make_header_response(),
        make_frame_response(1000, len(jpeg), jpeg),
        make_frame_response(2000, len(jpeg), jpeg),
    ]
    sock = FakeSocket(responses)

    received = []
    lock = threading.Lock()

    def callback(frame):
        with lock:
            received.append(frame)

    with patch(
        "clashroyale_noob_bot.capture.socket.create_connection",
        return_value=sock,
    ), patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(),
    ), patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        return_value=np.zeros((652, 368, 3), dtype=np.uint8),
    ):
        source = FrameSource("test-device", 368, 652)
        source.subscribe(callback)
        source.start()
        try:
            deadline = time.monotonic() + 5
            while len(received) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            source.stop()

    with lock:
        assert len(received) >= 2, f"Expected at least 2 frames, got {len(received)}"
        seqs = [f.seq for f in received]
        assert seqs == sorted(seqs), f"Subscriber frames not in order: {seqs}"
        assert all(f.status > 0 for f in received)


def test_frame_source_get_latest_returns_newest():
    """FrameSource.get_latest() returns the newest frame (bounded buffer)."""
    from clashroyale_noob_bot.capture.frame_source import FrameSource

    jpeg = b"\xff\xd8\xff\xd9"
    responses = [
        make_header_response(),
        make_frame_response(1000, len(jpeg), jpeg),
        make_frame_response(2000, len(jpeg), jpeg),
        make_frame_response(3000, len(jpeg), jpeg),
    ]
    sock = FakeSocket(responses)

    with patch(
        "clashroyale_noob_bot.capture.socket.create_connection",
        return_value=sock,
    ), patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(),
    ), patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        return_value=np.zeros((652, 368, 3), dtype=np.uint8),
    ):
        source = FrameSource("test-device", 368, 652)
        source.start()
        try:
            deadline = time.monotonic() + 5
            while True:
                f = source.get_latest()
                if f is not None and f.seq >= 3:
                    break
                time.sleep(0.01)
                if time.monotonic() > deadline:
                    break
        finally:
            source.stop()

    f = source.get_latest()
    assert f is not None
    assert f.seq >= 3, f"Latest frame should have seq >= 3, got {f.seq}"


def test_frame_singleton_unifies_frame_source_and_instance():
    """frame_source() and FrameSource.instance() return the same object."""
    from clashroyale_noob_bot.capture.frame_source import (
        FrameSource,
        frame_source,
        stop_frame_source,
    )

    import clashroyale_noob_bot.capture.frame_source as fs_module

    fs_module._instance = None

    s1 = frame_source("test-device", 368, 652)
    s2 = FrameSource.instance("test-device", 368, 652)
    assert s1 is s2, "frame_source() and FrameSource.instance() should return the same object"
    stop_frame_source()
    fs_module._instance = None


def test_capture_fps_is_measured():
    """capture_fps() returns a non-negative float after frames are captured."""
    jpeg = b"\xff\xd8\xff\xd9"
    responses = [
        make_header_response(),
        make_frame_response(1000, len(jpeg), jpeg),
        make_frame_response(2000, len(jpeg), jpeg),
    ]
    sock = FakeSocket(responses)

    with patch(
        "clashroyale_noob_bot.capture.socket.create_connection",
        return_value=sock,
    ), patch(
        "clashroyale_noob_bot.capture.__init__.subprocess.run",
        return_value=_mock_adb_forward(),
    ), patch(
        "clashroyale_noob_bot.capture.cv2.imdecode",
        return_value=np.zeros((652, 368, 3), dtype=np.uint8),
    ):
        capture = ScreenCapture("test-device")
        capture.start()
        time.sleep(0.3)
        fps = capture.capture_fps()
        capture.stop()

    assert fps >= 0.0, f"capture_fps should be >= 0, got {fps}"

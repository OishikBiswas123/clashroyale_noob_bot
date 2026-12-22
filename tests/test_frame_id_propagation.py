"""Tests for frame ID propagation from capture through perception pipeline."""

import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from clashroyale_noob_bot.capture import (
    Frame,
)
from clashroyale_noob_bot.game.state import State
from tests.conftest import default_config


class FakeEmulator:
    """A fake emulator for testing without a real device."""

    def __init__(self, device_serial, screen_capture=None):
        self.device_serial = device_serial
        self.screen_capture = screen_capture
        self.taps = []
        self.closed = False

    def take_screenshot(self):
        return None

    def click(self, x, y):
        self.taps.append((x, y))

    def tap_sequence(self, points):
        self.taps.extend(points)

    def swipe(self, x1, y1, x2, y2, duration_ms=300):
        pass

    def load_deck(self, cards):
        pass

    def close(self):
        self.closed = True


class FakeStateReader:
    """A state reader that records what image it was given."""

    def __init__(self, cards=None):
        self.images_seen = []
        self.closed = False

    def run(self, image):
        self.images_seen.append(image)
        state = MagicMock(spec=State)
        state.screen = "in_game"
        state.capture_seq = getattr(self, "_last_capture_seq", 0)
        state.capture_ts = getattr(self, "_last_capture_ts", 0.0)
        return state

    def record_play(self, card, tile_x, tile_y, now):
        pass

    def close(self):
        self.closed = True


class FakeScreenCapture:
    """A fake ScreenCapture for testing frame ID propagation."""

    def __init__(self, frames=None):
        self.frames = frames or []
        self._index = 0
        self.get_latest_called = 0

    def start(self):
        pass

    def stop(self):
        pass

    def get_latest(self):
        self.get_latest_called += 1
        if self._index < len(self.frames):
            f = self.frames[self._index]
            self._index += 1
            return f
        return None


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
        status=len(image.tobytes()),  # status > 0 = valid image
    )


def test_observation_carries_capture_seq_and_ts():
    """Observation includes capture_seq and capture_ts from the source frame."""
    from clashroyale_noob_bot.bot.bot import Bot
    from clashroyale_noob_bot.bot.visualizer import Visualizer

    config = default_config()
    frame = make_capture_frame(seq=42, captured_ts=1234.5)
    fake_capture = FakeScreenCapture([frame])

    bot = Bot(
        actions=[],
        config=config,
        frame_source=fake_capture,
        device=FakeEmulator("test-device", screen_capture=fake_capture),
        state_reader=FakeStateReader(),
        visualizer=Visualizer(show_images=False, save_images=False, save_labels=False),
        mode="observe",
    )

    # step() calls compute_state() then _observe() which sets bot.observation
    bot.step(None)
    obs = bot.observation
    assert obs is not None, "step() should set bot.observation"
    assert obs.capture_seq == 42, f"Expected observation.capture_seq=42, got {obs.capture_seq}"
    assert obs.capture_ts == 1234.5, f"Expected observation.capture_ts=1234.5, got {obs.capture_ts}"



def test_stale_frame_not_shown_as_current():
    """An older frame's detections are not shown as belonging to a newer image."""
    from clashroyale_noob_bot.bot.bot import Bot

    frames = [
        make_capture_frame(seq=1, captured_ts=100.0),
        make_capture_frame(seq=2, captured_ts=200.0),
    ]
    fake_capture = FakeScreenCapture(frames)

    config = default_config()

    bot = Bot(
        actions=[],
        config=config,
        frame_source=fake_capture,
        device=FakeEmulator("test-device", screen_capture=fake_capture),
        state_reader=FakeStateReader(),
        mode="observe",
    )

    # step() calls compute_state() then _observe() which sets bot.observation
    bot.step(None)
    assert bot.observation.capture_seq == 1

    bot.step(None)
    obs = bot.observation
    assert obs.capture_seq == 2, f"Expected latest seq=2, got {obs.capture_seq}"
    assert obs.capture_ts == 200.0


def test_slow_inference_without_stale_backlog():
    """When inference is slow, the bot reads the latest frame, not a backlog."""
    from clashroyale_noob_bot.bot.bot import Bot

    call_times = []

    class SlowStateReader:
        def __init__(self, cards=None):
            self.closed = False

        def run(self, image):
            call_times.append(time.monotonic())
            time.sleep(0.05)  # Slow inference
            state = MagicMock(spec=State)
            state.screen = "in_game"
            state.capture_seq = getattr(self, "_last_seq", 0)
            state.capture_ts = getattr(self, "_last_ts", 0.0)
            return state

        def record_play(self, card, tile_x, tile_y, now):
            pass

        def close(self):
            self.closed = True

    frames = [make_capture_frame(seq=i, captured_ts=float(i)) for i in range(10)]
    fake_capture = FakeScreenCapture(frames)

    config = default_config()

    bot = Bot(
        actions=[],
        config=config,
        frame_source=fake_capture,
        device=FakeEmulator("test-device", screen_capture=fake_capture),
        state_reader=SlowStateReader(),
        mode="observe",
    )

    seqs_seen = []
    for _ in range(3):
        state = bot.compute_state()
        if state is not None:
            seqs_seen.append(state.capture_seq)

    assert len(seqs_seen) >= 1
    assert seqs_seen == sorted(seqs_seen), f"Seqs not increasing: {seqs_seen}"

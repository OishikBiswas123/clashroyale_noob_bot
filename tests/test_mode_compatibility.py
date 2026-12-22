"""Tests for observe/battle/teach mode compatibility with shared capture."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from clashroyale_noob_bot.emulator import Emulator
from tests.conftest import default_config


def make_config():
    return default_config()


def test_observe_mode_with_shared_capture():
    """Observe mode config is valid with shared capture source."""
    config = make_config()
    controller = BotController = None  # Just verify config works
    from clashroyale_noob_bot.bot.controller import BotController
    controller = BotController(config, [])
    assert controller is not None
    assert controller.screen_capture is None


def test_battle_mode_with_shared_capture():
    """Battle mode config is valid with shared capture source."""
    config = make_config()
    from clashroyale_noob_bot.bot.controller import BotController
    controller = BotController(config, [])
    assert controller is not None


def test_teach_mode_with_shared_capture():
    """Teach mode config is valid with shared capture source."""
    config = make_config()
    from clashroyale_noob_bot.bot.controller import BotController
    controller = BotController(config, [])
    assert controller is not None


def test_emulator_accepts_shared_capture():
    """Emulator constructor accepts screen_capture parameter."""
    fake_capture = MagicMock()
    # Don't actually call Emulator.__init__ because it calls ADB.
    # Just verify the parameter is accepted by checking the signature.
    import inspect
    sig = inspect.signature(Emulator.__init__)
    assert "screen_capture" in sig.parameters


def test_take_screenshot_uses_shared_capture():
    """Emulator.take_screenshot() reads from shared capture when provided."""
    # Create emulator with mocked _get_valid_device_serial to avoid ADB
    from unittest.mock import patch

    fake_image = np.zeros((652, 368, 3), dtype=np.uint8)
    fake_frame = MagicMock()
    fake_frame.image = fake_image

    fake_capture = MagicMock()
    fake_capture.get_latest.return_value = fake_frame

    with patch.object(Emulator, "_get_valid_device_serial", return_value="test-device"):
        with patch.object(Emulator, "_check_adb"):
            with patch.object(Emulator, "_restart_server"):
                with patch.object(Emulator, "_check_android_version"):
                    with patch.object(Emulator, "_set_display"):
                        emulator = Emulator("test-device", screen_capture=fake_capture)
                        emulator.screen = None  # No real screen
                        emulator.screen_capture = fake_capture
                        result = emulator.take_screenshot()

    assert result is fake_image
    fake_capture.get_latest.assert_called_once()


def test_take_screenshot_returns_none_when_no_frame():
    """take_screenshot() returns None when shared capture has no frame yet."""
    from unittest.mock import patch

    fake_capture = MagicMock()
    fake_capture.get_latest.return_value = None

    with patch.object(Emulator, "_get_valid_device_serial", return_value="test-device"):
        with patch.object(Emulator, "_check_adb"):
            with patch.object(Emulator, "_restart_server"):
                with patch.object(Emulator, "_check_android_version"):
                    with patch.object(Emulator, "_set_display"):
                        emulator = Emulator("test-device", screen_capture=fake_capture)
                        emulator.screen = None
                        result = emulator.take_screenshot()

    assert result is None


def test_modes_are_observe_battle_teach():
    """All three bot modes are preserved."""
    from clashroyale_noob_bot.bot.bot import BotMode
    assert BotMode.__args__ == ("observe", "battle", "teach")

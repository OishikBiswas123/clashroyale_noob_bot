import os
from collections.abc import Callable, Iterable

import pytest

from clashroyale_noob_bot.config import Config, load_config
from clashroyale_noob_bot.game import ScreenName, State
from clashroyale_noob_bot.game.cards import Card
from clashroyale_noob_bot.game.timer import Timer
from clashroyale_noob_bot.game.towers import Tower, Towers
from clashroyale_noob_bot.game.units import (
    Position,
    Unit,
    UnitDetection,
    Units,
)

type StateFactory = Callable[..., State]
type UnitFactory = Callable[..., UnitDetection]


def make_unit(
    tile_x: int, tile_y: int, unit: Unit = Units.KNIGHT
) -> UnitDetection:
    return UnitDetection(unit, Position(1.0, tile_x, tile_y))


def make_state(
    *,
    allies: Iterable[UnitDetection] = (),
    enemies: Iterable[UnitDetection] = (),
    elixir: int = 5,
    left_enemy_hp: float = 1.0,
    right_enemy_hp: float = 1.0,
    left_ally_hp: float = 1.0,
    right_ally_hp: float = 1.0,
    cards: Iterable[Card | None] = (),
    ready: Iterable[int] = (),
    screen: ScreenName = ScreenName.IN_GAME,
    timer: Timer | None = None,
) -> State:
    towers = Towers(
        left_enemy_princess=Tower(hp=left_enemy_hp),
        right_enemy_princess=Tower(hp=right_enemy_hp),
        left_ally_princess=Tower(hp=left_ally_hp),
        right_ally_princess=Tower(hp=right_ally_hp),
    )
    return State(
        allies=list(allies),
        enemies=list(enemies),
        elixir=elixir,
        towers=towers,
        timer=timer if timer is not None else Timer(),
        cards=list(cards),
        ready=list(ready),
        screen=screen,
    )


@pytest.fixture
def state_factory() -> StateFactory:
    return make_state


@pytest.fixture
def unit_factory() -> UnitFactory:
    return make_unit


def default_config() -> Config:
    """The shipped default settings, ignoring any local config.yaml."""
    return load_config(user_config_path=os.devnull + ".missing")


@pytest.fixture(autouse=True)
def _no_real_device_server(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Keep tests from touching the real device's screen server.

    The capture transport tests in ``test_capture_sequence.py`` and
    ``test_screen_server_lifecycle.py`` replace the adb/socket layer
    themselves, so they need the real methods.
    """
    if request.node.path.name in {
        "test_capture_sequence.py",
        "test_screen_server_lifecycle.py",
    }:
        return
    from clashroyale_noob_bot.capture import ScreenCapture

    monkeypatch.setattr(ScreenCapture, "_start_device_server", lambda self: None)
    monkeypatch.setattr(ScreenCapture, "_stop_device_server", lambda self: None)
    monkeypatch.setattr(ScreenCapture, "_try_connect", lambda self: None)

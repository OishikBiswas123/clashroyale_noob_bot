"""Bot modes (observe / battle / teach), mode API and Copy Deck."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any, ClassVar, Never

import numpy as np
import pytest
from fastapi.testclient import TestClient

import clashroyale_noob_bot.bot.controller as controller_module
from clashroyale_noob_bot.api import EventHub, create_app
from clashroyale_noob_bot.bot.bot import Bot, ObservationCallback
from clashroyale_noob_bot.bot.controller import BotController
from clashroyale_noob_bot.detectors.deck_screen import DeckReadResult
from clashroyale_noob_bot.game import Cards, ScreenName, Screens
from tests.conftest import default_config, make_state
from tests.test_bot_lifecycle import (
    FakeEmulator,
    FakeStateReader,
    FakeVisualizer,
    make_config,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from clashroyale_noob_bot.actions.generic.action import Action
    from clashroyale_noob_bot.bot.visualizer import FrameCallback
    from clashroyale_noob_bot.config import Config
    from clashroyale_noob_bot.game.state import State

LOCAL = "http://127.0.0.1:8000"


class CountingPolicy:
    def __init__(self) -> None:
        self.calls = 0

    def choose(self, state: State) -> None:
        self.calls += 1
        return


class TapRecorder:
    def __init__(self) -> None:
        self.clicks: list[tuple[float, float]] = []

    def click(self, x: float, y: float) -> None:
        self.clicks.append((x, y))

    def load_deck(self, cards: Sequence[Any]) -> None:
        pass

    def close(self) -> None:
        pass


def _make_bot(
    mode: str, *, auto_start: bool = False
) -> tuple[Bot, CountingPolicy]:
    config = make_config()
    config.bot.auto_start_game = auto_start
    policy = CountingPolicy()
    bot = Bot(
        [type("A", (), {"CARD": Cards.KNIGHT})],
        config,
        device=TapRecorder(),  # type: ignore[arg-type]
        state_reader=FakeStateReader(),  # type: ignore[arg-type]
        visualizer=FakeVisualizer(),  # type: ignore[arg-type]
        policy=policy,  # type: ignore[arg-type]
    )
    bot.mode = mode  # type: ignore[assignment]
    return bot, policy


def test_observe_mode_never_calls_the_builtin_policy() -> None:
    bot, policy = _make_bot("observe")
    bot._handle_game_step(make_state())
    assert policy.calls == 0


def test_battle_mode_calls_the_builtin_policy() -> None:
    bot, policy = _make_bot("battle")
    bot._handle_game_step(make_state())
    assert policy.calls == 1


def test_teach_mode_calls_the_teach_hook_and_never_policy() -> None:
    bot, policy = _make_bot("teach")
    seen: list[State] = []
    bot.on_teach_frame = seen.append
    state = make_state()
    bot._handle_game_step(state)
    assert policy.calls == 0
    assert seen == [state]


def test_observe_and_teach_wait_in_the_lobby_even_with_auto_start() -> None:
    for mode in ("observe", "teach"):
        bot, policy = _make_bot(mode, auto_start=True)
        taps: list[tuple[float, float]] = []
        waits: list[str] = []
        bot.emulator.click = lambda x, y, taps=taps: taps.append((x, y))  # type: ignore[method-assign]
        bot._log_and_wait = lambda prefix, delay, waits=waits: waits.append(
            prefix
        )  # type: ignore[method-assign]
        bot.compute_state = lambda: make_state(screen=ScreenName.LOBBY)  # type: ignore[method-assign]
        bot.step(None)
        assert taps == [], mode
        assert waits, mode
        assert policy.calls == 0


def test_battle_mode_still_taps_lobby_with_auto_start() -> None:
    bot, _ = _make_bot("battle", auto_start=True)
    taps: list[tuple[float, float]] = []
    bot.emulator.click = lambda x, y: taps.append((x, y))  # type: ignore[method-assign]
    bot._log_and_wait = lambda prefix, delay: None  # type: ignore[method-assign]
    bot.compute_state = lambda: make_state(screen=ScreenName.LOBBY)  # type: ignore[method-assign]
    bot.step(None)
    assert taps == [Screens.get(ScreenName.LOBBY).click_xy]


def test_rejects_unknown_mode() -> None:
    bot, _ = _make_bot("observe")
    with pytest.raises(ValueError, match="Unknown bot mode"):
        bot.mode = "nope"  # type: ignore[assignment]


# -- controller + API -----------------------------------------------------


class FakeBot:
    instances: ClassVar[list[FakeBot]] = []
    is_external = False

    def __init__(
        self,
        actions: Sequence[type[Action]],
        config: Config,
        on_frame: FrameCallback | None = None,
        on_observation: ObservationCallback | None = None,
        policy: object = None,
    ) -> None:
        self.config = config.model_copy(deep=True)
        self.stopped = threading.Event()
        self.on_frame = on_frame
        self.mode = "battle"
        self.is_paused = False
        self.emulator = FakeEmulator()
        self.emulator.take_screenshot = lambda: np.zeros(
            (652, 368, 3), np.uint8
        )  # type: ignore[method-assign]
        FakeBot.instances.append(self)

    def run(self) -> None:
        self.stopped.wait(timeout=5)

    def stop(self) -> None:
        self.stopped.set()

    def pause(self) -> None:
        self.is_paused = True

    def resume(self) -> None:
        self.is_paused = False


def wait_until(condition: Callable[[], object], timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


@pytest.fixture
def controller(monkeypatch: pytest.MonkeyPatch) -> Iterator[BotController]:
    FakeBot.instances = []
    monkeypatch.setattr(controller_module, "Bot", FakeBot)
    ctrl = BotController(default_config(), [])
    yield ctrl
    ctrl.close(timeout=5)


@pytest.fixture
def client(controller: BotController) -> Iterator[TestClient]:
    with TestClient(create_app(controller, EventHub()), base_url=LOCAL) as c:
        yield c


def test_mode_api_start_observe_and_switch(
    client: TestClient, controller: BotController
) -> None:
    assert client.get("/api/mode").json() == {
        "status": "stopped",
        "mode": "observe",
    }
    # Switching while stopped conflicts.
    for path in ("battle", "teach", "observe"):
        response = client.post(f"/api/{path}")
        assert response.status_code == 409, path

    assert client.post("/api/start").json() == {"status": "running"}
    wait_until(lambda: controller._bot is not None)
    # The dashboard Start starts in observe: no taps, no auto-start.
    assert client.get("/api/mode").json() == {
        "status": "running",
        "mode": "observe",
    }
    assert FakeBot.instances[0].mode == "observe"

    assert client.post("/api/battle").json() == {
        "status": "running",
        "mode": "battle",
    }
    assert FakeBot.instances[0].mode == "battle"
    assert client.post("/api/teach").json() == {
        "status": "running",
        "mode": "teach",
    }
    assert FakeBot.instances[0].mode == "teach"
    assert client.post("/api/observe").json() == {
        "status": "running",
        "mode": "observe",
    }
    assert FakeBot.instances[0].mode == "observe"


def test_copy_deck_requires_running(client: TestClient) -> None:
    assert client.post("/api/deck/copy").status_code == 409


def test_copy_deck_updates_the_deck(
    client: TestClient,
    controller: BotController,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from clashroyale_noob_bot.detectors.deck_screen import DeckScreenReader

    assert client.post("/api/start").status_code == 200
    wait_until(lambda: controller._bot is not None)

    eight = (
        Cards.ARCHERS,
        Cards.CANNON,
        Cards.GOBLIN_BARREL,
        Cards.KNIGHT,
        Cards.MINIPEKKA,
        Cards.MUSKETEER,
        Cards.WITCH,
        Cards.BABY_DRAGON,
    )
    monkeypatch.setattr(
        DeckScreenReader,
        "read",
        lambda self, image: DeckReadResult(
            cards=eight,
            source="cv",
            confidence=0.88,
            note="Read 8 cards.",
            recognized=tuple(range(8)),
        ),
    )
    response = client.post("/api/deck/copy")
    assert response.status_code == 200
    body = response.json()
    assert body["deck"] == [card.name for card in eight]
    assert body["source"] == "cv"
    assert body["confidence"] == pytest.approx(0.88)
    assert controller.config.bot.deck == [card.name for card in eight]


def test_copy_deck_reports_an_unreadable_screen_and_keeps_the_deck(
    client: TestClient,
    controller: BotController,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from clashroyale_noob_bot.detectors.deck_screen import (
        DeckReadError,
        DeckScreenReader,
    )

    assert client.post("/api/start").status_code == 200
    wait_until(lambda: controller._bot is not None)
    before = list(controller.config.bot.deck)

    def fail(self: object, image: np.ndarray) -> Never:
        raise DeckReadError("Found 3 card faces on the screen, need 8.")

    monkeypatch.setattr(DeckScreenReader, "read", fail)
    response = client.post("/api/deck/copy")
    assert response.status_code == 422
    assert "Found 3 card faces" in response.json()["detail"]
    assert controller.config.bot.deck == before


def test_start_keeps_requested_mode_after_restart(
    controller: BotController,
) -> None:
    assert controller.start("teach") is True
    wait_until(lambda: controller._bot is not None)
    assert controller.active_mode == "teach"
    controller.stop()
    wait_until(lambda: controller.status.value == "stopped")
    assert controller.start() is True
    wait_until(
        lambda: controller._bot is not None and len(FakeBot.instances) == 2
    )
    assert FakeBot.instances[1].mode == "teach"

"""The bot only pauses after playing a card. Taps are tested in
test_input_shell.py."""

from collections.abc import Iterable, Sequence
from typing import cast

import pytest

import clashroyale_noob_bot.bot.bot as bot_module
import clashroyale_noob_bot.bot.policy as policy_module
from clashroyale_noob_bot.bot.bot import Bot
from clashroyale_noob_bot.game import ScreenName
from clashroyale_noob_bot.game.cards import Card, Cards
from clashroyale_noob_bot.game.state import State
from clashroyale_noob_bot.game.timer import Timer
from tests.conftest import make_state
from tests.test_bot_lifecycle import ACTIONS, make_bot, make_config


class TapEmulator:
    def __init__(self) -> None:
        self.sequences: list[list[tuple[float, float]]] = []

    def tap_sequence(self, points: Sequence[tuple[float, float]]) -> None:
        self.sequences.append(list(points))

    def close(self) -> None:
        pass


def taps(bot: Bot) -> list[list[tuple[float, float]]]:
    """The tap sequences the bot sent its TapEmulator."""
    return cast("TapEmulator", bot.emulator).sequences


@pytest.fixture
def bot_and_waits(monkeypatch: pytest.MonkeyPatch) -> tuple[Bot, list[float]]:
    # These tests exercise the original scoring policy's timing contract.
    config = make_config()
    config.intelligence.mode = "off"
    bot = make_bot(TapEmulator(), config)
    waits: list[float] = []
    monkeypatch.setattr(
        bot, "_log_and_wait", lambda prefix, delay: waits.append(delay)
    )
    return bot, waits


def test_no_wait_without_affordable_cards(
    bot_and_waits: tuple[Bot, list[float]],
) -> None:
    bot, waits = bot_and_waits
    bot._handle_game_step(make_state(elixir=0))
    assert waits == []
    assert taps(bot) == []


def test_no_wait_without_a_good_action(
    bot_and_waits: tuple[Bot, list[float]], monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, waits = bot_and_waits
    monkeypatch.setattr(policy_module.random, "shuffle", lambda actions: None)
    for action in ACTIONS:
        monkeypatch.setattr(action, "calculate_score", lambda self, s: [0])
    state = make_state(elixir=10, cards=[Cards.KNIGHT] * 5, ready=[0, 1, 2, 3])
    bot._handle_game_step(state)
    assert waits == []


# The next card, then the hand. Hand position 0 holds the knight.
HAND = [
    Cards.ARCHERS,
    Cards.KNIGHT,
    Cards.CANNON,
    Cards.WITCH,
    Cards.MUSKETEER,
]


@pytest.fixture
def playing(
    bot_and_waits: tuple[Bot, list[float]], monkeypatch: pytest.MonkeyPatch
) -> tuple[Bot, list[float], list[float]]:
    """Every action scores well, the bot can only play hand position 0,
    and the clock is under the test's control."""
    bot, waits = bot_and_waits
    for action in ACTIONS:
        monkeypatch.setattr(action, "calculate_score", lambda self, s: [1])
    clock = [100.0]
    monkeypatch.setattr(bot_module.time, "monotonic", lambda: clock[0])
    return bot, waits, clock


def battle_frame(cards: Iterable[Card] = HAND, elixir: int = 10) -> State:
    return make_state(elixir=elixir, cards=list(cards), ready=[0])


def test_plays_a_card_without_sleeping(
    playing: tuple[Bot, list[float], list[float]],
) -> None:
    bot, waits, _ = playing
    bot._handle_game_step(battle_frame())
    assert waits == []
    # The card, then the tile, in one go.
    assert len(taps(bot)) == 1
    assert len(taps(bot)[0]) == 2
    assert bot.pending_play is not None
    assert bot.pending_play.card == Cards.KNIGHT


def test_does_not_play_again_until_the_card_shows_played(
    playing: tuple[Bot, list[float], list[float]],
) -> None:
    bot, _, clock = playing
    bot._handle_game_step(battle_frame())
    clock[0] += 0.5
    # The frame still shows the knight in hand and the elixir unspent.
    bot._handle_game_step(battle_frame())
    assert len(taps(bot)) == 1


def test_plays_again_once_the_card_leaves_the_hand(
    playing: tuple[Bot, list[float], list[float]],
) -> None:
    bot, _, clock = playing
    bot._handle_game_step(battle_frame())
    # The next card, archers, has taken the knight's place.
    gone = battle_frame(cards=[Cards.WITCH, *HAND[0:1], *HAND[2:]])
    clock[0] += 0.1
    # One frame showing the card gone is not enough to confirm the play.
    bot._handle_game_step(gone)
    assert len(taps(bot)) == 1
    # A second consecutive frame agreeing confirms it and the next play runs.
    clock[0] += 0.1
    bot._handle_game_step(
        battle_frame(cards=[Cards.WITCH, *HAND[0:1], *HAND[2:]])
    )
    assert len(taps(bot)) == 2
    assert bot.pending_play is not None
    assert bot.pending_play.card == Cards.ARCHERS


def test_does_not_play_again_when_only_elixir_drops(
    playing: tuple[Bot, list[float], list[float]],
) -> None:
    # The elixir reader is allowed to read low; a lower number alone is not
    # proof the card was played.
    bot, _, clock = playing
    bot._handle_game_step(battle_frame(elixir=10))
    clock[0] += 0.2
    bot._handle_game_step(battle_frame(elixir=7))
    clock[0] += 0.2
    bot._handle_game_step(battle_frame(elixir=7))
    assert len(taps(bot)) == 1


def test_does_not_play_again_on_a_one_frame_hand_blip(
    playing: tuple[Bot, list[float], list[float]],
) -> None:
    bot, _, clock = playing
    bot._handle_game_step(battle_frame())
    clock[0] += 0.1
    bot._handle_game_step(
        battle_frame(cards=[Cards.WITCH, *HAND[0:1], *HAND[2:]])
    )
    # The card shows back in its slot on the next frame: a recognition blip.
    clock[0] += 0.1
    bot._handle_game_step(battle_frame())
    clock[0] += 0.1
    # The blip reset the confirmation count, so one more gone frame is not
    # enough either.
    bot._handle_game_step(
        battle_frame(cards=[Cards.WITCH, *HAND[0:1], *HAND[2:]])
    )
    assert len(taps(bot)) == 1
    clock[0] += 0.1
    bot._handle_game_step(
        battle_frame(cards=[Cards.WITCH, *HAND[0:1], *HAND[2:]])
    )
    assert len(taps(bot)) == 2


def test_pending_survives_a_transient_unknown_frame(
    playing: tuple[Bot, list[float], list[float]],
) -> None:
    bot, _, clock = playing
    bot._handle_game_step(battle_frame())
    assert bot.pending_play is not None
    # A recognition flicker to UNKNOWN must not drop the guard and unlock a
    # blind play on the next battle frame, which still shows the card.
    bot._observe(make_state(screen=ScreenName.UNKNOWN))
    clock[0] += 0.1
    bot._handle_game_step(battle_frame())
    assert len(taps(bot)) == 1
    assert bot.pending_play is not None


def test_pending_is_dropped_when_the_battle_ends(
    playing: tuple[Bot, list[float], list[float]],
) -> None:
    bot, _, _clock = playing
    bot._handle_game_step(battle_frame())
    assert bot.pending_play is not None
    bot._observe(make_state(screen=ScreenName.LOBBY))
    assert bot.pending_play is None


def test_no_play_during_the_pre_match_countdown(
    playing: tuple[Bot, list[float], list[float]],
) -> None:
    bot, _, clock = playing
    state = battle_frame()
    state.timer = Timer(time_left=180.0, overtime=False)
    bot._handle_game_step(state)
    assert taps(bot) == []
    assert bot.pending_play is None
    # Once the timer is running the play is made.
    clock[0] += 0.1
    state = battle_frame()
    state.timer = Timer(time_left=179.0, overtime=False)
    bot._handle_game_step(state)
    assert len(taps(bot)) == 1


def test_a_mid_battle_start_with_unread_timer_still_plays(
    playing: tuple[Bot, list[float], list[float]],
) -> None:
    bot, _, _ = playing
    # make_state's timer is unread (infinite time left), so the bot plays.
    bot._handle_game_step(battle_frame())
    assert len(taps(bot)) == 1


def test_stops_waiting_after_the_delay(
    playing: tuple[Bot, list[float], list[float]],
) -> None:
    # E.g. the tap missed, so the card never leaves the hand.
    bot, _, clock = playing
    bot._handle_game_step(battle_frame())
    clock[0] += bot.play_action_delay
    bot._handle_game_step(battle_frame())
    assert len(taps(bot)) == 2

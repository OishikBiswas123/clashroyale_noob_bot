"""Exact opponent elixir ledger, spell debits and uncertainty."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from clashroyale_noob_bot.game.cards import Card, Cards
from clashroyale_noob_bot.game.events import SpellCast
from clashroyale_noob_bot.game.timer import Timer
from clashroyale_noob_bot.intelligence.economy import (
    BattleEconomy,
    ElixirModel,
    OpponentBelief,
    OpponentPlay,
)
from tests.conftest import make_state

if TYPE_CHECKING:
    from clashroyale_noob_bot.game.state import State


@pytest.fixture(scope="module")
def model() -> ElixirModel:
    return ElixirModel.from_game_data()


def _state(
    elapsed: float,
    *,
    opponent_cards: tuple[Card, ...] = (),
    events: tuple[SpellCast, ...] = (),
) -> State:
    state = make_state(
        elixir=10,
        left_ally_hp=3052.0,
        right_ally_hp=3052.0,
        left_enemy_hp=3052.0,
        right_enemy_hp=3052.0,
        cards=(
            None,
            Cards.KNIGHT,
            Cards.ARCHERS,
            Cards.FIREBALL,
            Cards.ARROWS,
        ),
        ready=(0, 1, 2, 3),
    )
    state.timer = Timer(time_left=180.0 - elapsed, overtime=False)
    state.opponent_cards = list(opponent_cards)
    state.events = list(events)
    return state


def test_exact_ledger_regenerates_and_debits_observed_plays(
    model: ElixirModel,
) -> None:
    belief = OpponentBelief(model=model)
    # Starting elixir 6; 2.8s per elixir.
    assert belief.elixir_exact(0.0) == 6.0
    assert belief.elixir_exact(2.8) == pytest.approx(7.0)
    belief.record_play(OpponentPlay("knight", 2.8, 3.0, observed=True))
    assert belief.elixir_exact(2.8) == pytest.approx(4.0)
    assert belief.elixir_exact(5.6) == pytest.approx(5.0)
    # Nothing unknown: the ledger is exact.
    assert belief.elixir_uncertainty() == 0.0


def test_exact_ledger_is_exact_after_sitting_at_the_cap(
    model: ElixirModel,
) -> None:
    belief = OpponentBelief(model=model)
    # No plays for 28s: capped at 10. Then a 6-cost play at 28s.
    assert belief.elixir_exact(28.0) == 10.0
    belief.record_play(OpponentPlay("giant", 28.0, 6.0, observed=True))
    assert belief.elixir_exact(28.0) == pytest.approx(4.0)
    assert belief.elixir_exact(30.8) == pytest.approx(5.0)
    assert belief.elixir_uncertainty() == 0.0


def test_exact_ledger_equals_high_bound_of_interval(
    model: ElixirModel,
) -> None:
    belief = OpponentBelief(model=model)
    belief.record_play(OpponentPlay("knight", 5.0, 3.0, observed=True))
    belief.record_card_seen("giant")
    belief.unseen_cost_budget += 5.0
    for elapsed in (0.0, 3.0, 5.0, 9.0, 120.0):
        low, high = belief.elixir_estimate(elapsed)
        assert belief.elixir_exact(elapsed) == pytest.approx(high)
        assert low <= high


def test_enemy_spell_event_debits_the_ledger_without_uncertainty() -> None:
    economy = BattleEconomy()
    economy.observe(_state(0.0))
    event = SpellCast(
        side="enemy",
        tile_x=4,
        tile_y=7,
        card="fireball",
        cost=4.0,
        elapsed=5.6,
        confidence=0.9,
        basis="vfx+tower_damage",
    )
    economy.observe(
        _state(5.6, opponent_cards=(Cards.FIREBALL,), events=(event,))
    )
    read = economy.opponent_read()
    assert read is not None
    # 6 + 5.6/2.8 = 8, minus Fireball's 4 = 4.
    assert read.elixir_exact == pytest.approx(4.0)
    assert read.elixir_high == pytest.approx(4.0)
    assert read.uncertainty_elixir == 0.0
    assert read.last_event_lag_ms is not None
    assert "fireball" in read.deck
    # The card also arrived in opponent_cards on the same frame: counted once.
    assert read.plays_observed == 1
    snapshot = economy.snapshot()
    assert snapshot["opponent"]["elixir_exact"] == pytest.approx(4.0)
    assert snapshot["opponent"]["uncertainty_elixir"] == 0.0
    assert snapshot["opponent"]["last_event_lag_ms"] is not None
    assert len(snapshot["opponent"]["plays"]) == 1


def test_spell_seen_only_as_event_is_debited_once() -> None:
    economy = BattleEconomy()
    economy.observe(_state(0.0))
    event = SpellCast(
        side="enemy",
        tile_x=4,
        tile_y=7,
        card="zap",
        cost=2.0,
        elapsed=2.8,
        confidence=0.85,
    )
    economy.observe(_state(2.8, events=(event,)))
    read = economy.opponent_read()
    assert read is not None
    # 6 + 1 = 7, minus Zap's 2 = 5. Zap was confirmed on the event alone.
    assert read.elixir_exact == pytest.approx(5.0)
    assert read.uncertainty_elixir == 0.0
    assert "zap" in read.deck


def test_unidentified_enemy_spell_adds_uncertainty_not_a_guess() -> None:
    economy = BattleEconomy()
    economy.observe(_state(0.0))
    event = SpellCast(
        side="enemy",
        tile_x=4,
        tile_y=7,
        card=None,
        cost=None,
        elapsed=2.8,
        basis="vfx+tower_damage_ambiguous",
        candidates=("arrows", "fireball"),
    )
    economy.observe(_state(2.8, events=(event,)))
    read = economy.opponent_read()
    assert read is not None
    # Nothing was guessed into the ledger.
    assert read.elixir_exact == pytest.approx(7.0)
    assert read.uncertainty_elixir == pytest.approx(3.0)


def test_ally_spell_events_do_not_touch_the_opponent_ledger() -> None:
    economy = BattleEconomy()
    economy.observe(_state(0.0))
    event = SpellCast(
        side="ally",
        tile_x=4,
        tile_y=26,
        card="rocket",
        cost=6.0,
        elapsed=2.8,
        confidence=0.9,
    )
    economy.observe(_state(2.8, events=(event,)))
    read = economy.opponent_read()
    assert read is not None
    assert read.elixir_exact == pytest.approx(7.0)
    assert read.uncertainty_elixir == 0.0
    assert "rocket" not in read.deck


def test_exact_elixir_is_none_while_timer_is_unread() -> None:
    economy = BattleEconomy()
    state = _state(0.0)
    state.timer = Timer()
    economy.observe(state)
    read = economy.opponent_read()
    assert read is not None
    assert read.elixir_exact is None
    assert read.elixir_low is None
    assert read.elixir_high is None

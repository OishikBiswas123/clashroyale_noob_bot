"""Phase 5: wire the opponent elixir/cycle belief into decisions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from clashroyale_noob_bot.game.cards import Card, Cards
from clashroyale_noob_bot.game.timer import Timer
from clashroyale_noob_bot.game.units import Position, UnitDetection, Units
from clashroyale_noob_bot.intelligence.economy import BattleEconomy
from clashroyale_noob_bot.intelligence.strategy import (
    DefenseSettings,
    MacroSettings,
    OpponentSettings,
    StrategyEngine,
    StrategySettings,
)
from tests.conftest import make_state

if TYPE_CHECKING:
    from clashroyale_noob_bot.game.state import State


def _unit(unit: Units, x: int, y: int) -> UnitDetection:
    return UnitDetection(unit, Position(1, x, y))


def _battle_state(
    *,
    elapsed: float = 0.0,
    elixir: int = 10,
    enemies: tuple[UnitDetection, ...] = (),
    hand: tuple[Card | None, ...] = (
        None,
        Cards.GIANT,
        Cards.ICE_SPIRIT,
        Cards.FIRE_SPIRIT,
        Cards.HEAL_SPIRIT,
    ),
    opponent_cards: tuple[Card, ...] = (),
) -> State:
    state = make_state(
        enemies=enemies,
        elixir=elixir,
        left_ally_hp=3000.0,
        right_ally_hp=3000.0,
        left_enemy_hp=3000.0,
        right_enemy_hp=3000.0,
        cards=hand,
        ready=(0, 1, 2, 3),
    )
    state.timer = Timer(time_left=180.0 - elapsed, overtime=False)
    state.opponent_cards = list(opponent_cards)
    return state


def _economy(
    *,
    elapsed: float = 15.0,
    opponent_cards: tuple[Card, ...] = (),
    enemies: tuple[UnitDetection, ...] = (),
) -> BattleEconomy:
    economy = BattleEconomy()
    economy.observe(_battle_state(elapsed=0.0))
    economy.observe(
        _battle_state(
            elapsed=elapsed,
            opponent_cards=opponent_cards,
            enemies=enemies,
        )
    )
    return economy


def test_opponent_read_exposes_bounds_confidence_and_availability() -> None:
    economy = BattleEconomy()
    assert economy.opponent_read() is None

    economy.observe(_battle_state(elapsed=0.0))
    initial = economy.opponent_read()
    assert initial is not None
    # Starting elixir 6 at t=0 with no observed plays yet.
    assert initial.elixir_low == 6.0
    assert initial.elixir_high == 6.0
    assert initial.deck == ()
    assert initial.confidence == 0.25
    assert any("incomplete" in line for line in initial.limitations)

    economy.observe(
        _battle_state(elapsed=10.0, opponent_cards=(Cards.KNIGHT,))
    )
    read = economy.opponent_read()
    assert read is not None
    # Knight costs 3 from 6 + 10/2.8 starting elixir.
    assert read.elixir_high is not None
    assert read.elixir_high > 6.5
    assert read.elixir_low is not None
    assert read.elixir_low < read.elixir_high
    assert read.deck == ("knight",)
    assert read.deck_known_count == 1
    assert read.deck_complete is False
    assert read.plays_observed == 1
    assert read.confidence > 0.5
    assert read.to_dict()["available"] is True
    assert read.to_dict()["elixir_high"] == round(read.elixir_high, 3)


def test_decision_reports_unavailable_opponent_belief() -> None:
    state = _battle_state()
    decision = StrategyEngine(
        settings=StrategySettings(horizon=0.5, dt=0.1)
    ).evaluate(state)
    opponent = decision.to_dict()["opponent"]
    assert opponent["available"] is False
    assert opponent["enabled"] is True
    assert opponent["applied"] is False
    assert opponent["risk_factor"] == 0.0
    assert any(
        "No opponent belief" in reason for reason in decision.limitations
    )


def test_opponent_belief_use_can_be_disabled() -> None:
    economy = _economy(opponent_cards=(Cards.KNIGHT,))
    settings = StrategySettings(
        horizon=0.5,
        dt=0.1,
        macro=MacroSettings(enabled=False),
        opponent=OpponentSettings(enabled=False),
    )
    decision = StrategyEngine(settings=settings).evaluate(
        state=_battle_state(elapsed=15.0, opponent_cards=(Cards.KNIGHT,)),
        economy=economy,
    )
    assert decision.opponent["available"] is True
    assert decision.opponent["applied"] is False
    assert "disabled" in str(decision.opponent["reason"])


def test_macro_plan_score_is_discounted_by_opponent_elixir_risk() -> None:
    state = _battle_state(elapsed=15.0, opponent_cards=(Cards.KNIGHT,))
    economy = _economy(elapsed=15.0, opponent_cards=(Cards.KNIGHT,))
    settings = StrategySettings(horizon=0.5, dt=0.1)
    decision = StrategyEngine(settings=settings).evaluate(
        state=state, economy=economy
    )

    assert decision.opponent["available"] is True
    assert decision.opponent["applied"] is True
    risk_factor = float(decision.opponent["risk_factor"])
    assert risk_factor > 0.0
    assert decision.macro_plans, "expected macro plans to be built"
    plan = decision.macro_plans[0]
    penalty = plan.terms.get("opponent_commitment_risk", 0.0)
    assert penalty < 0.0
    gross_score = plan.score - penalty
    assert penalty == pytest.approx(
        -gross_score * settings.opponent.commitment_risk * risk_factor,
        rel=1e-6,
        abs=1e-9,
    )
    assert any("Opponent commitment risk" in line for line in plan.explanation)
    assert decision.macro_competitor["opponent_risk_factor"] == pytest.approx(
        risk_factor
    )


def test_opponent_without_elixir_does_not_discount_macro_plan() -> None:
    # Three opponent plays cost 10 elixir by t=15s, so the upper-bound elixir
    # estimate is low: no support urgency and only a small risk factor.
    expensive = (Cards.KNIGHT, Cards.ARCHERS, Cards.MUSKETEER)
    state = _battle_state(elapsed=15.0, opponent_cards=expensive)
    economy = _economy(elapsed=15.0, opponent_cards=expensive)
    settings = StrategySettings(horizon=0.5, dt=0.1)
    decision = StrategyEngine(settings=settings).evaluate(
        state=state, economy=economy
    )

    assert decision.opponent["available"] is True
    assert decision.opponent["elixir_high"] < settings.opponent.support_elixir
    assert decision.opponent["support_urgency"] is False
    risk_factor = float(decision.opponent["risk_factor"])
    assert 0.0 <= risk_factor < 0.25
    for plan in decision.macro_plans:
        penalty = plan.terms.get("opponent_commitment_risk", 0.0)
        gross_score = plan.score - penalty
        expected = max(0.0, gross_score) * (
            settings.opponent.commitment_risk * risk_factor
        )
        if expected > 1e-12:
            assert penalty == pytest.approx(-expected, rel=1e-6, abs=1e-9)
        else:
            assert penalty == 0.0


def test_opponent_support_elixir_makes_chip_threat_urgent() -> None:
    # An archer far from the tower takes a 4-elixir Fireball to stop within
    # the 1s horizon: 112 tower HP prevented for 4 elixir is 28 HP/elixir,
    # below the 30 HP/elixir threshold, so the gate accepts the chip.
    enemy = (_unit(Units.ARCHER, 3, 13),)
    fireball_hand = (
        None,
        Cards.FIREBALL,
        Cards.GOLEM,
        Cards.PEKKA,
        Cards.GIANT,
    )
    settings = StrategySettings(
        horizon=1.0,
        dt=0.1,
        tactical=True,
        planning=False,
        defense=DefenseSettings(enabled=True),
        macro=MacroSettings(enabled=False),
    )
    engine = StrategyEngine(settings=settings)

    # Without an opponent belief the single archer hit is a bad trade: the
    # gate accepts the chip and keeps elixir.
    quiet_state = _battle_state(enemies=enemy, hand=fireball_hand)
    quiet = engine.evaluate(quiet_state)
    assert quiet.defense["urgent"] is False
    assert quiet.defense["action"] == "accept_chip"
    assert quiet.defense["best"] is not None
    assert quiet.defense["best"]["prevented_per_elixir"] < 30.0
    assert quiet.decision_basis != "defense"

    # With a readable timer and a knight played, the opponent's elixir upper
    # bound can still afford a support card, so the threat is urgent.
    support_state = _battle_state(
        elapsed=15.0,
        enemies=enemy,
        hand=fireball_hand,
        opponent_cards=(Cards.KNIGHT,),
    )
    economy = _economy(
        elapsed=15.0, enemies=enemy, opponent_cards=(Cards.KNIGHT,)
    )
    urgent = engine.evaluate(support_state, economy=economy)
    assert urgent.opponent["support_urgency"] is True
    assert urgent.defense["opponent_support_urgency"] is True
    assert urgent.defense["urgent"] is True
    assert "opponent_support_elixir" in urgent.defense["urgent_reasons"]
    assert urgent.defense["action"] == "defend"
    assert urgent.chosen is not None
    assert urgent.chosen.card_key == "fireball"
    assert urgent.decision_basis == "defense"

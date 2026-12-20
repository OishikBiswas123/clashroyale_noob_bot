"""Macro planning: multi-play sequences, reserve rule and commitment data.

These tests exercise ``StrategyEngine.evaluate`` end to end and keep the
reserve rule, macro horizon, emergency override and the no-duplicate-card
invariant explicit and regression-proof.
"""

import pytest

from clashroyale_noob_bot.game.cards import Cards
from clashroyale_noob_bot.intelligence.strategy import (
    MacroSettings,
    StrategyEngine,
    StrategySettings,
)
from tests.conftest import make_state


def _state(
    *,
    elixir: int = 10,
    hand: tuple = (
        None,
        Cards.GIANT,
        Cards.ICE_SPIRIT,
        None,
        None,
    ),
    left_enemy_hp: float = 3000.0,
    right_enemy_hp: float = 3000.0,
    enemies: tuple = (),
    ready: tuple[int, ...] = (0, 1),
) -> object:
    return make_state(
        elixir=elixir,
        left_enemy_hp=left_enemy_hp,
        right_enemy_hp=right_enemy_hp,
        left_ally_hp=3000.0,
        right_ally_hp=3000.0,
        cards=hand,  # type: ignore[arg-type]
        ready=list(ready),
        enemies=enemies,
    )


def _macro_settings(**overrides: object) -> MacroSettings:
    values: dict[str, object] = {
        "enabled": True,
        "horizon": 20.0,
        "max_plan_depth": 4,
        "max_plan_pairs": 24,
        "reserve_elixir": 3.0,
        "emergency_override_threshold": 0.3,
        "weight_resource_efficiency": 0.5,
        "weight_projected_waste": 0.3,
    }
    values.update(overrides)
    return MacroSettings(**values)


def _strategy_settings(**overrides: object) -> StrategySettings:
    values: dict[str, object] = {
        "horizon": 0.5,
        "dt": 0.1,
        "max_candidates_per_card": 8,
        "macro": _macro_settings(),
    }
    values.update(overrides)
    return StrategySettings(**values)  # type: ignore[arg-type]


def test_macro_settings_defaults_match_config() -> None:
    settings = MacroSettings()
    assert settings.enabled is True
    assert settings.horizon == 20.0
    assert settings.max_plan_depth == 4
    assert settings.max_plan_pairs == 24
    assert settings.reserve_elixir == 3.0
    assert settings.emergency_override_threshold == 0.3
    assert settings.weight_resource_efficiency == 0.5
    assert settings.weight_projected_waste == 0.3


def test_positive_single_card_wins_over_macro() -> None:
    # At a 6.0s horizon Ice Spirit reaches the enemy and scores positive, so a
    # single card drives the choice and macro planning correctly stays out of
    # the way.
    state = _state()
    settings = _strategy_settings(horizon=6.0)
    decision = StrategyEngine(settings=settings).evaluate(state)
    assert decision.decision_basis == "candidate"
    assert decision.chosen is not None
    assert decision.chosen.card_key == "ice_spirit"
    assert decision.chosen_macro_plan is None


def test_macro_plan_is_chosen_when_no_single_card_pays() -> None:
    # At a 0.5s horizon no single card reaches an enemy tower, so every single
    # card scores negative. Over the 20s macro horizon a Giant build-up deals
    # damage; the macro plan drives the choice only when it beats the best
    # same-horizon single/two-card play by macro.override_margin.
    state = _state(
        hand=(
            None,
            Cards.GIANT,
            Cards.ICE_SPIRIT,
            Cards.FIRE_SPIRIT,
            Cards.HEAL_SPIRIT,
        ),
        ready=(0, 1, 2, 3),
    )
    settings = _strategy_settings(horizon=0.5)
    decision = StrategyEngine(settings=settings).evaluate(state)

    assert decision.decision_basis == "macro_plan"
    assert decision.chosen_macro_plan is not None
    assert decision.chosen is not None
    assert (
        decision.chosen.card_key
        == decision.chosen_macro_plan.steps[0]["card_key"]
    )
    assert decision.chosen_macro_plan.score > 0


def test_macro_plan_simulates_over_macro_horizon_not_base_duration() -> None:
    state = _state()
    settings = _strategy_settings(
        horizon=0.5, macro=_macro_settings(horizon=20.0)
    )
    decision = StrategyEngine(settings=settings).evaluate(state)

    # Macro plans are simulated over the 20s macro horizon so a tank behind
    # the king has time to walk, even when they do not beat the competitor.
    assert decision.macro_plans, "expected macro plans to be built"
    assert decision.macro_plans[0].simulation.duration == pytest.approx(20.0)


def test_macro_plan_steps_use_distinct_hand_indices() -> None:
    state = _state()
    settings = _strategy_settings(horizon=0.5)
    decision = StrategyEngine(settings=settings).evaluate(state)

    assert decision.macro_plans, "expected macro plans to be built"
    for plan in decision.macro_plans:
        indices = [
            step["hand_index"]
            for step in plan.steps
            if step["hand_index"] is not None
        ]
        assert len(indices) == len(set(indices)), indices


def test_macro_plan_follow_ups_exclude_first_hand_index() -> None:
    state = _state()
    settings = _strategy_settings(horizon=0.5)
    decision = StrategyEngine(settings=settings).evaluate(state)

    assert decision.macro_plans, "expected macro plans to be built"
    for plan in decision.macro_plans:
        first = plan.steps[0]["hand_index"]
        follow_ups = [
            step["hand_index"]
            for step in plan.steps[1:]
            if step["hand_index"] is not None
        ]
        assert first not in follow_ups


def test_macro_plan_reserve_elixir_recorded_when_not_emergency() -> None:
    state = _state()
    settings = _strategy_settings(horizon=0.5)
    decision = StrategyEngine(settings=settings).evaluate(state)

    assert decision.macro_plans, "expected macro plans to be built"
    assert decision.macro_plans[0].reserve_elixir == pytest.approx(3.0)
    assert decision.macro_plans[0].emergency_override is False


def test_macro_plan_emergency_override_suspends_reserve() -> None:
    # Enemy princess tower below 30% HP suspends the reserve rule.
    state = _state(left_enemy_hp=500.0, right_enemy_hp=3000.0)
    settings = _strategy_settings(horizon=0.5)
    decision = StrategyEngine(settings=settings).evaluate(state)

    assert decision.macro_plans, "expected macro plans to be built"
    assert decision.macro_plans[0].emergency_override is True
    assert decision.macro_plans[0].reserve_elixir == pytest.approx(0.0)


def test_macro_plan_reserve_not_cumulative_reaches_depth_three() -> None:
    # Three cheap Ice Spirit cards in separate hand slots let the planner
    # extend past depth 2 when reserve is subtracted once from the true
    # running elixir. Cumulatively subtracting reserve collapses depth to 2.
    state = _state(
        hand=(
            None,
            Cards.GIANT,
            Cards.ICE_SPIRIT,
            Cards.ICE_SPIRIT,
            Cards.ICE_SPIRIT,
        ),
        ready=(0, 1, 2, 3),
    )
    settings = _strategy_settings(
        horizon=0.5, macro=_macro_settings(reserve_elixir=3.0)
    )
    decision = StrategyEngine(settings=settings).evaluate(state)

    assert decision.macro_plans, "expected macro plans to be built"
    max_depth = max(len(plan.steps) for plan in decision.macro_plans)
    assert max_depth >= 3, max_depth

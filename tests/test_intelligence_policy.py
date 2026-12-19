"""Intelligence policy modes, fallbacks and decision snapshots."""

import dataclasses

import pytest

from clashroyale_noob_bot.actions import (
    ArchersAction,
    BabyDragonAction,
    CannonAction,
    GoblinBarrelAction,
    KnightAction,
    MinipekkaAction,
    MusketeerAction,
    WitchAction,
)
from clashroyale_noob_bot.bot import plays
from clashroyale_noob_bot.bot.bot import Bot
from clashroyale_noob_bot.bot.plays import Play
from clashroyale_noob_bot.bot.policy import ScoringPolicy
from clashroyale_noob_bot.config import Config
from clashroyale_noob_bot.game.cards import Cards
from clashroyale_noob_bot.game.units import Units
from clashroyale_noob_bot.intelligence.policy import IntelligencePolicy
from clashroyale_noob_bot.intelligence.strategy import (
    CandidateRecord,
    DecisionRecord,
    StrategyEngine,
    StrategySettings,
)
from tests.conftest import default_config, make_state, make_unit

ACTIONS = [
    ArchersAction,
    BabyDragonAction,
    CannonAction,
    GoblinBarrelAction,
    KnightAction,
    MinipekkaAction,
    MusketeerAction,
    WitchAction,
]


def _settings(**overrides: object) -> StrategySettings:
    values: dict[str, object] = {
        "own_level": 11,
        "opponent_level": 11,
        "tower_level": 11,
        "horizon": 2.0,
        "dt": 0.1,
        "max_candidates_per_card": 4,
    }
    values.update(overrides)
    return StrategySettings(**values)  # type: ignore[arg-type]


def _state() -> object:
    return make_state(
        enemies=(make_unit(9, 13, Units.KNIGHT),),
        elixir=5,
        left_enemy_hp=3000.0,
        right_enemy_hp=3000.0,
        left_ally_hp=3000.0,
        right_ally_hp=3000.0,
        cards=(
            None,
            Cards.ARCHERS,
            Cards.MUSKETEER,
            Cards.KNIGHT,
            Cards.FIREBALL,
        ),
        ready=(0, 1, 2, 3),
    )


def _legal_knight_play() -> Play:
    state = _state()
    tile = plays.tiles_for(Cards.KNIGHT, state)[0]  # type: ignore[arg-type]
    return Play(2, tile[0], tile[1])


class FixedPolicy:
    def __init__(self, play: Play | None) -> None:
        self.play = play
        self.calls = 0

    def choose(self, state: object) -> Play | None:
        self.calls += 1
        return self.play


class FailingFallback:
    def choose(self, state: object) -> Play | None:
        raise AssertionError("fallback should not be called")


class FixedEngine:
    def __init__(self, decision: DecisionRecord) -> None:
        self.decision = decision
        self.calls = 0

    def evaluate(self, state: object) -> DecisionRecord:
        self.calls += 1
        return self.decision


def test_shadow_mode_plays_fallback_and_records_decision() -> None:
    state = _state()
    fallback = FixedPolicy(_legal_knight_play())
    policy = IntelligencePolicy(
        settings=_settings(),
        mode="shadow",
        fallback=fallback,
    )
    play = policy.choose(state)  # type: ignore[arg-type]
    assert play == fallback.play
    assert fallback.calls == 1
    assert policy.latest_decision is not None
    snapshot = policy.snapshot()
    assert snapshot["mode"] == "shadow"
    assert snapshot["available"] is True
    assert snapshot["error"] is None
    decision = snapshot["decision"]
    assert isinstance(decision, dict)
    assert decision["chosen_card"] is not None
    assert decision["explanation"]
    assert snapshot["updated_at"] is not None


def test_active_mode_plays_checked_calculated_choice() -> None:
    state = _state()
    policy = IntelligencePolicy(
        settings=_settings(),
        mode="active",
        fallback=FailingFallback(),
    )
    play = policy.choose(state)  # type: ignore[arg-type]
    decision = policy.latest_decision
    assert decision is not None
    assert decision.chosen is not None
    assert play == decision.to_play()
    card = plays.check(state, play)  # type: ignore[arg-type]
    assert card.name == decision.chosen.card_key
    snapshot = policy.snapshot()
    assert snapshot["mode"] == "active"
    assert snapshot["available"] is True
    assert (
        snapshot["decision"]["chosen"]["card_key"] == decision.chosen.card_key
    )  # type: ignore[index]


def test_active_mode_falls_back_when_evaluation_fails() -> None:
    state = _state()
    fallback = FixedPolicy(_legal_knight_play())
    policy = IntelligencePolicy(
        settings=_settings(),
        mode="active",
        fallback=fallback,
    )

    def fail(state: object) -> DecisionRecord:
        raise RuntimeError("simulation broke")

    policy.engine.evaluate = fail  # type: ignore[method-assign]
    play = policy.choose(state)  # type: ignore[arg-type]
    assert play == fallback.play
    assert fallback.calls == 1
    snapshot = policy.snapshot()
    assert snapshot["mode"] == "active"
    assert snapshot["available"] is False
    assert "RuntimeError: simulation broke" in str(snapshot["error"])
    assert snapshot["updated_at"] is not None


def test_fallback_play_must_pass_the_final_check() -> None:
    state = _state()
    fallback = FixedPolicy(Play(2, 99, 99))
    policy = IntelligencePolicy(
        settings=_settings(),
        mode="active",
        fallback=fallback,
    )

    def fail(state: object) -> DecisionRecord:
        raise RuntimeError("simulation broke")

    policy.engine.evaluate = fail  # type: ignore[method-assign]
    assert policy.choose(state) is None  # type: ignore[arg-type]
    assert fallback.calls == 1


def test_active_mode_falls_back_when_chosen_play_is_illegal() -> None:
    state = _state()  # type: ignore[assignment]
    real = StrategyEngine(settings=_settings()).evaluate(state)
    assert real.chosen is not None
    illegal_chosen = dataclasses.replace(real.chosen, tile_x=-1, tile_y=-1)
    illegal_decision = dataclasses.replace(real, chosen=illegal_chosen)
    fallback = FixedPolicy(_legal_knight_play())
    policy = IntelligencePolicy(
        settings=_settings(),
        mode="active",
        fallback=fallback,
        engine=FixedEngine(illegal_decision),  # type: ignore[arg-type]
    )
    play = policy.choose(state)  # type: ignore[arg-type]
    assert play == fallback.play
    assert fallback.calls == 1


def test_from_config_uses_explicit_levels_and_weights() -> None:
    config = default_config()
    config.intelligence.mode = "active"
    config.intelligence.own_level = 12
    config.intelligence.opponent_level = 10
    config.intelligence.tower_level = 9
    config.intelligence.horizon = 2.5
    config.intelligence.dt = 0.05
    config.intelligence.max_candidates_per_card = 3
    config.intelligence.weights.enemy_tower_damage = 2.0
    config.intelligence.tactical = False
    config.intelligence.planning = False
    config.intelligence.follow_up_delay = 1.5
    config.intelligence.max_plan_pairs = 5
    config.intelligence.tactics.tank_hitpoints = 1200.0
    config.intelligence.tactics.max_placements = 3
    fallback = FixedPolicy(None)
    policy = IntelligencePolicy.from_config(
        config, fallback=fallback, mode="active"
    )
    assert policy.settings.own_level == 12
    assert policy.settings.opponent_level == 10
    assert policy.settings.tower_level == 9
    assert policy.settings.horizon == 2.5
    assert policy.settings.dt == 0.05
    assert policy.settings.max_candidates_per_card == 3
    assert policy.settings.weights.enemy_tower_damage == 2.0
    assert policy.settings.tactical is False
    assert policy.settings.planning is False
    assert policy.settings.follow_up_delay == pytest.approx(1.5)
    assert policy.settings.max_plan_pairs == 5
    assert policy.settings.tactics.tank_hitpoints == 1200.0
    assert policy.settings.tactics.max_placements == 3
    assert policy.mode == "active"


def test_live_mode_must_be_shadow_or_active() -> None:
    with pytest.raises(ValueError, match="shadow"):
        IntelligencePolicy(
            settings=_settings(),
            mode="off",  # type: ignore[arg-type]
            fallback=FixedPolicy(None),
        )


def test_snapshot_decision_includes_candidates_and_limitations() -> None:
    policy = IntelligencePolicy(
        settings=_settings(),
        mode="shadow",
        fallback=FixedPolicy(None),
    )
    policy.choose(_state())  # type: ignore[arg-type]
    snapshot = policy.snapshot()
    decision = snapshot["decision"]
    assert isinstance(decision, dict)
    candidates = decision["candidates"]
    assert candidates
    assert isinstance(candidates[0], dict)
    assert "delta_vs_do_nothing" in candidates[0]
    assert "limitations" in decision
    assert "assumptions" in decision
    # A second snapshot must not mutate the stored record.
    assert policy.snapshot() == snapshot


def _bot(config: Config) -> Bot:
    class Dummy:
        def __init__(self) -> None:
            self.closed = False

        def take_screenshot(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    return Bot(
        ACTIONS,
        config,
        device=Dummy(),  # type: ignore[arg-type]
        state_reader=Dummy(),  # type: ignore[arg-type]
        visualizer=Dummy(),  # type: ignore[arg-type]
    )


def test_default_config_starts_in_active_intelligence_mode() -> None:
    config = default_config()
    assert config.intelligence.mode == "active"


def test_bot_wraps_builtin_policy_only_for_shadow_and_active() -> None:
    config = default_config()
    assert config.intelligence.mode == "active"
    bot = _bot(config)
    assert isinstance(bot.policy, IntelligencePolicy)
    assert bot.intelligence_mode == "active"
    assert bot.intelligence_snapshot()["mode"] == "active"

    config = default_config()
    config.intelligence.mode = "shadow"
    bot = _bot(config)
    assert isinstance(bot.policy, IntelligencePolicy)
    assert bot.intelligence_mode == "shadow"
    assert bot.intelligence_snapshot()["mode"] == "shadow"
    assert bot.intelligence_snapshot()["available"] is False

    config = default_config()
    config.intelligence.mode = "off"
    bot = _bot(config)
    assert isinstance(bot.policy, ScoringPolicy)
    assert bot.intelligence_mode == "off"
    assert bot.intelligence_snapshot()["available"] is False

    config = default_config()
    config.bot.policy = "external"
    config.intelligence.mode = "active"
    bot = _bot(config)
    assert bot.policy is None
    assert bot.is_external
    assert bot.intelligence_mode == "off"


def test_candidate_record_is_immutable_and_serialisable() -> None:
    policy = IntelligencePolicy(
        settings=_settings(),
        mode="shadow",
        fallback=FixedPolicy(None),
    )
    state = _state()
    decision = policy.engine.evaluate(state)  # type: ignore[arg-type]
    chosen = decision.chosen
    assert isinstance(chosen, CandidateRecord)
    payload = decision.to_dict()
    assert payload["chosen_card"] == chosen.card_key
    assert payload["decision"] == chosen.card_key

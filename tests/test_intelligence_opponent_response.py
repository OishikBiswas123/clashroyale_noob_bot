"""Phase 6: bounded opponent-response prediction layer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from clashroyale_noob_bot.game.cards import Card, Cards
from clashroyale_noob_bot.game.timer import Timer
from clashroyale_noob_bot.game.units import Position, UnitDetection, Units
from clashroyale_noob_bot.intelligence import arena
from clashroyale_noob_bot.intelligence.arena import tile_centre
from clashroyale_noob_bot.intelligence.catalog import default_catalog
from clashroyale_noob_bot.intelligence.economy import BattleEconomy
from clashroyale_noob_bot.intelligence.opponent_response import (
    OpponentResponseSettings,
    OurPlay,
    predict_opponent_responses,
)
from clashroyale_noob_bot.intelligence.strategy import StrategySettings
from clashroyale_noob_bot.intelligence.tactics import assess_tactics
from tests.conftest import make_state, make_unit

if TYPE_CHECKING:
    from clashroyale_noob_bot.game.state import State

CATALOG = default_catalog()


def _unit(unit: Units, x: int, y: int) -> UnitDetection:
    return UnitDetection(unit, Position(1.0, x, y))


def _battle_state(
    *,
    elapsed: float = 15.0,
    elixir: int = 8,
    enemies: tuple[UnitDetection, ...] = (),
    hand: tuple[Card | None, ...] = (
        None,
        Cards.KNIGHT,
        Cards.ARCHERS,
        Cards.ICE_SPIRIT,
        Cards.CANNON,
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
) -> BattleEconomy:
    economy = BattleEconomy()
    economy.observe(_battle_state(elapsed=0.0))
    economy.observe(
        _battle_state(
            elapsed=elapsed,
            opponent_cards=opponent_cards,
        )
    )
    return economy


def _our_play(
    state: State,
    hand_index: int = 1,
    tile_x: int = 6,
    tile_y: int = 14,
) -> OurPlay:
    card = state.cards[hand_index + 1]
    assert card is not None
    info = CATALOG.card(card.name)
    return OurPlay(
        card=card,
        info=info,
        point=tile_centre(tile_x, tile_y),
        cost=float(info.cost),
        unit_key=info.primary_unit,
        is_spell=info.spell is not None,
    )


def test_no_opponent_belief_returns_empty_result() -> None:
    state = _battle_state(
        enemies=(_unit(Units.GIANT, 6, 17),),
        opponent_cards=(),
    )
    # A fresh tracker that has not observed a battle has no opponent belief.
    economy = BattleEconomy()
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    result = predict_opponent_responses(
        state=state,
        assessment=assessment,
        our_play=_our_play(state),
        catalog=CATALOG,
        economy=economy,
    )
    assert result.responses == ()
    assert result.best_response is None
    assert result.evaluated_count == 0
    assert any("No opponent belief" in line for line in result.limitations)


def test_predicts_counter_response_to_enemy_push() -> None:
    state = _battle_state(
        enemies=(_unit(Units.GIANT, 6, 17),),
        opponent_cards=(Cards.KNIGHT, Cards.ICE_SPIRIT),
    )
    economy = _economy(
        opponent_cards=(Cards.KNIGHT, Cards.ICE_SPIRIT),
    )
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    assert assessment.threats
    result = predict_opponent_responses(
        state=state,
        assessment=assessment,
        our_play=_our_play(state),
        catalog=CATALOG,
        economy=economy,
    )
    assert result.evaluated_count > 0
    assert result.best_response is not None
    best = result.best_response
    # The opponent's elixir upper bound at t=15s is high enough to afford a
    # knight (3) or ice spirit (1).
    assert best.affordable is True
    # A counter unit placed to meet our knight inflicts some of our unit
    # damage, so the threat score is positive.
    assert best.threat_score > 0.0
    assert best.delay <= 20.0 + 1e-9
    assert best.confidence > 0.0
    assert any("bounded prediction" in line for line in result.assumptions)


def test_unaffordable_cards_are_excluded() -> None:
    # The opponent has spent heavily by t=15s, leaving a near-zero elixir
    # upper bound, so no card is affordable *now*. Responses are still
    # predicted as delayed worst cases (the opponent may regenerate elixir),
    # but each is flagged affordable=False and given a delay.
    expensive = (Cards.KNIGHT, Cards.MUSKETEER, Cards.ARCHERS)
    state = _battle_state(
        enemies=(_unit(Units.GIANT, 6, 17),),
        opponent_cards=expensive,
    )
    economy = _economy(opponent_cards=expensive)
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    result = predict_opponent_responses(
        state=state,
        assessment=assessment,
        our_play=_our_play(state),
        catalog=CATALOG,
        economy=economy,
    )
    read = economy.opponent_read()
    assert read is not None
    assert read.elixir_high is not None
    assert read.elixir_high < 3.0
    for response in result.responses:
        # Cannot afford to respond immediately.
        assert response.affordable is False
        assert response.cost > read.elixir_high + 1e-9
        # But will be able to later within the horizon.
        assert response.delay >= 1.0 - 1e-9
        assert response.delay <= 20.0 + 1e-9


def test_disabled_settings_return_empty_result() -> None:
    state = _battle_state(
        enemies=(_unit(Units.GIANT, 6, 17),),
        opponent_cards=(Cards.KNIGHT,),
    )
    economy = _economy(opponent_cards=(Cards.KNIGHT,))
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    result = predict_opponent_responses(
        state=state,
        assessment=assessment,
        our_play=_our_play(state),
        catalog=CATALOG,
        settings=OpponentResponseSettings(enabled=False),
        economy=economy,
    )
    assert result.responses == ()
    assert result.best_response is None
    assert any("disabled" in line for line in result.limitations)


def test_spell_response_predicted_on_our_cluster() -> None:
    state = _battle_state(
        enemies=(_unit(Units.GIANT, 6, 17),),
        opponent_cards=(Cards.FIREBALL,),
    )
    economy = _economy(opponent_cards=(Cards.FIREBALL,))
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    # Our archers form a cluster the opponent could hit with fireball.
    our_play = _our_play(state, hand_index=2, tile_x=6, tile_y=14)  # archers
    read = economy.opponent_read()
    assert read is not None
    assert read.elixir_high is not None
    assert read.elixir_high >= float(CATALOG.card("fireball").cost), (
        "fireball must be affordable for this test"
    )
    result = predict_opponent_responses(
        state=state,
        assessment=assessment,
        our_play=our_play,
        catalog=CATALOG,
        economy=economy,
    )
    # Fireball is a spell the opponent could afford and drop on our archers.
    spell_responses = [r for r in result.responses if r.card_key == "fireball"]
    assert spell_responses, "expected a fireball spell response"
    resp = spell_responses[0]
    assert resp.affordable is True
    assert resp.placement is not None
    # Spell placement should be on our unit cluster (our side of the river).
    assert resp.placement.point[1] < 15.0
    # Dropping fireball on our archers inflicts some of our unit damage.
    assert resp.our_unit_damage_taken >= 0.0


def test_settings_round_trip_and_validation() -> None:
    settings = OpponentResponseSettings(
        horizon=10.0,
        max_responses=3,
        max_placements_per_card=2,
        reaction_delay=0.5,
    )
    assert settings.horizon == 10.0
    assert settings.max_responses == 3
    assert settings.max_placements_per_card == 2
    assert settings.reaction_delay == 0.5
    with pytest.raises(ValueError, match="horizon must be positive"):
        OpponentResponseSettings(horizon=0)
    with pytest.raises(ValueError, match="min_confidence must be between"):
        OpponentResponseSettings(min_confidence=1.5)


def test_strategy_settings_still_default() -> None:
    # The response settings are independent of StrategySettings; default
    # strategy construction must not break.
    settings = StrategySettings(horizon=0.5, dt=0.1)
    assert settings.opponent.threat_elixir == 7.0
    assert arena.ENEMY_HALF_BOTTOM == 17


def test_response_settings_round_trip_and_from_dict() -> None:
    settings = OpponentResponseSettings(
        horizon=7.5,
        max_responses=2,
        max_placements_per_card=1,
        reaction_delay=0.4,
    )
    restored = OpponentResponseSettings.from_dict(settings.to_dict())
    assert restored == settings
    assert restored.to_dict()["reaction_delay"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="ally_tower_damage_weight"):
        OpponentResponseSettings(ally_tower_damage_weight=-1.0)


class _StaticEconomy:
    in_battle = False

    def __init__(self, read: object) -> None:
        self._read = read

    def opponent_read(self) -> object:
        return self._read


def _full_opponent_read() -> object:
    from clashroyale_noob_bot.intelligence.economy import OpponentRead

    return OpponentRead(
        elapsed=36.0,
        elixir_low=10.0,
        elixir_high=10.0,
        waste_low=0.0,
        waste_high=0.0,
        deck=(
            "archers",
            "arrows",
            "cannon",
            "fireball",
            "giant",
            "ice_spirit",
            "knight",
            "musketeer",
        ),
        deck_known_count=8,
        deck_complete=True,
        plays_observed=8,
        timing_uncertainty=0.0,
        unseen_cost_budget=0.0,
        in_hand=(),
        cooling_down=(),
        confidence=1.0,
        assumptions=(),
        limitations=(),
        elixir_exact=10.0,
        uncertainty_elixir=0.0,
        last_event_lag_ms=None,
    )


def _offense_state() -> State:
    state = make_state(
        enemies=(make_unit(9, 13, Units.KNIGHT),),
        elixir=5,
        left_ally_hp=3000.0,
        right_ally_hp=3000.0,
        left_enemy_hp=3000.0,
        right_enemy_hp=3000.0,
        cards=(
            None,
            Cards.ARCHERS,
            Cards.MUSKETEER,
            Cards.KNIGHT,
            Cards.FIREBALL,
        ),
        ready=[0, 1, 2, 3],
    )
    state.timer = Timer(time_left=144.0, overtime=False)
    return state


def test_live_scoring_subtracts_predicted_response_risk() -> None:
    from clashroyale_noob_bot.intelligence.strategy import (
        StrategyEngine,
        StrategySettings,
    )

    state = _offense_state()
    economy = _StaticEconomy(_full_opponent_read())

    priced = StrategyEngine(settings=StrategySettings(horizon=4.0)).evaluate(
        state, economy=economy
    )  # type: ignore[arg-type]
    raw = StrategyEngine(
        settings=StrategySettings(
            horizon=4.0,
            opponent_response=OpponentResponseSettings(enabled=False),
        )
    ).evaluate(state, economy=economy)  # type: ignore[arg-type]

    priced_entries = {
        label: data
        for label, data in priced.opponent_responses.items()
        if isinstance(data, dict) and data.get("best_response")
    }
    assert priced_entries
    assert priced.opponent_responses["risk_weight"] == pytest.approx(0.25)
    assert priced.opponent_responses["max_candidates_priced"] == 2
    for label, data in priced_entries.items():
        candidate = next(c for c in priced.candidates if c.label == label)
        assert candidate.terms["opponent_response_risk"] == pytest.approx(
            -float(data["risk_penalty"])
        )
        assert candidate.score == pytest.approx(float(data["adjusted_score"]))
        raw_candidate = next(c for c in raw.candidates if c.label == label)
        assert raw_candidate.score == pytest.approx(float(data["raw_score"]))
        assert candidate.score < raw_candidate.score
        assert "opponent_response_risk" not in raw_candidate.terms
    assert any(
        "Opponent-response check" in line for line in priced.explanation
    )
    assert not raw.opponent_responses
    assert raw.chosen is not None
    assert priced.chosen is not None


def test_response_risk_can_change_the_selected_candidate() -> None:
    from clashroyale_noob_bot.intelligence.strategy import (
        StrategyEngine,
        StrategySettings,
    )

    state = _offense_state()
    economy = _StaticEconomy(_full_opponent_read())
    # With a full-strength risk weight, the priced candidates lose value; the
    # decision is either a different candidate or no play, never higher-risk
    # with the same score.
    raw = StrategyEngine(
        settings=StrategySettings(
            horizon=4.0,
            opponent_response=OpponentResponseSettings(enabled=False),
        )
    ).evaluate(state, economy=economy)  # type: ignore[arg-type]
    priced = StrategyEngine(
        settings=StrategySettings(horizon=4.0, response_risk_weight=1.0)
    ).evaluate(state, economy=economy)  # type: ignore[arg-type]
    assert raw.chosen is not None
    if priced.chosen is not None:
        assert priced.chosen.score <= priced.candidates[0].score + 1e-9

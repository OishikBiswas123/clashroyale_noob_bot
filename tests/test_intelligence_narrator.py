"""Plain-English narration built only from calculated decision numbers."""

from __future__ import annotations

from clashroyale_noob_bot.game.cards import Cards
from clashroyale_noob_bot.game.timer import Timer
from clashroyale_noob_bot.game.units import Units
from clashroyale_noob_bot.intelligence.narrator import narrate, plain_sentences
from clashroyale_noob_bot.intelligence.strategy import (
    DecisionRecord,
    StrategyEngine,
    StrategySettings,
)
from tests.conftest import make_state, make_unit


def _offense_decision() -> DecisionRecord:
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
        ready=(0, 1, 2, 3),
    )
    state.timer = Timer(time_left=144.0, overtime=False)
    return StrategyEngine(settings=StrategySettings(horizon=4.0)).evaluate(
        state
    )


def test_narration_has_headline_details_and_provenance() -> None:
    decision = _offense_decision()
    narration = narrate(decision)
    assert narration["provenance"]
    assert "elixir" in str(narration["provenance"])
    headline = str(narration["headline"])
    assert decision.chosen is not None
    assert "Playing" in headline
    assert str(decision.chosen.card_key).replace("_", " ").title() in headline
    assert f"({decision.chosen.tile_x}, {decision.chosen.tile_y})" in headline
    assert "elixir" in " ".join(plain_sentences(decision))
    assert isinstance(narration["details"], list)
    assert isinstance(narration["caveats"], list)


def test_narration_holds_elixir_when_no_play_clears_the_bar() -> None:
    state = make_state(
        elixir=2,
        left_ally_hp=3000.0,
        right_ally_hp=3000.0,
        left_enemy_hp=3000.0,
        right_enemy_hp=3000.0,
        cards=(None, Cards.ARCHERS, Cards.KNIGHT, Cards.FIREBALL, Cards.GIANT),
        ready=(0, 1, 2, 3),
    )
    decision = StrategyEngine().evaluate(state)
    assert decision.chosen is None
    narration = narrate(decision)
    assert narration["headline"].startswith("I'm holding elixir")
    assert "bar" in narration["headline"]


def test_narration_labels_uncertain_opponent_elixir_as_an_estimate() -> None:
    decision = _offense_decision()
    payload = decision.to_dict()
    payload["opponent"] = {
        "available": True,
        "elixir_exact": 5.42,
        "uncertainty_elixir": 1.5,
        "elixir_high": 6.92,
        "deck_known_count": 3,
        "confidence": 0.5,
    }
    text = " ".join(plain_sentences(payload))
    assert "estimated at 5.42 elixir" in text
    assert "give or take 1.50" in text
    assert "3 of their 8 cards" in text

    payload["opponent"] = {
        "available": True,
        "elixir_exact": 4.25,
        "uncertainty_elixir": 0.0,
        "elixir_high": 4.25,
        "deck_known_count": 8,
        "confidence": 1.0,
    }
    text = " ".join(plain_sentences(payload))
    assert "Opponent has exactly 4.25 elixir." in text


def test_narration_reports_defense_reason_and_response_risk() -> None:
    decision = _offense_decision()
    payload = decision.to_dict()
    payload["decision"] = "archers"
    payload["decision_basis"] = "defense"
    payload["chosen"] = {
        "card_key": "archers",
        "tile_x": 3,
        "tile_y": 10,
        "cost": 3,
        "score": 42.0,
        "terms": {},
        "delta_vs_do_nothing": {},
    }
    payload["defense"] = {
        "action": "defend",
        "reason": "Urgent defense (tank:knight): archers prevents 240.0 tower HP for 3 elixir.",
    }
    payload["opponent_responses"] = {
        "archers at (3, 10)": {
            "risk_penalty": 12.5,
            "best_response": {
                "card_key": "arrows",
                "threat_score": 50.0,
                "confidence": 0.75,
            },
        }
    }
    text = " ".join(plain_sentences(payload))
    assert "Defending with Archers at (3, 10) for 3 elixir" in text
    assert "Arrows" in text
    assert "12.5 points" in text


def test_narration_reports_endgame_and_threat_numbers() -> None:
    decision = _offense_decision()
    payload = decision.to_dict()
    payload["endgame"] = {
        "in_endgame": True,
        "in_overtime": False,
        "time_left": 40.0,
        "elixir_phase": "double",
        "ally_total_hp": 1800.0,
        "enemy_total_hp": 900.0,
        "damage_multiplier": 1.5,
    }
    text = " ".join(plain_sentences(payload))
    assert "40s left" in text
    assert "1800 HP" in text
    assert "900 HP" in text
    assert "x1.5" in text

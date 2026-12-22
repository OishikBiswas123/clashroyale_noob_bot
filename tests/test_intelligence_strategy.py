"""Strategic evaluation, scenario encoding and honest explanations."""

import pytest

from clashroyale_noob_bot.game.cards import Cards
from clashroyale_noob_bot.game.towers import Tower, Towers
from clashroyale_noob_bot.game.units import (
    Position,
    Unit,
    UnitCategory,
    UnitDetection,
    Units,
)
from clashroyale_noob_bot.intelligence.simulator import (
    Scenario,
    Side,
    SpellCast,
    run_simulation,
)
from clashroyale_noob_bot.intelligence.strategy import (
    MacroSettings,
    ScenarioError,
    StrategyEngine,
    StrategySettings,
    StrategyWeights,
    outcome_vector,
    scenario_from_dict,
    score_delta,
    score_terms,
)
from tests.conftest import make_state, make_unit


def _settings(**overrides: object) -> StrategySettings:
    values: dict[str, object] = {
        "horizon": 4.0,
        "dt": 0.1,
        "max_candidates_per_card": 8,
    }
    values.update(overrides)
    return StrategySettings(**values)  # type: ignore[arg-type]


def _state(
    *,
    enemies: tuple[UnitDetection, ...] = (),
    allies: tuple[UnitDetection, ...] = (),
    elixir: int = 10,
    hand: tuple[object, ...] = (
        None,
        Cards.ARCHERS,
        Cards.MUSKETEER,
        Cards.KNIGHT,
        Cards.FIREBALL,
    ),
    left_enemy_hp: float = 3000.0,
    right_enemy_hp: float = 3000.0,
) -> object:
    return make_state(
        allies=allies,
        enemies=enemies,
        elixir=elixir,
        left_enemy_hp=left_enemy_hp,
        right_enemy_hp=right_enemy_hp,
        left_ally_hp=3000.0,
        right_ally_hp=3000.0,
        cards=hand,  # type: ignore[arg-type]
        ready=[0, 1, 2, 3],
    )


def test_doing_nothing_is_the_baseline_and_is_chosen_when_no_play_pays() -> (
    None
):
    state = _state()
    decision = StrategyEngine(
        settings=_settings(horizon=0.2, macro=MacroSettings(enabled=False))
    ).evaluate(state)
    assert decision.chosen is None
    assert decision.to_play() is None
    assert decision.no_op.score == 0.0
    assert decision.no_op.outcome == outcome_vector(
        run_simulation(
            scenario_from_dict(
                {
                    "towers": {
                        "left_enemy_princess": 3000.0,
                        "right_enemy_princess": 3000.0,
                        "left_ally_princess": 3000.0,
                        "right_ally_princess": 3000.0,
                    },
                    "duration": 0.2,
                    "dt": 0.1,
                }
            )
        ),
        elixir_spent=0.0,
    )
    assert all(candidate.score <= 0 for candidate in decision.candidates)
    assert not decision.candidates or all(
        abs(candidate.score) > 0 for candidate in decision.candidates
    )
    assert any(
        "no candidate play produced a positive calculated improvement" in line
        for line in decision.explanation
    )


def test_every_candidate_is_compared_with_do_nothing_using_simulated_delta() -> (
    None
):
    state = _state(
        enemies=(make_unit(9, 13, Units.KNIGHT),),
        elixir=5,
    )
    decision = StrategyEngine(settings=_settings()).evaluate(state)
    chosen = decision.chosen
    assert chosen is not None
    assert chosen.score > 0
    assert chosen.card_key == "archers"
    assert chosen.hand_index == 0
    assert chosen.kind == "troop"
    assert chosen.cost == 3
    assert chosen.delta["enemy_unit_damage"] > 0
    for key, value in chosen.outcome.items():
        assert chosen.delta[key] == pytest.approx(
            value - decision.no_op.outcome[key]
        )
    assert chosen.explanation[0] == (
        f"{chosen.label} scored {chosen.score:+.2f} versus doing nothing."
    )
    assert "Score terms:" in chosen.explanation[1]
    assert "elixir spent 3" in chosen.explanation[2]
    assert "enemy unit damage" in chosen.explanation[2]
    assert decision.candidates[0].score >= decision.candidates[-1].score
    # Doing nothing is the zero point, not one of the ranked candidates.
    assert decision.candidates[0].is_no_op is False
    assert decision.no_op.is_no_op is True


def test_cheaper_sufficient_defense_beats_expensive_overkill() -> None:
    state = _state(
        enemies=(make_unit(9, 13, Units.KNIGHT),),
        elixir=5,
        hand=(
            None,
            Cards.ARCHERS,
            Cards.MUSKETEER,
            Cards.KNIGHT,
            Cards.FIREBALL,
        ),
    )
    decision = StrategyEngine(settings=_settings()).evaluate(state)
    assert decision.chosen is not None
    assert decision.chosen.card_key == "archers"
    archers_best = decision.chosen.score
    musketeer_scores = [
        item.score
        for item in decision.candidates
        if item.card_key == "musketeer"
    ]
    assert musketeer_scores
    assert archers_best > max(musketeer_scores)
    assert decision.chosen.outcome["ally_tower_damage"] == 0.0


def test_spell_value_from_clustered_targets() -> None:
    enemies = (
        make_unit(8, 22, Units.ARCHER),
        make_unit(9, 22, Units.ARCHER),
        make_unit(10, 22, Units.ARCHER),
    )
    state = _state(
        enemies=enemies,
        elixir=4,
        hand=(
            None,
            Cards.ARROWS,
            Cards.FIREBALL,
            Cards.KNIGHT,
            Cards.MUSKETEER,
        ),
    )
    decision = StrategyEngine(settings=_settings(horizon=2.0)).evaluate(state)
    assert decision.chosen is not None
    assert decision.chosen.kind == "spell"
    assert decision.chosen.card_key == "arrows"
    assert decision.chosen.outcome["enemy_unit_damage"] == 912.0
    assert decision.chosen.delta["elixir_spent"] == 3.0
    assert any(
        "multi-wave" in reason for reason in decision.chosen.limitations
    )


def test_endgame_tower_destruction_weight_changes_priority() -> None:
    state = _state(
        elixir=10,
        left_enemy_hp=3000.0,
        right_enemy_hp=200.0,
        hand=(
            None,
            Cards.MUSKETEER,
            Cards.KNIGHT,
            Cards.ARCHERS,
            Cards.FIREBALL,
        ),
    )
    settings = _settings(
        horizon=10.0,
        weights=StrategyWeights(enemy_tower_destroyed=1000.0),
    )
    decision = StrategyEngine(settings=settings).evaluate(state)
    assert decision.chosen is not None
    # With tower destruction heavily weighted, the chosen opening play (the
    # first step of the best macro plan when it drives) must kill the tower.
    assert decision.chosen.card_key in {"musketeer", "archers"}
    assert decision.chosen.tile_x is not None
    assert decision.chosen.tile_x >= 13
    assert decision.chosen.outcome["enemy_towers_destroyed"] == 1.0
    assert (
        decision.chosen.simulation.tower_hp_after["right_enemy_princess"]
        == 0.0
    )
    assert decision.chosen.terms["enemy_towers_destroyed"] == 1000.0
    assert decision.chosen.terms["enemy_tower_damage"] > 0


def test_unknown_levels_and_units_are_flagged_not_silently_assumed() -> None:
    state = _state(enemies=(make_unit(9, 13, Units.KNIGHT),))
    settings = _settings(own_level=9, opponent_level=8, tower_level=10)
    decision = StrategyEngine(settings=settings).evaluate(state)
    assert "Own card and unit level assumed 9." in decision.assumptions
    assert "Opponent unit level assumed 8." in decision.assumptions
    assert any(
        "Tower level not read" in reason and "assumed 10" in reason
        for reason in decision.limitations
    )
    assert any(
        "Tower level not read" in reason
        for reason in decision.no_op.limitations
    )
    assert any(
        "Tower HP not read yet" in reason for reason in decision.limitations
    )
    assert "Calculation limitations:" in decision.explanation[-1]


def test_read_tower_levels_remove_tower_level_assumption() -> None:
    state = _state(enemies=(make_unit(9, 13, Units.KNIGHT),))
    full_towers = {
        name: Tower(hp=3000.0, level=9)
        for name in (
            "left_enemy_princess",
            "right_enemy_princess",
            "left_ally_princess",
            "right_ally_princess",
            "enemy_king",
            "ally_king",
        )
    }
    state.towers = Towers(**full_towers)
    decision = StrategyEngine(settings=_settings(tower_level=10)).evaluate(
        state
    )
    assert not any(
        "Tower level not read" in reason for reason in decision.limitations
    )
    assert "Tower HP not read yet" not in " ".join(decision.limitations)


def test_unknown_detected_unit_is_omitted_with_explanation() -> None:
    mystery = UnitDetection(
        Unit("mystery_unit", UnitCategory.TROOP), Position(0.9, 9, 13)
    )
    state = _state(enemies=(mystery,))
    decision = StrategyEngine(settings=_settings()).evaluate(state)
    assert any(
        "mystery_unit" in reason and "omitted from simulation" in reason
        for reason in decision.limitations
    )


def test_secondary_unmodelled_units_are_flagged_for_cards() -> None:
    state = _state(
        enemies=(make_unit(9, 13, Units.KNIGHT),),
        elixir=6,
        hand=(None, Cards.WITCH, Cards.ARCHERS, Cards.KNIGHT, Cards.MUSKETEER),
    )
    decision = StrategyEngine(settings=_settings()).evaluate(state)
    assert any(
        "witch" in reason
        and "skeleton" in reason
        and "no spawn count" in reason
        for reason in decision.limitations
    )
    witch_candidates = [
        item for item in decision.candidates if item.card_key == "witch"
    ]
    assert witch_candidates
    assert all(
        any("no spawn count" in reason for reason in item.limitations)
        for item in witch_candidates
    )


def test_evaluation_is_deterministic_and_tie_break_is_stable() -> None:
    state = _state(
        enemies=(make_unit(9, 13, Units.KNIGHT),),
        elixir=5,
    )
    engine = StrategyEngine(settings=_settings())
    first = engine.evaluate(state)
    second = engine.evaluate(state)
    assert first.to_dict() == second.to_dict()
    if first.chosen is not None:
        assert second.chosen is not None
        assert first.chosen.label == second.chosen.label


def test_score_terms_and_delta_have_expected_signs() -> None:
    weights = StrategyWeights()
    delta = {
        "enemy_tower_damage": 100.0,
        "enemy_unit_damage": 20.0,
        "enemy_towers_destroyed": 0.0,
        "ally_tower_damage": 10.0,
        "ally_unit_damage": 5.0,
        "ally_towers_destroyed": 0.0,
    }
    terms = score_terms(delta, cost=4.0, weights=weights)
    assert terms["enemy_tower_damage"] == 100.0
    assert terms["enemy_unit_damage"] == 9.0
    assert terms["ally_tower_damage"] == -12.5
    assert terms["ally_unit_damage"] == -0.75
    assert terms["elixir_spent"] == -5.0
    assert score_delta(delta, cost=4.0, weights=weights) == pytest.approx(
        sum(terms.values())
    )
    assert (
        score_delta(dict.fromkeys(delta, 0.0), cost=0.0, weights=weights)
        == 0.0
    )


def test_strategy_settings_from_dict_accepts_flat_and_nested_weights() -> None:
    settings = StrategySettings.from_dict(
        {
            "own_level": 9,
            "opponent_level": 10,
            "tower_level": 8,
            "horizon": 5.5,
            "dt": 0.05,
            "max_candidates_per_card": 4,
            "enemy_tower_damage_weight": 2.0,
            "weights": {"elixir_spent": 0.5},
        }
    )
    assert settings.own_level == 9
    assert settings.opponent_level == 10
    assert settings.tower_level == 8
    assert settings.horizon == 5.5
    assert settings.dt == 0.05
    assert settings.max_candidates_per_card == 4
    assert settings.weights.enemy_tower_damage == 2.0
    assert settings.weights.elixir_spent == 0.5
    with pytest.raises(ValueError, match="own_level"):
        StrategySettings.from_dict({"own_level": 0})
    with pytest.raises(ValueError, match="horizon"):
        StrategySettings.from_dict({"horizon": 0})
    with pytest.raises(ValueError, match="integer"):
        StrategySettings.from_dict({"max_candidates_per_card": 1.5})
    with pytest.raises(ValueError, match="weights"):
        StrategySettings.from_dict({"weights": []})
    with pytest.raises(ValueError, match="non-negative"):
        StrategyWeights(enemy_tower_damage=-1.0)


def test_scenario_from_dict_builds_a_runnable_scenario() -> None:
    raw = {
        "allies": [
            {
                "side": "ally",
                "card": "archers",
                "unit": "archer",
                "tile": [2, 10],
                "count": 2,
                "already_deployed": True,
            }
        ],
        "enemies": [
            {
                "card": "archers",
                "unit": "archer",
                "point": [4.5, 24.5],
                "count": 1,
                "already_deployed": True,
            },
            {
                "card": "archers",
                "unit": "archer",
                "tile_x": 5,
                "tile_y": 24,
                "count": 1,
                "already_deployed": True,
            },
        ],
        "towers": {
            "left_enemy_princess": {"level": 11},
            "right_enemy_princess": {"hp": 1000, "level": 11},
        },
        "spells": [{"card": "arrows", "point": [4.5, 24.5], "level": 11}],
        "duration": 1.0,
        "dt": 0.05,
    }
    scenario = scenario_from_dict(raw)
    assert isinstance(scenario, Scenario)
    assert len(scenario.allies) == 1
    assert scenario.allies[0].count == 2
    assert scenario.allies[0].point == (2.5, 10.5)
    assert len(scenario.enemies) == 2
    assert scenario.enemies[0].side is Side.ENEMY
    assert scenario.enemies[1].point == (5.5, 24.5)
    assert scenario.spells == (
        SpellCast(Side.ALLY, "arrows", (4.5, 24.5), level=11),
    )
    assert tuple((t.name, t.hp, t.level) for t in scenario.towers) == (
        ("left_enemy_princess", None, 11),
        ("right_enemy_princess", 1000.0, 11),
    )
    result = run_simulation(scenario)
    assert result.kills["ally"] == 2
    assert any("multi-wave" in reason for reason in result.incomplete_reasons)


def test_scenario_from_dict_accepts_tower_list_and_numeric_hp() -> None:
    scenario = scenario_from_dict(
        {
            "towers": [
                {"name": "left_enemy_princess", "hp": 500, "active": False}
            ],
            "duration": 1.0,
            "dt": 0.1,
        }
    )
    assert len(scenario.towers) == 1
    assert scenario.towers[0].hp == 500.0
    assert scenario.towers[0].active is False
    scenario = scenario_from_dict(
        {
            "towers": {"left_enemy_princess": 500},
            "duration": 1.0,
            "dt": 0.1,
        }
    )
    assert scenario.towers[0].hp == 500.0


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ([], "scenario must be an object"),
        ({"bogus": 1}, "unknown field"),
        ({"duration": 0}, "duration must be positive"),
        ({"dt": -1}, "dt must be positive"),
        ({"allies": "x"}, "allies must be a list"),
        ({"allies": [{}]}, "card is required"),
        (
            {"allies": [{"card": "archers", "unit": "archer"}]},
            "point, tile or tile_x/tile_y is required",
        ),
        (
            {
                "allies": [
                    {
                        "card": "archers",
                        "unit": "archer",
                        "point": [99, 1],
                    }
                ]
            },
            "inside the",
        ),
        (
            {
                "allies": [
                    {
                        "side": "enemy",
                        "card": "archers",
                        "unit": "archer",
                        "tile": [1, 1],
                    }
                ]
            },
            "conflicts",
        ),
        (
            {
                "allies": [
                    {
                        "card": "archers",
                        "unit": "archer",
                        "tile": [18, 1],
                    }
                ]
            },
            "between 0 and 17",
        ),
        (
            {
                "allies": [
                    {
                        "card": "archers",
                        "unit": "archer",
                        "tile": [1, 1],
                        "count": 0,
                    }
                ]
            },
            "count must be between",
        ),
        (
            {
                "allies": [
                    {
                        "card": "archers",
                        "unit": "archer",
                        "tile": [1, 1],
                        "already_deployed": 1,
                    }
                ]
            },
            "true or false",
        ),
        (
            {"spells": [{"card": "arrows", "tile": [1, 1], "delay": -1}]},
            "delay must be >= 0",
        ),
        (
            {"towers": {"unknown_tower": {}}},
            "unknown tower name",
        ),
        (
            {
                "towers": [
                    {"name": "left_enemy_princess"},
                    {"name": "left_enemy_princess"},
                ]
            },
            "duplicate tower",
        ),
        (
            {"towers": {"left_enemy_princess": {"bogus": 1}}},
            "unknown field",
        ),
    ],
)
def test_scenario_from_dict_reports_structural_errors(
    raw: object, message: str
) -> None:
    with pytest.raises(ScenarioError, match=message):
        scenario_from_dict(raw)  # type: ignore[arg-type]


def test_scenario_from_dict_keeps_unknown_card_for_simulator_report() -> None:
    scenario = scenario_from_dict(
        {
            "allies": [
                {
                    "card": "not_a_card",
                    "unit": "not_a_unit",
                    "tile": [1, 1],
                }
            ],
            "duration": 0.5,
            "dt": 0.1,
        }
    )
    result = run_simulation(scenario)
    assert not result.complete
    assert any(
        "cannot spawn" in reason for reason in result.incomplete_reasons
    )


def test_chosen_score_reports_macro_plan_score() -> None:
    from types import SimpleNamespace

    from clashroyale_noob_bot.intelligence.strategy import DecisionRecord

    record = DecisionRecord(
        chosen=SimpleNamespace(score=-5.0),  # type: ignore[arg-type]
        no_op=SimpleNamespace(),  # type: ignore[arg-type]
        candidates=(),
        horizon=6.0,
        dt=0.1,
        elixir=10,
        weights={},
        assumptions=(),
        limitations=(),
        explanation=(),
        chosen_macro_plan=SimpleNamespace(score=42.5),  # type: ignore[arg-type]
    )
    assert record.chosen_score == pytest.approx(42.5)

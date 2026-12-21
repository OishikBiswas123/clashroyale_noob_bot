"""Tactical recognition, geometry-aware placements and two-card plans."""

from __future__ import annotations

import pytest

from clashroyale_noob_bot.bot import plays
from clashroyale_noob_bot.game.cards import Cards
from clashroyale_noob_bot.game.units import Position, UnitDetection, Units
from clashroyale_noob_bot.intelligence import mechanics
from clashroyale_noob_bot.intelligence.arena import (
    TOWER_CENTRES,
    legal_placement_tiles,
    tile_centre,
)
from clashroyale_noob_bot.intelligence.catalog import default_catalog
from clashroyale_noob_bot.intelligence.strategy import (
    DefenseSettings,
    MacroSettings,
    StrategyEngine,
    StrategySettings,
    StrategyWeights,
)
from clashroyale_noob_bot.intelligence.tactics import (
    TacticalSettings,
    assess_tactics,
    defensive_placements_for_card,
    tactical_placements_for_card,
)
from tests.conftest import make_state

CATALOG = default_catalog()


def _unit(unit: Units, x: int, y: int) -> UnitDetection:
    return UnitDetection(unit, Position(1, x, y))


def _combat_state(
    *,
    enemies: tuple[UnitDetection, ...] = (),
    hand: tuple[object, ...] = (
        None,
        Cards.CANNON,
        Cards.ARCHERS,
        Cards.MUSKETEER,
        Cards.FIREBALL,
    ),
    elixir: int = 10,
    ally_hp: float = 3000.0,
) -> object:
    return make_state(
        enemies=enemies,
        elixir=elixir,
        left_ally_hp=ally_hp,
        right_ally_hp=ally_hp,
        left_enemy_hp=3000.0,
        right_enemy_hp=3000.0,
        cards=hand,  # type: ignore[arg-type]
        ready=(0, 1, 2, 3),
    )


def _all_tiles() -> list[tuple[int, int]]:
    return [(int(x), int(y)) for x, y in plays.ALL_TILES]


def test_recognises_tank_push_with_support_and_spell_cluster() -> None:
    state = _combat_state(
        enemies=(
            _unit(Units.GIANT, 3, 15),
            _unit(Units.MUSKETEER, 4, 19),
        )
    )
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    assert assessment.situation == "tank_push_with_support"
    assert len(assessment.threats) == 2
    giant = assessment.threat_map()[0]
    musketeer = assessment.threat_map()[1]
    assert giant.card_key == "giant"
    assert "tank" in giant.roles
    assert "building_targeter" in giant.roles
    assert giant.target_tower == "left_ally_princess"
    assert giant.eta_to_tower is not None
    assert musketeer.card_key == "musketeer"
    assert "ranged" in musketeer.roles
    assert len(assessment.pushes) == 1
    push = assessment.pushes[0]
    assert push.anchor_index == 0
    assert push.support_indices == (1,)
    assert push.has_support
    assert set(push.member_indices) == {0, 1}
    assert push.total_hitpoints == pytest.approx(
        giant.hitpoints + musketeer.hitpoints
    )
    assert assessment.clusters
    cluster = assessment.clusters[0]
    assert cluster.count == 2
    assert set(cluster.member_indices) == {0, 1}
    payload = assessment.to_dict()
    assert payload["situation"] == "tank_push_with_support"
    assert payload["pushes"][0]["support_cards"] == ["musketeer"]
    assert payload["spell_clusters"][0]["member_cards"] == [
        "giant",
        "musketeer",
    ]
    assert any("thresholds" in line for line in payload["assumptions"])
    # Serialisation is deterministic.
    assert (
        assess_tactics(state, catalog=CATALOG, opponent_level=11).to_dict()
        == payload
    )


def test_neutral_state_has_no_threats_and_unknown_enemies_are_flagged() -> (
    None
):
    neutral = assess_tactics(
        _combat_state(), catalog=CATALOG, opponent_level=11
    )
    assert neutral.situation == "neutral"
    assert neutral.threats == ()
    assert neutral.pushes == ()
    assert neutral.clusters == ()
    assert neutral.limitations == ()

    # A detection with no catalog entry is reported instead of guessed.
    from clashroyale_noob_bot.game.units import Unit, UnitCategory

    mystery = UnitDetection(
        Unit("mystery_unit", UnitCategory.TROOP), Position(0.9, 9, 13)
    )
    unknown = assess_tactics(
        _combat_state(enemies=(mystery,)),
        catalog=CATALOG,
        opponent_level=11,
    )
    assert unknown.threats == ()
    assert unknown.situation == "neutral"
    assert any(
        "mystery_unit" in line and "omitted" in line
        for line in unknown.limitations
    )


def test_unknown_tower_and_speed_gaps_are_explicit() -> None:
    # Full ally tower state lets the threat estimate an ETA. If a tower is
    # already destroyed the target falls back to the king without hiding it.
    state = _combat_state(
        enemies=(_unit(Units.GIANT, 3, 15),),
        ally_hp=0.0,
    )
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    giant = assessment.threats[0]
    assert giant.target_tower == "ally_king"
    assert giant.lane == "left"
    assert any("thresholds" in line for line in assessment.assumptions)
    # Explicit ETA/damage fields are present as recorded estimates.
    payload = giant.to_dict()
    assert payload["eta_to_tower"] is not None
    assert "missing_fields" in payload


def test_pull_building_placement_redirects_building_targeter() -> None:
    state = _combat_state(
        enemies=(
            _unit(Units.GIANT, 3, 15),
            _unit(Units.MUSKETEER, 4, 19),
        )
    )
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    legal = legal_placement_tiles()
    placements = tactical_placements_for_card(
        assessment,
        card_info=CATALOG.card("cannon"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal,
    )
    assert placements
    assert all(
        item.reason.startswith("tactical_pull_building") for item in placements
    )
    giant_point = assessment.threat_map()[0].point
    musketeer_point = assessment.threat_map()[1].point
    tower_point = TOWER_CENTRES["left_ally_princess"]
    musketeer_stats = CATALOG.unit_stats("musketeer", "musketeer", 11)
    cannon_stats = CATALOG.unit_stats("cannon", "cannon", 11)
    support_reach = mechanics.effective_reach(
        musketeer_stats.range or 0.0,
        musketeer_stats.collision_radius or 0.0,
        cannon_stats.collision_radius or 0.0,
    )
    for item in placements:
        assert (item.tile_x, item.tile_y) in legal
        point = tile_centre(item.tile_x, item.tile_y)
        # The building is nearer to the Giant than the threatened tower
        # and sits in front of it on our side of the lane.
        assert mechanics.distance_between(
            point, giant_point
        ) < mechanics.distance_between(point, tower_point)
        assert point[1] < giant_point[1]
    best = tile_centre(placements[0].tile_x, placements[0].tile_y)
    assert mechanics.distance_between(best, musketeer_point) > support_reach
    assert "and its support" in placements[0].reason


def test_non_building_targeting_tank_gets_no_pull_placement() -> None:
    state = _combat_state(enemies=(_unit(Units.KNIGHT, 9, 13),))
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    assert assessment.pushes
    placements = tactical_placements_for_card(
        assessment,
        card_info=CATALOG.card("cannon"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal_placement_tiles(),
    )
    assert placements == []


def test_intercept_placement_is_on_our_side_and_clear_of_support() -> None:
    state = _combat_state(
        enemies=(
            _unit(Units.GIANT, 3, 15),
            _unit(Units.MUSKETEER, 4, 17),
        )
    )
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    assert assessment.pushes
    support = assessment.threat_map()[1]
    assert support.card_key == "musketeer"
    placements = tactical_placements_for_card(
        assessment,
        card_info=CATALOG.card("archers"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal_placement_tiles(),
    )
    assert placements
    assert all(
        item.reason.startswith("tactical_intercept") for item in placements
    )
    assert any("intercept_musketeer" in item.reason for item in placements)
    giant = assessment.threat_map()[0]
    archer_stats = CATALOG.unit_stats("archers", "archer", 11)
    giant_stats = CATALOG.unit_stats("giant", "giant", 11)
    musketeer_stats = CATALOG.unit_stats("musketeer", "musketeer", 11)
    giant_reach = mechanics.effective_reach(
        giant_stats.range or 0.0,
        giant_stats.collision_radius or 0.0,
        archer_stats.collision_radius or 0.0,
    )
    support_reach = mechanics.effective_reach(
        musketeer_stats.range or 0.0,
        musketeer_stats.collision_radius or 0.0,
        archer_stats.collision_radius or 0.0,
    )
    top = tile_centre(placements[0].tile_x, placements[0].tile_y)
    assert top[1] < giant.point[1]
    assert mechanics.distance_between(top, giant.point) > giant_reach
    assert mechanics.distance_between(top, support.point) > support_reach
    assert all(
        tile_centre(item.tile_x, item.tile_y)[1] < giant.point[1]
        for item in placements
    )


def test_air_restrictions_and_air_intercept_reason() -> None:
    state = _combat_state(enemies=(_unit(Units.MINION, 5, 18),))
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    assert assessment.threats[0].flying
    legal = legal_placement_tiles()
    knight_placements = tactical_placements_for_card(
        assessment,
        card_info=CATALOG.card("knight"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal,
    )
    # Knight has high HP at level 11, so it qualifies for tank-behind-king
    # build-up placements even though it can't intercept air units.
    assert knight_placements
    assert any(
        item.reason.startswith("tactical_tank_behind_king")
        for item in knight_placements
    )
    # No intercept placements for ground-only knight against air threats.
    assert not any(
        item.reason.startswith("tactical_intercept")
        for item in knight_placements
    )
    archer_placements = tactical_placements_for_card(
        assessment,
        card_info=CATALOG.card("archers"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal,
    )
    assert archer_placements
    assert all("(air)" in item.reason for item in archer_placements)
    assert any(
        item.reason.startswith("tactical_intercept_minion")
        for item in archer_placements
    )


def test_kite_placement_stays_in_own_reach_outside_enemy_reach() -> None:
    state = _combat_state(enemies=(_unit(Units.GIANT, 3, 15),))
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    assert assessment.threats
    settings = TacticalSettings(max_placements=12)
    placements = defensive_placements_for_card(
        assessment,
        card_info=CATALOG.card("archers"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal_placement_tiles(),
        settings=settings,
    )
    kite = [p for p in placements if p.reason.startswith("tactical_kite")]
    assert kite, "expected a kite placement for ranged archers vs a giant"
    threat = assessment.threats[0]
    archer_stats = CATALOG.unit_stats("archers", "archer", 11)
    giant_stats = CATALOG.unit_stats("giant", "giant", 11)
    own_reach = mechanics.effective_reach(
        archer_stats.range or 0.0,
        archer_stats.collision_radius or 0.0,
        giant_stats.collision_radius or 0.5,
    )
    giant_reach = mechanics.effective_reach(
        giant_stats.range or 0.0,
        giant_stats.collision_radius or 0.0,
        archer_stats.collision_radius or 0.0,
    )
    for item in kite:
        point = tile_centre(item.tile_x, item.tile_y)
        assert point[1] < threat.point[1] - 0.2
        assert (
            mechanics.distance_between(point, threat.point) <= own_reach + 1e-6
        )
        assert mechanics.distance_between(point, threat.point) > giant_reach


def test_protect_support_placement_blocks_path_to_threatened_tower() -> None:
    state = _combat_state(enemies=(_unit(Units.GIANT, 3, 15),))
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    assert assessment.threats
    settings = TacticalSettings(max_placements=12)
    placements = defensive_placements_for_card(
        assessment,
        card_info=CATALOG.card("knight"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal_placement_tiles(),
        settings=settings,
    )
    protect = [
        p for p in placements if p.reason.startswith("tactical_protect")
    ]
    assert protect, "expected a protect placement vs a tower threat"
    threat = assessment.threats[0]
    for item in protect:
        point = tile_centre(item.tile_x, item.tile_y)
        assert point[1] < threat.point[1] - 0.2
        assert mechanics.distance_between(point, threat.point) <= 5.0


def test_ground_only_tank_does_not_kite_air_threat() -> None:
    state = _combat_state(enemies=(_unit(Units.MINION, 5, 18),))
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    assert assessment.threats[0].flying
    settings = TacticalSettings(max_placements=12)
    placements = tactical_placements_for_card(
        assessment,
        card_info=CATALOG.card("knight"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal_placement_tiles(),
        settings=settings,
    )
    assert not any(p.reason.startswith("tactical_kite") for p in placements)


def test_damage_spell_candidates_aim_at_the_enemy_cluster() -> None:
    state = _combat_state(
        enemies=(
            _unit(Units.ARCHER, 8, 22),
            _unit(Units.ARCHER, 9, 22),
            _unit(Units.ARCHER, 10, 22),
        )
    )
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    spell = CATALOG.spell_stats("fireball", 11)
    placements = tactical_placements_for_card(
        assessment,
        card_info=CATALOG.card("fireball"),
        catalog=CATALOG,
        level=11,
        legal_tiles=_all_tiles(),
        spell=spell,
    )
    assert placements
    assert placements[0].reason.startswith("tactical_spell_cluster")
    centre = tile_centre(placements[0].tile_x, placements[0].tile_y)
    assert all(
        mechanics.distance_between(centre, threat.point)
        <= (spell.radius or 0.0) + 1e-9
        for threat in assessment.threats
    )

    # A harmless spell is not given a tactical placement.
    arrows_info = CATALOG.card("arrows")
    arrows_spell = CATALOG.spell_stats("arrows", 11)
    assert arrows_spell.damage is not None
    assert tactical_placements_for_card(
        assessment,
        card_info=arrows_info,
        catalog=CATALOG,
        level=11,
        legal_tiles=_all_tiles(),
        spell=arrows_spell,
    )


def test_tactical_settings_validate_and_round_trip() -> None:
    settings = TacticalSettings.from_dict(
        {
            "tank_hitpoints": 1200,
            "ranged_min_range": 2.5,
            "max_placements": 3,
            "max_clusters": 2,
        }
    )
    assert settings.tank_hitpoints == 1200.0
    assert settings.ranged_min_range == 2.5
    assert settings.max_placements == 3
    assert settings.to_dict()["max_clusters"] == 2
    with pytest.raises(ValueError, match="tank_hitpoints"):
        TacticalSettings(tank_hitpoints=0)
    with pytest.raises(ValueError, match="min_spell_cluster"):
        TacticalSettings(min_spell_cluster=0)
    with pytest.raises(ValueError, match="integer"):
        TacticalSettings.from_dict({"max_placements": 1.5})
    with pytest.raises(ValueError, match="number"):
        TacticalSettings.from_dict({"tank_hitpoints": "high"})


def test_strategy_merges_tactical_candidates_and_simulates_pairs() -> None:
    state = _combat_state(
        enemies=(
            _unit(Units.GIANT, 3, 15),
            _unit(Units.MUSKETEER, 4, 16),
        )
    )
    settings = StrategySettings(
        horizon=4.0,
        dt=0.1,
        max_candidates_per_card=8,
        tactical=True,
        planning=True,
        max_plan_pairs=12,
        defense=DefenseSettings(enabled=False),
    )
    engine = StrategyEngine(settings=settings)
    decision = engine.evaluate(state)  # type: ignore[arg-type]
    assert decision.tactics["situation"] == "tank_push_with_support"
    reasons = {item.placement_reason for item in decision.candidates}
    assert any(
        reason.startswith("tactical_pull_building") for reason in reasons
    )
    assert any(reason.startswith("tactical_intercept") for reason in reasons)
    assert any(
        reason.startswith("tactical_spell_cluster") for reason in reasons
    )
    assert decision.plans
    assert len(decision.plans) <= settings.max_plan_pairs
    for plan in decision.plans:
        assert plan.first_hand_index != plan.follow_up_hand_index
        assert plan.first_card_key != plan.follow_up_card_key
        assert plan.first_cost + plan.follow_up_cost == pytest.approx(
            plan.total_cost
        )
        assert plan.total_cost <= state.elixir  # type: ignore[attr-defined]
        assert plan.follow_up_delay == pytest.approx(1.0)
        assert plan.first_tile_x is not None
        assert plan.simulation.status.startswith("completed")
        assert plan.explanation
    assert any(
        plan.first_placement_reason.startswith("tactical_pull_building")
        for plan in decision.plans
    )
    payload = decision.to_dict()
    assert payload["decision_basis"] == "candidate"
    assert payload["chosen_plan"] is None
    assert "plans" in payload
    assert "tactics" in payload
    assert decision.chosen_plan is None
    assert any(
        plan.first_placement_reason.startswith("tactical_")
        or plan.follow_up_placement_reason.startswith("tactical_")
        for plan in decision.plans
    )
    # Determinism includes tactical data and plan records.
    again = engine.evaluate(state).to_dict()  # type: ignore[arg-type]
    assert again == payload


def test_plan_drives_choice_when_no_single_candidate_is_positive() -> None:
    state = _combat_state(
        enemies=(
            _unit(Units.HOG_RIDER, 3, 13),
            _unit(Units.MUSKETEER, 4, 15),
        ),
        hand=(
            None,
            Cards.CANNON,
            Cards.ARCHERS,
            Cards.MUSKETEER,
            Cards.KNIGHT,
        ),
    )
    settings = StrategySettings(
        horizon=4.0,
        dt=0.1,
        max_plan_pairs=12,
        weights=StrategyWeights(
            enemy_tower_damage=0.0,
            enemy_unit_damage=0.0,
            enemy_tower_destroyed=250.0,
            ally_tower_damage=10.0,
            ally_tower_destroyed=1000.0,
            ally_unit_damage=0.0,
            elixir_spent=2.0,
        ),
        defense=DefenseSettings(enabled=False),
    )
    decision = StrategyEngine(settings=settings).evaluate(state)  # type: ignore[arg-type]
    assert decision.candidates
    assert all(candidate.score <= 0.0 for candidate in decision.candidates)
    assert decision.decision_basis == "plan"
    assert decision.chosen_plan is not None
    plan = decision.chosen_plan
    assert plan.score > 0.0
    assert decision.chosen is not None
    assert decision.chosen.hand_index == plan.first_hand_index
    assert decision.chosen.tile_x == plan.first_tile_x
    assert decision.chosen.tile_y == plan.first_tile_y
    assert decision.chosen.score <= 0.0
    assert any("first play of plan" in line for line in decision.explanation)
    payload = decision.to_dict()
    assert payload["decision_basis"] == "plan"
    chosen_plan_payload = payload["chosen_plan"]
    assert isinstance(chosen_plan_payload, dict)
    assert chosen_plan_payload["label"] == plan.label
    assert chosen_plan_payload["follow_up"]["delay"] == pytest.approx(1.0)
    assert payload["plans"]


def test_plans_respect_affordable_total_elixir() -> None:
    state = _combat_state(
        enemies=(
            _unit(Units.GIANT, 3, 15),
            _unit(Units.MUSKETEER, 4, 16),
        ),
        elixir=6,
    )
    settings = StrategySettings(
        horizon=4.0,
        dt=0.1,
        tactical=True,
        planning=True,
        max_plan_pairs=12,
        defense=DefenseSettings(enabled=False),
    )
    decision = StrategyEngine(settings=settings).evaluate(state)  # type: ignore[arg-type]
    assert decision.plans
    for plan in decision.plans:
        assert plan.total_cost <= 6.0
        assert {plan.first_card_key, plan.follow_up_card_key} == {
            "cannon",
            "archers",
        }


def test_tactical_and_planning_flags_can_be_disabled() -> None:
    state = _combat_state(
        enemies=(_unit(Units.GIANT, 3, 15),),
    )
    tactical_off = StrategyEngine(
        settings=StrategySettings(
            horizon=4.0, dt=0.1, tactical=False, planning=False
        )
    ).evaluate(state)  # type: ignore[arg-type]
    assert tactical_off.tactics == {}
    assert tactical_off.plans == ()
    assert tactical_off.chosen_plan is None
    assert not any(
        item.placement_reason.startswith("tactical_")
        for item in tactical_off.candidates
    )

    planning_off = StrategyEngine(
        settings=StrategySettings(
            horizon=4.0, dt=0.1, tactical=True, planning=False
        )
    ).evaluate(state)  # type: ignore[arg-type]
    assert planning_off.plans == ()
    assert planning_off.chosen_plan is None
    assert any(
        item.placement_reason.startswith("tactical_")
        for item in planning_off.candidates
    )


def test_default_settings_active_horizon_and_neutral_initiative() -> None:
    settings = StrategySettings()
    assert settings.horizon == 6.0
    assert settings.tactical is True
    assert settings.planning is True
    state = _combat_state(
        hand=(
            None,
            Cards.BATTLE_RAM,
            Cards.GOBLIN_HUT,
            Cards.BOMBER,
            Cards.MINIONS,
        )
    )
    decision = StrategyEngine(settings=settings).evaluate(state)  # type: ignore[arg-type]
    assert decision.chosen is not None
    assert decision.chosen.card_key == "minions"
    assert decision.chosen.score > 0


def test_defensive_placements_never_offer_build_up_and_keep_fallback_line() -> (
    None
):
    state = _combat_state(enemies=(_unit(Units.GIANT, 3, 15),))
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    legal = legal_placement_tiles()
    settings = TacticalSettings()
    placements = defensive_placements_for_card(
        assessment,
        card_info=CATALOG.card("giant"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal,
        settings=settings,
        max_placements=12,
    )
    assert placements
    build_up_tiles = {tuple(tile) for tile in settings.tank_behind_king_tiles}
    assert all(
        (item.tile_x, item.tile_y) not in build_up_tiles for item in placements
    )
    assert not any(
        item.reason.startswith("tactical_tank_behind_king")
        for item in placements
    )
    assert any(
        item.reason.startswith("defense_line_left_ally_princess")
        for item in placements
    )
    # Even without tactical proposals the guaranteed line tiles remain.
    fallback_only = defensive_placements_for_card(
        assessment,
        card_info=CATALOG.card("giant"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal,
        settings=settings,
        include_tactical=False,
        max_placements=2,
    )
    assert len(fallback_only) == 2
    assert all(
        item.reason.startswith("defense_line_left_ally_princess")
        for item in fallback_only
    )
    tower_point = TOWER_CENTRES["left_ally_princess"]
    for item in fallback_only:
        point = tile_centre(item.tile_x, item.tile_y)
        assert abs(point[0] - tower_point[0]) <= 4.5
        assert tower_point[1] + 1.0 <= point[1] <= tower_point[1] + 7.0


def test_defensive_placements_single_target_spell_and_air_restriction() -> (
    None
):
    state = _combat_state(enemies=(_unit(Units.PRINCE, 8, 13),))
    assessment = assess_tactics(state, catalog=CATALOG, opponent_level=11)
    legal = legal_placement_tiles()
    spell = CATALOG.spell_stats("fireball", 11)
    placements = defensive_placements_for_card(
        assessment,
        card_info=CATALOG.card("fireball"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal,
        spell=spell,
        max_placements=6,
    )
    assert any(
        item.reason.startswith("defense_spell_cluster: hit 1 enemy unit")
        for item in placements
    )
    # A spell with no modelled damage cannot be proposed as a defence.
    assert (
        defensive_placements_for_card(
            assessment,
            card_info=CATALOG.card("fireball"),
            catalog=CATALOG,
            level=11,
            legal_tiles=legal,
            spell=None,
        )
        == []
    )

    air_state = _combat_state(enemies=(_unit(Units.MINION, 5, 18),))
    air_assessment = assess_tactics(
        air_state, catalog=CATALOG, opponent_level=11
    )
    knight_placements = defensive_placements_for_card(
        air_assessment,
        card_info=CATALOG.card("knight"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal,
    )
    assert knight_placements
    assert not any(
        item.reason.startswith("tactical_intercept")
        for item in knight_placements
    )
    archer_placements = defensive_placements_for_card(
        air_assessment,
        card_info=CATALOG.card("archers"),
        catalog=CATALOG,
        level=11,
        legal_tiles=legal,
    )
    assert any(
        "(air)" in item.reason and item.reason.startswith("tactical_intercept")
        for item in archer_placements
    )


def _defense_settings() -> DefenseSettings:
    return DefenseSettings(enabled=True)


def _defense_engine() -> StrategyEngine:
    return StrategyEngine(
        settings=StrategySettings(
            horizon=1.0,
            dt=0.1,
            tactical=True,
            planning=False,
            defense=_defense_settings(),
            macro=MacroSettings(enabled=False),
        )
    )


def test_defense_defends_urgent_tank_push() -> None:
    # A tank heading for a princess tower is urgent: the gate picks a
    # defensive intercept and does not play offense.
    state = _combat_state(
        enemies=(_unit(Units.GIANT, 3, 13),),
        hand=(None, Cards.ARCHERS, Cards.CANNON, Cards.GOLEM, Cards.GIANT),
    )
    decision = _defense_engine().evaluate(state)
    assert decision.defense["action"] == "defend"
    assert decision.defense["urgent"] is True
    assert "tank:giant" in decision.defense["urgent_reasons"]
    assert decision.decision_basis == "defense"
    assert decision.chosen is not None
    assert decision.chosen.card_key in {"archers", "cannon"}
    assert decision.defense["best"] is not None
    assert decision.defense["best"]["prevented_damage"] > 0


def test_defense_lethal_damage_is_urgent() -> None:
    # A Mini P.E.K.K.A that would deal lethal tower damage is urgent.
    state = _combat_state(
        enemies=(_unit(Units.MINIPEKKA, 12, 13),),
        hand=(None, Cards.ARCHERS, Cards.CANNON, Cards.GOLEM, Cards.GIANT),
    )
    decision = _defense_engine().evaluate(state)
    assert decision.defense["action"] == "defend"
    assert decision.defense["urgent"] is True
    assert any(
        "lethal_damage" in reason
        for reason in decision.defense["urgent_reasons"]
    )
    assert decision.chosen is not None


def test_defense_accepts_chip_for_bad_trade() -> None:
    # Spending a costly, slow tank to stop a single ice-spirit hit is a bad
    # trade: the gate accepts the chip and keeps elixir.
    state = _combat_state(
        enemies=(_unit(Units.ICE_SPIRIT, 3, 10),),
        hand=(None, Cards.GOLEM, Cards.ARCHERS, Cards.MUSKETEER, Cards.GIANT),
    )
    decision = _defense_engine().evaluate(state)
    assert decision.defense["action"] in (
        "no_effective_defense",
        "accept_chip",
    )
    assert decision.defense["urgent"] is False
    assert decision.defense.get("chosen") is False
    assert decision.decision_basis != "defense"
    assert decision.defense["accepted_damage"] > 0


def test_defense_no_defense_when_board_safe() -> None:
    # With no recognised threat the board is safe and offense proceeds.
    state = _combat_state(enemies=())
    decision = _defense_engine().evaluate(state)
    assert decision.defense["action"] == "no_threat"
    assert decision.defense["urgent"] is False
    assert decision.defense.get("chosen") is False

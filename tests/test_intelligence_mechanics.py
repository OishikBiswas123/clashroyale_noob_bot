"""Hand-checked mechanics: damage, shields, overkill and timing."""

import pytest

from clashroyale_noob_bot.intelligence.catalog import Catalog
from clashroyale_noob_bot.intelligence.mechanics import (
    AttackSpec,
    BurstTarget,
    CalculationStatus,
    ChainTarget,
    PierceTarget,
    action_time_after_denial,
    apply_damage,
    area_burst_damage,
    attack_spec_from,
    chained_damage,
    charge_attack,
    crowd_control_effect,
    direct_damage_timeline,
    effective_reach,
    hits_to_kill,
    piercing_damage,
    projectile_travel,
    range_check,
    scheduled_spawn_times,
    speed_tiles_per_second,
    time_to_close_distance,
    time_until_affordable,
)


def test_shield_absorbs_before_health_and_overkill_is_tracked() -> None:
    result = apply_damage(50, 30, 100)
    assert result.shield_after == 0
    assert result.health_damage == 50
    assert result.hp_after == 0
    assert result.overkill == 20
    assert result.killed


def test_shield_takes_partial_hit() -> None:
    result = apply_damage(100, 30, 20)
    assert (result.shield_after, result.hp_after) == (10, 100)
    assert result.effective_damage == 20
    assert not result.killed


def test_hits_to_kill_counts_shield() -> None:
    assert hits_to_kill(100, 30, 30) == 5
    assert hits_to_kill(0, 30) == 0
    assert hits_to_kill(100, 0) is None


def test_direct_timeline_hits_at_first_hit_then_interval() -> None:
    timeline = direct_damage_timeline(
        300, 100, interval=1.5, first_hit_delay=0.5, max_time=10
    )
    assert timeline.status == CalculationStatus.RESOLVED
    assert timeline.hit_times == (0.5, 2.0, 3.5)
    assert timeline.kill_time == 3.5
    assert timeline.overkill == 0
    assert timeline.remaining_hp == 0


def test_timeline_tracks_overkill_and_shield() -> None:
    timeline = direct_damage_timeline(
        50,
        60,
        interval=1.0,
        first_hit_delay=0,
        shield_hp=20,
        max_time=5,
    )
    assert timeline.hits == 2
    assert timeline.raw_damage == 120
    assert timeline.effective_damage == 70
    assert timeline.overkill == 50
    assert timeline.kill_time == 1.0


def test_timeline_horizon_reached_keeps_remaining_health() -> None:
    timeline = direct_damage_timeline(
        1000, 100, interval=1.0, first_hit_delay=0, max_time=2.5
    )
    assert timeline.status == CalculationStatus.HORIZON_REACHED
    assert timeline.hits == 3
    assert timeline.remaining_hp == 700


def test_simultaneous_lethal_hits_are_order_independent() -> None:
    # The pure hit timeline does not depend on which unit is listed first:
    # each side's attack schedule is computed independently.
    left = direct_damage_timeline(100, 100, 1.0, first_hit_delay=0.5)
    right = direct_damage_timeline(100, 100, 1.0, first_hit_delay=0.5)
    assert left.kill_time == right.kill_time == 0.5


def test_invalid_timeline_inputs_are_rejected_not_guessed() -> None:
    timeline = direct_damage_timeline(100, 0, 1.0)
    assert timeline.status == CalculationStatus.INVALID
    assert timeline.hits == 0


def test_target_rules_respect_air_and_buildings_only() -> None:
    ground_only = AttackSpec(
        damage=100,
        hit_speed=1,
        first_hit=0,
        range_tiles=1,
        attacks_air=False,
        attacks_ground=True,
        targets_only_buildings=False,
        building=False,
        area_damage_radius=None,
        projectile=False,
        collision_radius=0.5,
    )
    assert ground_only.can_target(flying=False, building=True)
    assert not ground_only.can_target(flying=True, building=True)
    building_only = AttackSpec(
        damage=100,
        hit_speed=1,
        first_hit=0,
        range_tiles=1,
        attacks_air=False,
        attacks_ground=False,
        targets_only_buildings=True,
        building=False,
        area_damage_radius=None,
        projectile=False,
        collision_radius=0.5,
    )
    assert building_only.can_target(flying=True, building=True)
    assert not building_only.can_target(flying=True, building=False)


def test_speed_conversion_and_reach_timing() -> None:
    # Barbarians are 60 speed units: one tile per second under the derived
    # conversion.
    assert speed_tiles_per_second(60) == 1.0
    assert speed_tiles_per_second(120) == 2.0
    assert speed_tiles_per_second(None) is None
    assert time_to_close_distance(5.0, 1.0, 1.0) == 4.0
    assert time_to_close_distance(0.5, 1.0, 1.0) == 0.0
    assert time_to_close_distance(5.0, 1.0, None) is None
    assert effective_reach(1.2, 0.5, 0.5) == 2.2


def test_elixir_affordability_time() -> None:
    assert time_until_affordable(2, 5, 2.8) == pytest.approx(8.4)
    assert time_until_affordable(6, 5, 2.8) == 0.0
    assert time_until_affordable(2, 5, 0) is None


def test_catalog_unit_becomes_attack_spec() -> None:
    catalog = Catalog()
    valkyrie = catalog.unit_stats("valkyrie", "valkyrie", 11)
    spec = attack_spec_from(valkyrie)
    assert spec.can_attack
    assert spec.damage == 266
    assert spec.hit_speed == 1.5
    assert spec.range_tiles == 1.2
    assert spec.area_damage_radius == 2.0
    assert spec.incomplete_reasons == ()


def test_projectile_travel_resolves_and_respects_range_and_horizon() -> None:
    travel = projectile_travel(
        4.0, 8.0, launch_time=0.2, max_range=5.0, horizon=2.0
    )
    assert travel.status == CalculationStatus.RESOLVED
    assert travel.in_range is True
    assert travel.travel_time == pytest.approx(0.5)
    assert travel.impact_time == pytest.approx(0.7)

    beyond = projectile_travel(6.0, 8.0, max_range=5.0)
    assert beyond.status == CalculationStatus.RESOLVED
    assert beyond.in_range is False
    assert beyond.impact_time is None
    assert any(
        "exceeds projectile range" in reason for reason in beyond.reasons
    )

    late = projectile_travel(4.0, 1.0, launch_time=0.5, horizon=2.0)
    assert late.status == CalculationStatus.HORIZON_REACHED
    assert late.impact_time == pytest.approx(4.5)
    assert any("beyond horizon" in reason for reason in late.reasons)


def test_projectile_travel_without_speed_is_incomplete_not_instant() -> None:
    unknown = projectile_travel(3.0, None, max_range=7.0)
    assert unknown.status == CalculationStatus.INCOMPLETE
    assert unknown.in_range is True
    assert unknown.impact_time is None
    assert unknown.reasons == ("projectile speed unknown",)

    assert projectile_travel(3.0, 0.0).status == CalculationStatus.INVALID
    assert projectile_travel(-1.0, 4.0).status == CalculationStatus.INVALID


def test_crowd_control_stun_freeze_slow_and_knockback() -> None:
    stun = crowd_control_effect("stun", duration=0.5)
    assert stun.status == CalculationStatus.RESOLVED
    assert stun.ends_at == pytest.approx(0.5)
    assert stun.speed_multiplier == 0.0
    assert stun.attack_denied is True
    assert stun.active_seconds(0.3) == pytest.approx(0.3)
    assert stun.active_seconds(1.0) == pytest.approx(0.5)

    freeze = crowd_control_effect("freeze", started_at=1.0, duration=3.5)
    assert freeze.status == CalculationStatus.RESOLVED
    assert freeze.ends_at == pytest.approx(4.5)
    assert freeze.active_seconds(2.0) == pytest.approx(1.0)

    slow = crowd_control_effect("slow", duration=2.0, slowdown_fraction=0.15)
    assert slow.status == CalculationStatus.RESOLVED
    assert slow.speed_multiplier == pytest.approx(0.85)
    assert slow.attack_denied is False
    assert slow.active_seconds(10.0) == pytest.approx(2.0)

    knockback = crowd_control_effect("knockback", displacement_tiles=1.5)
    assert knockback.status == CalculationStatus.RESOLVED
    assert knockback.displacement_tiles == 1.5
    assert knockback.ends_at == 0.0


def test_crowd_control_unknown_parameters_are_explicit() -> None:
    unknown_stun = crowd_control_effect("stun")
    assert unknown_stun.status == CalculationStatus.INCOMPLETE
    assert unknown_stun.reasons == ("stun duration unknown",)
    assert unknown_stun.ends_at is None
    assert unknown_stun.active_seconds(1.0) is None

    # Ice Wizard publishes a slow duration but not the slow percentage.
    unknown_slow = crowd_control_effect("slow", duration=2.5)
    assert unknown_slow.status == CalculationStatus.INCOMPLETE
    assert unknown_slow.reasons == ("slowdown fraction unknown",)
    assert unknown_slow.ends_at == pytest.approx(2.5)
    assert unknown_slow.speed_multiplier is None

    unknown_knock = crowd_control_effect("knockback")
    assert unknown_knock.status == CalculationStatus.INCOMPLETE
    assert unknown_knock.reasons == ("knockback distance unknown",)

    assert (
        crowd_control_effect("stun", duration=-0.1).status
        == CalculationStatus.INVALID
    )
    assert (
        crowd_control_effect(
            "slow", duration=1.0, slowdown_fraction=1.0
        ).status
        == CalculationStatus.INVALID
    )
    assert (
        crowd_control_effect("banish", duration=1.0).status
        == CalculationStatus.INVALID
    )


def test_action_timer_pauses_during_denial_without_resetting() -> None:
    assert action_time_after_denial(1.0, [(0.5, 1.0)]) == pytest.approx(1.5)
    assert action_time_after_denial(1.0, [(0.0, 1.0)]) == pytest.approx(2.0)
    assert action_time_after_denial(1.0, [(2.0, 3.0)]) == pytest.approx(1.0)
    assert action_time_after_denial(
        1.0, [(0.2, 0.4), (0.4, 0.8)]
    ) == pytest.approx(1.6)
    assert action_time_after_denial(0.0, []) == 0.0
    with pytest.raises(ValueError, match="required_active_time"):
        action_time_after_denial(-1.0, [])
    with pytest.raises(ValueError, match="denial intervals"):
        action_time_after_denial(1.0, [(1.0, 0.5)])


def test_area_burst_damage_for_death_and_spawn_hits() -> None:
    result = area_burst_damage(
        "death",
        240.0,
        [
            BurstTarget("tank", 500.0),
            BurstTarget("shielded", 100.0, shield_hp=200.0),
        ],
    )
    assert result.status == CalculationStatus.RESOLVED
    assert result.hits == 2
    assert result.total_raw_damage == 480.0
    assert result.total_effective_damage == 480.0
    assert result.overkill == 0.0
    by_label = {hit.label: hit.result for hit in result.hit_results}
    assert by_label["tank"].hp_after == 260.0
    assert by_label["shielded"].shield_after == 0.0
    assert by_label["shielded"].hp_after == 60.0

    overkill = area_burst_damage("spawn", 430.0, [BurstTarget("swarm", 100.0)])
    assert overkill.overkill == 330.0
    assert overkill.total_effective_damage == 100.0

    unknown = area_burst_damage("death", None, [BurstTarget("tank", 500.0)])
    assert unknown.status == CalculationStatus.INCOMPLETE
    assert unknown.reasons == ("death damage unknown",)
    assert unknown.hits == 0


def test_area_burst_damage_radius_is_collision_aware_and_unknown_safe() -> (
    None
):
    targets = [
        BurstTarget("edge", 500.0, distance=2.5, radius=0.5),
        BurstTarget("outside", 500.0, distance=2.6, radius=0.4),
        BurstTarget("inside", 500.0, distance=1.0),
    ]
    result = area_burst_damage("spawn", 100.0, targets, radius=2.0)
    assert tuple(hit.label for hit in result.hit_results) == (
        "edge",
        "inside",
    )

    unknown_radius = area_burst_damage(
        "spawn", 100.0, [BurstTarget("x", 500.0, distance=1.0)]
    )
    assert unknown_radius.status == CalculationStatus.INCOMPLETE
    assert "spawn radius unknown" in unknown_radius.reasons[0]
    assert unknown_radius.hits == 0

    assert (
        area_burst_damage("spawn", 100.0, [BurstTarget("bad", -1.0)]).status
        == CalculationStatus.INVALID
    )
    assert (
        area_burst_damage("teleport", 100.0, [BurstTarget("x", 100.0)]).status
        == CalculationStatus.INVALID
    )


def test_scheduled_spawn_times_and_unknown_limits() -> None:
    tombstone = scheduled_spawn_times(4.0, lifetime=30.0)
    assert tombstone.status == CalculationStatus.RESOLVED
    assert tombstone.spawn_times == (4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0)
    assert scheduled_spawn_times(15.0, lifetime=30.0).spawn_times == (
        15.0,
        30.0,
    )
    assert scheduled_spawn_times(
        5.0, lifetime=30.0, horizon=12.0
    ).spawn_times == (5.0, 10.0)
    assert scheduled_spawn_times(
        5.0, first_spawn=0.0, lifetime=10.0
    ).spawn_times == (0.0, 5.0, 10.0)
    assert scheduled_spawn_times(5.0, max_spawns=3).spawn_times == (
        5.0,
        10.0,
        15.0,
    )

    unknown_interval = scheduled_spawn_times(None, lifetime=30.0)
    assert unknown_interval.status == CalculationStatus.INCOMPLETE
    assert unknown_interval.reasons == ("spawn interval unknown",)

    unknown_limit = scheduled_spawn_times(5.0)
    assert unknown_limit.status == CalculationStatus.INCOMPLETE
    assert unknown_limit.reasons == ("spawn horizon and lifetime unknown",)

    assert (
        scheduled_spawn_times(0.0, lifetime=10.0).status
        == CalculationStatus.INVALID
    )


def test_range_check_reports_unknown_bounds_separately() -> None:
    jump = range_check("jump", 4.0, minimum=3.5, maximum=5.0)
    assert jump.status == CalculationStatus.RESOLVED
    assert jump.in_range is True

    too_far = range_check("jump", 6.0, minimum=3.5, maximum=5.0)
    assert too_far.status == CalculationStatus.RESOLVED
    assert too_far.in_range is False
    assert any("outside jump range" in reason for reason in too_far.reasons)

    too_close = range_check("jump", 3.0, minimum=3.5, maximum=5.0)
    assert too_close.in_range is False

    unknown_max = range_check("jump", 4.0)
    assert unknown_max.status == CalculationStatus.INCOMPLETE
    assert unknown_max.reasons == ("jump range unknown",)

    unknown_distance = range_check("jump", None, maximum=5.0)
    assert unknown_distance.status == CalculationStatus.INCOMPLETE
    assert unknown_distance.reasons == ("target distance unknown",)

    assert (
        range_check("jump", 1.0, minimum=5.0, maximum=3.0).status
        == CalculationStatus.INVALID
    )


def test_charge_attack_chooses_damage_or_reports_unknown() -> None:
    charged = charge_attack(391.0, 783.0, charge_ready=True)
    assert charged.status == CalculationStatus.RESOLVED
    assert (charged.damage, charged.source) == (783.0, "charge")

    normal = charge_attack(391.0, 783.0, charge_ready=False)
    assert (normal.damage, normal.source) == (391.0, "base")

    by_distance = charge_attack(
        391.0, 783.0, distance_travelled=4.0, required_distance=3.0
    )
    assert by_distance.damage == 783.0
    short = charge_attack(
        391.0, 783.0, distance_travelled=2.0, required_distance=3.0
    )
    assert short.damage == 391.0

    unknown_trigger = charge_attack(391.0, 783.0, distance_travelled=4.0)
    assert unknown_trigger.status == CalculationStatus.INCOMPLETE
    assert unknown_trigger.damage is None
    assert any(
        "charge trigger distance unknown" in reason
        for reason in unknown_trigger.reasons
    )

    no_state = charge_attack(391.0, 783.0)
    assert no_state.status == CalculationStatus.INCOMPLETE
    assert any("charge state unknown" in reason for reason in no_state.reasons)

    missing_charge = charge_attack(391.0, None, charge_ready=True)
    assert missing_charge.status == CalculationStatus.INCOMPLETE
    assert missing_charge.charge_ready is True
    assert missing_charge.reasons == ("charge damage unknown",)

    assert (
        charge_attack(-1.0, 783.0, charge_ready=True).status
        == CalculationStatus.INVALID
    )


def test_piercing_damage_uses_corridor_geometry_and_order() -> None:
    targets = [
        PierceTarget("near", 500.0, position=(0.0, 1.0)),
        PierceTarget("wide", 500.0, position=(3.0, 2.0)),
        PierceTarget("edge", 500.0, position=(1.5, 2.0), radius=0.3),
        PierceTarget("beyond", 500.0, position=(0.0, 5.2)),
        PierceTarget("behind", 500.0, position=(0.0, -0.6)),
    ]
    result = piercing_damage(
        200.0,
        targets,
        origin=(0.0, 0.0),
        direction=(0.0, 1.0),
        length=4.5,
        width=2.6,
    )
    assert result.status == CalculationStatus.RESOLVED
    assert result.hit_labels == ("near", "edge")
    assert result.hit_results[0].result.hp_after == 300.0

    capped = piercing_damage(
        200.0,
        targets,
        length=4.5,
        width=2.6,
        max_targets=1,
    )
    assert capped.hit_labels == ("near",)

    unpositioned = piercing_damage(
        200.0,
        [PierceTarget("a", 500.0), PierceTarget("b", 500.0)],
    )
    assert unpositioned.hit_labels == ("a", "b")

    unknown_width = piercing_damage(
        200.0,
        [PierceTarget("a", 500.0, position=(0.0, 1.0))],
        length=4.5,
    )
    assert unknown_width.status == CalculationStatus.INCOMPLETE
    assert unknown_width.reasons == ("pierce width unknown",)

    unknown_damage = piercing_damage(None, [PierceTarget("a", 500.0)])
    assert unknown_damage.status == CalculationStatus.INCOMPLETE
    assert unknown_damage.reasons == ("pierce damage unknown",)

    assert (
        piercing_damage(100.0, [], direction=(0.0, 0.0)).status
        == CalculationStatus.INVALID
    )


def test_chained_damage_hops_nearest_target_and_reports_unknowns() -> None:
    targets = [
        ChainTarget("a", 500.0, position=(0.0, 0.0)),
        ChainTarget("b", 500.0, position=(2.0, 0.0)),
        ChainTarget("c", 500.0, position=(4.5, 0.0)),
        ChainTarget("d", 500.0, position=(12.0, 0.0)),
    ]
    result = chained_damage(100.0, targets, max_targets=4, chain_range=3.0)
    assert result.status == CalculationStatus.RESOLVED
    assert result.hit_labels == ("a", "b", "c")
    assert all(hit.result.hp_after == 400.0 for hit in result.hit_results)

    # Only the primary hit is needed when max_targets is 1.
    single = chained_damage(100.0, targets, max_targets=1)
    assert single.status == CalculationStatus.RESOLVED
    assert single.hit_labels == ("a",)

    # Electro Dragon's 3-target chain has no published hop range.
    no_range = chained_damage(100.0, targets, max_targets=3)
    assert no_range.status == CalculationStatus.INCOMPLETE
    assert no_range.hit_labels == ("a",)
    assert any(
        "chain hop range unknown" in reason for reason in no_range.reasons
    )

    no_max = chained_damage(100.0, targets, chain_range=3.0)
    assert no_max.status == CalculationStatus.INCOMPLETE
    assert no_max.hit_labels == ("a",)
    assert any(
        "max chain targets unknown" in reason for reason in no_max.reasons
    )

    unlimited = chained_damage(100.0, targets, chain_range=3.0, unlimited=True)
    assert unlimited.status == CalculationStatus.RESOLVED
    assert unlimited.hit_labels == ("a", "b", "c")

    no_positions = chained_damage(
        100.0,
        [ChainTarget("a", 500.0), ChainTarget("b", 400.0)],
        max_targets=2,
        chain_range=3.0,
    )
    assert no_positions.status == CalculationStatus.INCOMPLETE
    assert no_positions.hit_labels == ("a",)
    assert any(
        "chain target positions unknown" in reason
        for reason in no_positions.reasons
    )

    reordered = chained_damage(
        100.0, targets, max_targets=2, chain_range=3.0, first_target="b"
    )
    assert reordered.hit_labels == ("b", "a")

    unknown_damage = chained_damage(None, targets, max_targets=1)
    assert unknown_damage.status == CalculationStatus.INCOMPLETE
    assert unknown_damage.reasons == ("chain damage unknown",)

    assert (
        chained_damage(100.0, targets, max_targets=1, chain_range=0.0).status
        == CalculationStatus.INVALID
    )

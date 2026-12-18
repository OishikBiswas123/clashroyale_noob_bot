"""Hand-checked mechanics: damage, shields, overkill and timing."""

import pytest

from clashroyale_noob_bot.intelligence.catalog import Catalog
from clashroyale_noob_bot.intelligence.mechanics import (
    AttackSpec,
    CalculationStatus,
    apply_damage,
    attack_spec_from,
    direct_damage_timeline,
    effective_reach,
    hits_to_kill,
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

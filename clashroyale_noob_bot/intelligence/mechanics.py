"""Pure combat mathematics shared by the catalog and the simulator.

Nothing here invents a statistic. A calculation that lacks a needed value
returns an explicit unresolved status and a reason instead of guessing.
Speeds in the game export use values such as 45, 60, 90 and 120 for slow,
medium, fast and very fast movement. The conversion used here is the
community-observed one tile per second at 60 speed units; it is a derived
estimate and is labelled as such.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import ceil, hypot
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from clashroyale_noob_bot.intelligence.catalog import UnitStats

# Game movement-speed units per second at one tile per second.
SPEED_UNITS_PER_TILE_PER_SECOND = 60.0
SPEED_CONVERSION_STATUS = "derived_estimate"


class CalculationStatus(StrEnum):
    RESOLVED = "resolved"
    HORIZON_REACHED = "horizon_reached"
    INCOMPLETE = "incomplete"
    INVALID = "invalid"


@dataclass(frozen=True)
class DamageResult:
    hp_after: float
    shield_after: float
    shield_absorbed: float
    health_damage: float
    raw_damage: float
    overkill: float
    killed: bool

    @property
    def effective_damage(self) -> float:
        return self.shield_absorbed + self.health_damage


@dataclass(frozen=True)
class AttackSpec:
    """The subset of unit mechanics needed for a direct-attack timeline."""

    damage: float | None
    hit_speed: float | None
    first_hit: float | None
    range_tiles: float | None
    attacks_air: bool
    attacks_ground: bool
    targets_only_buildings: bool
    building: bool
    area_damage_radius: float | None
    projectile: bool
    collision_radius: float | None
    incomplete_reasons: tuple[str, ...] = ()

    @property
    def can_attack(self) -> bool:
        return (
            bool(self.damage)
            and bool(self.hit_speed)
            and bool(self.range_tiles is not None)
        )

    @property
    def dps(self) -> float | None:
        if self.damage is None or not self.hit_speed:
            return None
        return self.damage / self.hit_speed

    def can_target(self, *, flying: bool, building: bool) -> bool:
        if building and self.targets_only_buildings:
            return True
        if self.targets_only_buildings:
            return False
        if flying:
            return self.attacks_air
        return self.attacks_ground

    def with_target(self, *, flying: bool, building: bool) -> bool:
        return self.can_target(flying=flying, building=building)


@dataclass(frozen=True)
class AttackTimeline:
    status: CalculationStatus
    hit_times: tuple[float, ...]
    hits: int
    raw_damage: float
    effective_damage: float
    overkill: float
    remaining_hp: float
    remaining_shield: float
    kill_time: float | None
    reasons: tuple[str, ...] = ()


def speed_tiles_per_second(speed_units: float | None) -> float | None:
    """Convert game movement-speed units to tiles per second."""
    if speed_units is None or speed_units <= 0:
        return None
    return speed_units / SPEED_UNITS_PER_TILE_PER_SECOND


def attack_spec_from(stats: UnitStats) -> AttackSpec:
    reasons: list[str] = []
    for name in ("damage", "hit_speed", "range_tiles"):
        field_name = "range" if name == "range_tiles" else name
        if getattr(stats, field_name) is None and not stats.building:
            reasons.append(
                f"{stats.card_key}/{stats.unit_key}: {field_name} unknown"
            )
    if stats.building and stats.damage == 0:
        reasons.append(f"{stats.card_key}/{stats.unit_key}: no attack")
    return AttackSpec(
        damage=stats.damage,
        hit_speed=stats.hit_speed,
        first_hit=stats.first_hit,
        range_tiles=stats.range,
        attacks_air=bool(stats.attacks_air),
        attacks_ground=bool(stats.attacks_ground),
        targets_only_buildings=bool(stats.targets_only_buildings),
        building=bool(stats.building),
        area_damage_radius=stats.area_damage_radius,
        projectile=bool(stats.projectile),
        collision_radius=stats.collision_radius,
        incomplete_reasons=tuple(reasons),
    )


def apply_damage(
    hp: float,
    shield_hp: float,
    damage: float,
) -> DamageResult:
    """Apply one hit: shield absorbs first, then health, with overkill."""
    if hp < 0 or shield_hp < 0 or damage < 0:
        raise ValueError("hp, shield and damage must be non-negative")
    shield_absorbed = min(shield_hp, damage)
    remaining = damage - shield_absorbed
    health_damage = min(hp, remaining)
    return DamageResult(
        hp_after=hp - health_damage,
        shield_after=shield_hp - shield_absorbed,
        shield_absorbed=shield_absorbed,
        health_damage=health_damage,
        raw_damage=damage,
        overkill=max(0.0, remaining - health_damage),
        killed=hp - health_damage <= 0,
    )


def hits_to_kill(
    hp: float,
    damage_per_hit: float,
    shield_hp: float = 0.0,
) -> int | None:
    """Exact number of constant direct hits to remove shield and health."""
    if hp < 0 or shield_hp < 0 or damage_per_hit <= 0:
        return None
    if hp + shield_hp == 0:
        return 0
    return ceil((hp + shield_hp) / damage_per_hit)


def direct_damage_timeline(
    hp: float,
    damage_per_hit: float,
    interval: float,
    first_hit_delay: float = 0.0,
    shield_hp: float = 0.0,
    max_time: float = 60.0,
    start_time: float = 0.0,
) -> AttackTimeline:
    """One uninterrupted attacker against one stationary target."""
    bad = (
        hp < 0
        or shield_hp < 0
        or damage_per_hit <= 0
        or interval <= 0
        or first_hit_delay < 0
        or max_time < 0
        or start_time < 0
    )
    if bad:
        return AttackTimeline(
            status=CalculationStatus.INVALID,
            hit_times=(),
            hits=0,
            raw_damage=0,
            effective_damage=0,
            overkill=0,
            remaining_hp=hp,
            remaining_shield=shield_hp,
            kill_time=None,
            reasons=("invalid attack or health input",),
        )
    health = hp
    shield = shield_hp
    times: list[float] = []
    raw = 0.0
    effective = 0.0
    current = start_time + first_hit_delay
    while current <= max_time + 1e-9 and health + shield > 0:
        result = apply_damage(health, shield, damage_per_hit)
        times.append(round(current, 6))
        raw += damage_per_hit
        effective += result.effective_damage
        health, shield = result.hp_after, result.shield_after
        current += interval
    killed = health <= 0
    return AttackTimeline(
        status=(
            CalculationStatus.RESOLVED
            if killed
            else CalculationStatus.HORIZON_REACHED
        ),
        hit_times=tuple(times),
        hits=len(times),
        raw_damage=raw,
        effective_damage=effective,
        overkill=max(0.0, raw - (hp + shield_hp)),
        remaining_hp=health,
        remaining_shield=shield,
        kill_time=times[-1] if killed and times else None,
    )


def effective_reach(
    attack_range: float,
    attacker_radius: float = 0.0,
    target_radius: float = 0.0,
) -> float:
    """Centre-to-centre distance at which an attack can land."""
    return (
        max(0.0, attack_range)
        + max(0.0, attacker_radius)
        + max(0.0, target_radius)
    )


def distance_between(a: tuple[float, float], b: tuple[float, float]) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def time_to_close_distance(
    distance: float,
    reach: float,
    speed_tiles_per_second: float | None,
) -> float | None:
    """Seconds of movement until ``distance <= reach``, or None if unknown."""
    if distance <= reach:
        return 0.0
    if speed_tiles_per_second is None or speed_tiles_per_second <= 0:
        return None
    return (distance - reach) / speed_tiles_per_second


def time_until_affordable(
    elixir: float,
    cost: float,
    seconds_per_elixir: float,
    *,
    start_offset: float = 0.0,
) -> float | None:
    """Seconds until ``elixir`` reaches ``cost`` at a fixed regeneration rate."""
    if elixir >= cost:
        return 0.0
    if seconds_per_elixir <= 0:
        return None
    return start_offset + (cost - elixir) * seconds_per_elixir

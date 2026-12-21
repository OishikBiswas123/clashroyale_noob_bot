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
    from collections.abc import Iterable, Sequence

    from clashroyale_noob_bot.intelligence.catalog import UnitStats

# Game movement-speed units per second at one tile per second.
SPEED_UNITS_PER_TILE_PER_SECOND = 60.0
SPEED_CONVERSION_STATUS = "derived_estimate"
_EPS = 1e-9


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
    reasons = [
        f"{stats.card_key}/{stats.unit_key}: {gap.field} unknown"
        for gap in stats.field_gaps
        if gap.status == "unknown"
        and gap.field in ("damage", "hit_speed", "first_hit", "range")
    ]
    attacks = stats.attacks
    return AttackSpec(
        damage=stats.damage if attacks else None,
        hit_speed=stats.hit_speed if attacks else None,
        first_hit=stats.first_hit if attacks else None,
        range_tiles=stats.range if attacks else None,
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


# ---------------------------------------------------------------------------
# Special-mechanic calculators (Phase 3)
#
# Every calculator returns a status. A missing input is reported as
# ``CalculationStatus.INCOMPLETE`` with the missing parameter named; invalid
# input is ``INVALID``; a computed answer is ``RESOLVED`` (or
# ``HORIZON_REACHED`` when an impact lands beyond the requested window).
# Nothing here looks up or invents statistics: callers pass values from
# Catalog (with provenance) or measured state.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectileTravel:
    """Travel time of a projectile between two points."""

    status: CalculationStatus
    distance: float | None
    speed_tiles_per_second: float | None
    launch_time: float
    travel_time: float | None
    impact_time: float | None
    in_range: bool | None
    reasons: tuple[str, ...] = ()


def projectile_travel(
    distance: float,
    speed_tiles_per_second: float | None,
    *,
    launch_time: float = 0.0,
    max_range: float | None = None,
    horizon: float | None = None,
) -> ProjectileTravel:
    """When (if ever) a projectile launched at ``launch_time`` lands.

    Projectile speed is not published in either data source. Callers must
    supply a measured speed; passing ``None`` yields INCOMPLETE with the
    reason "projectile speed unknown" rather than assuming an instant hit.
    """
    invalid: list[str] = []
    if distance < 0:
        invalid.append("distance must be non-negative")
    if launch_time < 0:
        invalid.append("launch_time must be non-negative")
    if speed_tiles_per_second is not None and speed_tiles_per_second <= 0:
        invalid.append("projectile speed must be positive")
    if max_range is not None and max_range < 0:
        invalid.append("max_range must be non-negative")
    if horizon is not None and horizon < 0:
        invalid.append("horizon must be non-negative")
    if invalid:
        return ProjectileTravel(
            status=CalculationStatus.INVALID,
            distance=distance,
            speed_tiles_per_second=speed_tiles_per_second,
            launch_time=launch_time,
            travel_time=None,
            impact_time=None,
            in_range=None,
            reasons=tuple(invalid),
        )
    in_range = None if max_range is None else distance <= max_range + _EPS
    if in_range is False:
        return ProjectileTravel(
            status=CalculationStatus.RESOLVED,
            distance=distance,
            speed_tiles_per_second=speed_tiles_per_second,
            launch_time=launch_time,
            travel_time=None,
            impact_time=None,
            in_range=False,
            reasons=(
                (
                    f"target at {distance:g} tiles exceeds projectile range "
                    f"{max_range:g}"
                ),
            ),
        )
    if speed_tiles_per_second is None:
        return ProjectileTravel(
            status=CalculationStatus.INCOMPLETE,
            distance=distance,
            speed_tiles_per_second=None,
            launch_time=launch_time,
            travel_time=None,
            impact_time=None,
            in_range=in_range,
            reasons=("projectile speed unknown",),
        )
    travel = distance / speed_tiles_per_second
    impact = launch_time + travel
    if horizon is not None and impact > horizon + _EPS:
        return ProjectileTravel(
            status=CalculationStatus.HORIZON_REACHED,
            distance=distance,
            speed_tiles_per_second=speed_tiles_per_second,
            launch_time=launch_time,
            travel_time=travel,
            impact_time=impact,
            in_range=in_range,
            reasons=(
                f"impact at {impact:.3f}s is beyond horizon {horizon:g}s",
            ),
        )
    return ProjectileTravel(
        status=CalculationStatus.RESOLVED,
        distance=distance,
        speed_tiles_per_second=speed_tiles_per_second,
        launch_time=launch_time,
        travel_time=travel,
        impact_time=impact,
        in_range=in_range,
    )


class CrowdControlKind(StrEnum):
    STUN = "stun"
    FREEZE = "freeze"
    SLOW = "slow"
    KNOCKBACK = "knockback"
    ROOT = "root"


_CC_KINDS = frozenset(kind.value for kind in CrowdControlKind)


@dataclass(frozen=True)
class CrowdControlEffect:
    """A timed status effect on one target.

    ``speed_multiplier`` applies to movement and attack rate: 0 for
    stun/freeze/root, ``1 - slowdown_fraction`` for slow, 1 for knockback.
    Knocks are instantaneous displacement unless a duration is supplied.
    """

    status: CalculationStatus
    kind: str
    started_at: float
    duration: float | None
    ends_at: float | None
    speed_multiplier: float | None
    attack_denied: bool | None
    displacement_tiles: float | None
    reasons: tuple[str, ...] = ()

    def active_seconds(self, horizon: float) -> float | None:
        """Overlap of this effect with [started_at, horizon] in seconds."""
        if horizon < 0:
            return None
        if self.ends_at is None:
            return None
        if self.started_at >= horizon:
            return 0.0
        return max(0.0, min(self.ends_at, horizon) - self.started_at)


def crowd_control_effect(
    kind: str,
    *,
    started_at: float = 0.0,
    duration: float | None = None,
    slowdown_fraction: float | None = None,
    displacement_tiles: float | None = None,
) -> CrowdControlEffect:
    """Resolve a stun, freeze, slow, root or knockback effect."""
    normalized = str(kind).lower()
    if normalized not in _CC_KINDS:
        return CrowdControlEffect(
            status=CalculationStatus.INVALID,
            kind=normalized,
            started_at=started_at,
            duration=duration,
            ends_at=None,
            speed_multiplier=None,
            attack_denied=None,
            displacement_tiles=displacement_tiles,
            reasons=(f"unknown crowd-control kind {kind!r}",),
        )
    invalid: list[str] = []
    if started_at < 0:
        invalid.append("started_at must be non-negative")
    if duration is not None and duration < 0:
        invalid.append("duration must be non-negative")
    if slowdown_fraction is not None and not 0.0 < slowdown_fraction < 1.0:
        invalid.append("slowdown_fraction must be between 0 and 1")
    if displacement_tiles is not None and displacement_tiles < 0:
        invalid.append("displacement_tiles must be non-negative")
    if invalid:
        return CrowdControlEffect(
            status=CalculationStatus.INVALID,
            kind=normalized,
            started_at=started_at,
            duration=duration,
            ends_at=None,
            speed_multiplier=None,
            attack_denied=None,
            displacement_tiles=displacement_tiles,
            reasons=tuple(invalid),
        )
    if normalized in ("stun", "freeze", "root"):
        if duration is None:
            return CrowdControlEffect(
                status=CalculationStatus.INCOMPLETE,
                kind=normalized,
                started_at=started_at,
                duration=None,
                ends_at=None,
                speed_multiplier=0.0,
                attack_denied=True,
                displacement_tiles=None,
                reasons=(f"{normalized} duration unknown",),
            )
        return CrowdControlEffect(
            status=CalculationStatus.RESOLVED,
            kind=normalized,
            started_at=started_at,
            duration=duration,
            ends_at=started_at + duration,
            speed_multiplier=0.0,
            attack_denied=True,
            displacement_tiles=None,
        )
    if normalized == "slow":
        reasons: list[str] = []
        if duration is None:
            reasons.append("slow duration unknown")
        if slowdown_fraction is None:
            reasons.append("slowdown fraction unknown")
        ends_at = started_at + duration if duration is not None else None
        speed_multiplier = (
            1.0 - slowdown_fraction if slowdown_fraction is not None else None
        )
        if reasons:
            return CrowdControlEffect(
                status=CalculationStatus.INCOMPLETE,
                kind=normalized,
                started_at=started_at,
                duration=duration,
                ends_at=ends_at,
                speed_multiplier=speed_multiplier,
                attack_denied=False,
                displacement_tiles=None,
                reasons=tuple(reasons),
            )
        return CrowdControlEffect(
            status=CalculationStatus.RESOLVED,
            kind=normalized,
            started_at=started_at,
            duration=duration,
            ends_at=ends_at,
            speed_multiplier=speed_multiplier,
            attack_denied=False,
            displacement_tiles=None,
        )
    # Knockback: displacement is the required parameter.
    ends_at = started_at + duration if duration is not None else started_at
    if displacement_tiles is None:
        return CrowdControlEffect(
            status=CalculationStatus.INCOMPLETE,
            kind=normalized,
            started_at=started_at,
            duration=duration,
            ends_at=ends_at,
            speed_multiplier=1.0,
            attack_denied=False,
            displacement_tiles=None,
            reasons=("knockback distance unknown",),
        )
    return CrowdControlEffect(
        status=CalculationStatus.RESOLVED,
        kind=normalized,
        started_at=started_at,
        duration=duration,
        ends_at=ends_at,
        speed_multiplier=1.0,
        attack_denied=False,
        displacement_tiles=displacement_tiles,
    )


def action_time_after_denial(
    required_active_time: float,
    denial_intervals: Iterable[tuple[float, float]],
) -> float:
    """Real time when ``required_active_time`` of un-denied time has elapsed.

    Denial intervals (stun/freeze) pause an attack timer or movement without
    resetting it. Intervals are half-open ``(start, end)`` and may overlap.
    """
    if required_active_time < 0:
        raise ValueError("required_active_time must be non-negative")
    intervals: list[tuple[float, float]] = []
    for start, end in denial_intervals:
        if start < 0 or end < start:
            raise ValueError(
                "denial intervals must be non-negative with end >= start"
            )
        intervals.append((float(start), float(end)))
    if required_active_time == 0 or not intervals:
        return float(required_active_time)
    intervals.sort()
    remaining = float(required_active_time)
    current = 0.0
    for start, end in intervals:
        if end <= current:
            continue
        if start > current:
            available = start - current
            if remaining <= available + _EPS:
                return current + remaining
            remaining -= available
            current = start
        current = max(current, end)
    return current + remaining


BURST_KINDS = frozenset({"death", "spawn", "charge", "jump", "dash"})


@dataclass(frozen=True)
class BurstTarget:
    """One potential victim of an area burst, with optional geometry."""

    label: str
    hp: float
    shield_hp: float = 0.0
    distance: float | None = None
    radius: float = 0.0


@dataclass(frozen=True)
class BurstHit:
    label: str
    result: DamageResult


@dataclass(frozen=True)
class BurstDamageResult:
    """One burst (death/spawn/charge/jump/dash) applied to several targets."""

    status: CalculationStatus
    kind: str
    damage_per_target: float | None
    hits: int
    total_raw_damage: float
    total_effective_damage: float
    overkill: float
    hit_results: tuple[BurstHit, ...]
    reasons: tuple[str, ...] = ()


def _empty_burst(
    status: CalculationStatus,
    kind: str,
    damage: float | None,
    reasons: tuple[str, ...],
) -> BurstDamageResult:
    return BurstDamageResult(
        status=status,
        kind=kind,
        damage_per_target=damage,
        hits=0,
        total_raw_damage=0.0,
        total_effective_damage=0.0,
        overkill=0.0,
        hit_results=(),
        reasons=reasons,
    )


def area_burst_damage(
    kind: str,
    damage: float | None,
    targets: Sequence[BurstTarget],
    *,
    radius: float | None = None,
) -> BurstDamageResult:
    """Apply one area hit (death, spawn, charge, jump or dash) to targets.

    Targets without a ``distance`` are assumed to be inside the burst (the
    caller took them from the board). If any target supplies a distance and
    the burst radius is unknown, the calculation is INCOMPLETE instead of
    guessing who was hit. A target is hit when
    ``distance <= radius + target.radius`` (collision-aware).
    """
    normalized = str(kind).lower()
    if normalized not in BURST_KINDS:
        return _empty_burst(
            CalculationStatus.INVALID,
            normalized,
            damage,
            (f"unknown burst kind {kind!r}",),
        )
    invalid: list[str] = []
    if damage is not None and damage < 0:
        invalid.append("damage must be non-negative")
    if radius is not None and radius < 0:
        invalid.append("radius must be non-negative")
    for target in targets:
        if target.hp < 0 or target.shield_hp < 0:
            invalid.append(
                f"{target.label}: hp and shield must be non-negative"
            )
        if target.radius < 0:
            invalid.append(f"{target.label}: radius must be non-negative")
        if target.distance is not None and target.distance < 0:
            invalid.append(f"{target.label}: distance must be non-negative")
    if invalid:
        return _empty_burst(
            CalculationStatus.INVALID, normalized, damage, tuple(invalid)
        )
    if damage is None:
        return _empty_burst(
            CalculationStatus.INCOMPLETE,
            normalized,
            None,
            (f"{normalized} damage unknown",),
        )
    needs_radius = any(target.distance is not None for target in targets)
    if needs_radius and radius is None:
        return _empty_burst(
            CalculationStatus.INCOMPLETE,
            normalized,
            damage,
            (
                (
                    f"{normalized} radius unknown; cannot resolve targets by "
                    "distance"
                ),
            ),
        )
    hit_results: list[BurstHit] = []
    for target in targets:
        if (
            needs_radius
            and radius is not None
            and target.distance is not None
            and target.distance > radius + target.radius + _EPS
        ):
            continue
        result = apply_damage(target.hp, target.shield_hp, damage)
        hit_results.append(BurstHit(label=target.label, result=result))
    total_raw = sum(item.result.raw_damage for item in hit_results)
    total_effective = sum(item.result.effective_damage for item in hit_results)
    total_overkill = sum(item.result.overkill for item in hit_results)
    return BurstDamageResult(
        status=CalculationStatus.RESOLVED,
        kind=normalized,
        damage_per_target=damage,
        hits=len(hit_results),
        total_raw_damage=total_raw,
        total_effective_damage=total_effective,
        overkill=total_overkill,
        hit_results=tuple(hit_results),
    )


@dataclass(frozen=True)
class RangeCheckResult:
    """Whether a target lies within a mechanic's activation range."""

    status: CalculationStatus
    kind: str
    distance: float | None
    minimum: float | None
    maximum: float | None
    in_range: bool | None
    reasons: tuple[str, ...] = ()


def range_check(
    kind: str,
    distance: float | None,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> RangeCheckResult:
    """Check jump/dash/charge range, naming whichever bound is unknown."""
    invalid: list[str] = []
    if distance is not None and distance < 0:
        invalid.append("distance must be non-negative")
    if minimum is not None and minimum < 0:
        invalid.append("minimum must be non-negative")
    if maximum is not None and maximum < 0:
        invalid.append("maximum must be non-negative")
    if minimum is not None and maximum is not None and minimum > maximum:
        invalid.append("minimum cannot exceed maximum")
    if invalid:
        return RangeCheckResult(
            CalculationStatus.INVALID,
            kind,
            distance,
            minimum,
            maximum,
            None,
            tuple(invalid),
        )
    reasons: list[str] = []
    if distance is None:
        reasons.append("target distance unknown")
    if maximum is None:
        reasons.append(f"{kind} range unknown")
    if reasons:
        return RangeCheckResult(
            CalculationStatus.INCOMPLETE,
            kind,
            distance,
            minimum,
            maximum,
            None,
            tuple(reasons),
        )
    assert distance is not None
    assert maximum is not None
    low = 0.0 if minimum is None else minimum
    if distance < low - _EPS or distance > maximum + _EPS:
        return RangeCheckResult(
            CalculationStatus.RESOLVED,
            kind,
            distance,
            minimum,
            maximum,
            False,
            (
                (
                    f"target at {distance:g} tiles is outside {kind} range "
                    f"{low:g}-{maximum:g}"
                ),
            ),
        )
    return RangeCheckResult(
        CalculationStatus.RESOLVED,
        kind,
        distance,
        minimum,
        maximum,
        True,
    )


@dataclass(frozen=True)
class ChargeAttackResult:
    """Which damage a charge-capable unit deals on its next hit."""

    status: CalculationStatus
    damage: float | None
    charge_ready: bool | None
    source: str | None
    reasons: tuple[str, ...] = ()


def charge_attack(
    base_damage: float | None,
    charge_damage: float | None,
    *,
    distance_travelled: float | None = None,
    required_distance: float | None = None,
    charge_ready: bool | None = None,
) -> ChargeAttackResult:
    """Select charge damage when ready, base damage otherwise.

    The reference publishes charge damage but not the distance/time needed
    to become charge-ready. Without an explicit ``charge_ready`` flag or a
    supplied ``required_distance`` the choice is INCOMPLETE, never a guess.
    """
    invalid: list[str] = []
    for name, value in (
        ("base_damage", base_damage),
        ("charge_damage", charge_damage),
        ("distance_travelled", distance_travelled),
        ("required_distance", required_distance),
    ):
        if value is not None and value < 0:
            invalid.append(f"{name} must be non-negative")
    if invalid:
        return ChargeAttackResult(
            CalculationStatus.INVALID,
            None,
            None,
            None,
            tuple(invalid),
        )
    ready: bool
    if charge_ready is not None:
        ready = charge_ready
    elif distance_travelled is None:
        return ChargeAttackResult(
            CalculationStatus.INCOMPLETE,
            None,
            None,
            None,
            (
                (
                    "charge state unknown; distance travelled and trigger "
                    "distance not provided"
                ),
            ),
        )
    elif required_distance is None:
        return ChargeAttackResult(
            CalculationStatus.INCOMPLETE,
            None,
            None,
            None,
            (
                (
                    "charge trigger distance unknown; cannot decide whether "
                    "charge damage applies"
                ),
            ),
        )
    else:
        ready = distance_travelled >= required_distance - _EPS
    if ready:
        if charge_damage is None:
            return ChargeAttackResult(
                CalculationStatus.INCOMPLETE,
                None,
                True,
                None,
                ("charge damage unknown",),
            )
        return ChargeAttackResult(
            CalculationStatus.RESOLVED, charge_damage, True, "charge"
        )
    if base_damage is None:
        return ChargeAttackResult(
            CalculationStatus.INCOMPLETE,
            None,
            False,
            None,
            ("base damage unknown",),
        )
    return ChargeAttackResult(
        CalculationStatus.RESOLVED, base_damage, False, "base"
    )


@dataclass(frozen=True)
class PierceTarget:
    """One target for a line/piercing attack (absolute arena position)."""

    label: str
    hp: float
    shield_hp: float = 0.0
    position: tuple[float, float] | None = None
    radius: float = 0.0


@dataclass(frozen=True)
class PierceResult:
    status: CalculationStatus
    damage_per_target: float | None
    max_targets: int | None
    hit_labels: tuple[str, ...]
    hit_results: tuple[BurstHit, ...]
    reasons: tuple[str, ...] = ()


def piercing_damage(
    damage: float | None,
    targets: Sequence[PierceTarget],
    *,
    origin: tuple[float, float] = (0.0, 0.0),
    direction: tuple[float, float] = (0.0, 1.0),
    length: float | None = None,
    width: float | None = None,
    max_targets: int | None = None,
) -> PierceResult:
    """Damage for every target in a rectangular piercing path.

    The corridor starts at ``origin``, extends ``length`` along
    ``direction`` and is ``width`` wide. A target with a position is hit
    when its circle overlaps the corridor (collision-aware). Targets
    without a position are assumed to be on the path in input order after
    positioned targets. Missing length/width when positions are supplied
    yields INCOMPLETE.
    """
    invalid: list[str] = []
    if damage is not None and damage < 0:
        invalid.append("damage must be non-negative")
    if length is not None and length < 0:
        invalid.append("length must be non-negative")
    if width is not None and width < 0:
        invalid.append("width must be non-negative")
    if max_targets is not None and max_targets < 0:
        invalid.append("max_targets must be non-negative")
    if hypot(direction[0], direction[1]) <= _EPS:
        invalid.append("direction vector must be non-zero")
    for target in targets:
        if target.hp < 0 or target.shield_hp < 0:
            invalid.append(
                f"{target.label}: hp and shield must be non-negative"
            )
        if target.radius < 0:
            invalid.append(f"{target.label}: radius must be non-negative")
    if invalid:
        return PierceResult(
            CalculationStatus.INVALID,
            damage,
            max_targets,
            (),
            (),
            tuple(invalid),
        )
    if damage is None:
        return PierceResult(
            CalculationStatus.INCOMPLETE,
            None,
            max_targets,
            (),
            (),
            ("pierce damage unknown",),
        )
    positioned = any(target.position is not None for target in targets)
    if positioned:
        missing: list[str] = []
        if length is None:
            missing.append("pierce length unknown")
        if width is None:
            missing.append("pierce width unknown")
        if missing:
            return PierceResult(
                CalculationStatus.INCOMPLETE,
                damage,
                max_targets,
                (),
                (),
                tuple(missing),
            )
    assert not positioned or (length is not None and width is not None)
    selected: list[tuple[tuple[int, float], PierceTarget]] = []
    norm = hypot(direction[0], direction[1])
    ux, uy = direction[0] / norm, direction[1] / norm
    half_width = (width or 0.0) / 2.0
    for index, target in enumerate(targets):
        if not positioned:
            selected.append(((0, float(index)), target))
            continue
        if target.position is None:
            selected.append(((1, float(index)), target))
            continue
        assert length is not None
        assert width is not None
        rx = target.position[0] - origin[0]
        ry = target.position[1] - origin[1]
        along = rx * ux + ry * uy
        perpendicular = abs(rx * uy - ry * ux)
        in_path = (
            along >= -target.radius - _EPS
            and along <= length + target.radius + _EPS
            and perpendicular <= half_width + target.radius + _EPS
        )
        if in_path:
            selected.append(((0, along), target))
    selected.sort(key=lambda item: item[0])
    if max_targets is not None:
        selected = selected[:max_targets]
    hit_results: list[BurstHit] = []
    for _, target in selected:
        result = apply_damage(target.hp, target.shield_hp, damage)
        hit_results.append(BurstHit(label=target.label, result=result))
    return PierceResult(
        status=CalculationStatus.RESOLVED,
        damage_per_target=damage,
        max_targets=max_targets,
        hit_labels=tuple(item.label for item in hit_results),
        hit_results=tuple(hit_results),
    )


@dataclass(frozen=True)
class ChainTarget:
    """One target for a chained attack (absolute arena position)."""

    label: str
    hp: float
    shield_hp: float = 0.0
    position: tuple[float, float] | None = None
    radius: float = 0.0


@dataclass(frozen=True)
class ChainResult:
    status: CalculationStatus
    damage_per_target: float | None
    max_targets: int | None
    chain_range: float | None
    hit_labels: tuple[str, ...]
    hit_results: tuple[BurstHit, ...]
    reasons: tuple[str, ...] = ()


def chained_damage(
    damage: float | None,
    targets: Sequence[ChainTarget],
    *,
    max_targets: int | None = None,
    chain_range: float | None = None,
    unlimited: bool = False,
    first_target: str | None = None,
) -> ChainResult:
    """Damage along a chain that hops to the nearest target in range.

    The reference publishes the number of chained targets (for example
    Electro Dragon 3, Electro Spirit 9) but not the hop range. When the hop
    range is unknown and the chain would need to continue, the primary hit
    is still resolved and the result is INCOMPLETE with the reason.
    """
    invalid: list[str] = []
    if damage is not None and damage < 0:
        invalid.append("damage must be non-negative")
    if max_targets is not None and max_targets < 0:
        invalid.append("max_targets must be non-negative")
    if chain_range is not None and chain_range <= 0:
        invalid.append("chain_range must be positive")
    for target in targets:
        if target.hp < 0 or target.shield_hp < 0:
            invalid.append(
                f"{target.label}: hp and shield must be non-negative"
            )
        if target.radius < 0:
            invalid.append(f"{target.label}: radius must be non-negative")
    if invalid:
        return ChainResult(
            CalculationStatus.INVALID,
            damage,
            max_targets,
            chain_range,
            (),
            (),
            tuple(invalid),
        )
    if damage is None:
        return ChainResult(
            CalculationStatus.INCOMPLETE,
            None,
            max_targets,
            chain_range,
            (),
            (),
            ("chain damage unknown",),
        )
    if not targets:
        return ChainResult(
            CalculationStatus.RESOLVED,
            damage,
            max_targets,
            chain_range,
            (),
            (),
        )
    ordered = list(targets)
    if first_target is not None:
        match = next(
            (
                i
                for i, target in enumerate(ordered)
                if target.label == first_target
            ),
            None,
        )
        if match is None:
            return ChainResult(
                CalculationStatus.INVALID,
                damage,
                max_targets,
                chain_range,
                (),
                (),
                (f"first target {first_target!r} not among targets",),
            )
        ordered.insert(0, ordered.pop(match))
    reasons: list[str] = []
    if unlimited:
        limit = len(ordered)
    elif max_targets is None:
        reasons.append(
            "max chain targets unknown; only primary target resolved"
        )
        limit = 1
    else:
        limit = min(max_targets, len(ordered))
    chosen: list[ChainTarget] = []
    remaining = ordered[1:]
    if limit > 0:
        chosen.append(ordered[0])
    while len(chosen) < limit:
        current = chosen[-1]
        if chain_range is None:
            reasons.append(
                "chain hop range unknown; remaining chain targets not resolved"
            )
            break
        if current.position is None or any(
            candidate.position is None for candidate in remaining
        ):
            reasons.append(
                "chain target positions unknown; remaining chain targets "
                "not resolved"
            )
            break
        assert current.position is not None
        nearest_index: int | None = None
        nearest_distance = 0.0
        for index, candidate in enumerate(remaining):
            if candidate.position is None:
                continue
            distance = distance_between(current.position, candidate.position)
            if distance <= chain_range + _EPS and (
                nearest_index is None or distance < nearest_distance
            ):
                nearest_index = index
                nearest_distance = distance
        if nearest_index is None:
            break
        chosen.append(remaining.pop(nearest_index))
    hit_results = tuple(
        BurstHit(
            label=target.label,
            result=apply_damage(target.hp, target.shield_hp, damage),
        )
        for target in chosen
    )
    return ChainResult(
        status=(
            CalculationStatus.INCOMPLETE
            if reasons
            else CalculationStatus.RESOLVED
        ),
        damage_per_target=damage,
        max_targets=max_targets,
        chain_range=chain_range,
        hit_labels=tuple(item.label for item in hit_results),
        hit_results=hit_results,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class SpawnTimeline:
    """Times at which a periodic spawner produces units."""

    status: CalculationStatus
    interval: float | None
    first_spawn: float | None
    lifetime: float | None
    horizon: float | None
    spawn_times: tuple[float, ...]
    reasons: tuple[str, ...] = ()


def scheduled_spawn_times(
    interval: float | None,
    *,
    lifetime: float | None = None,
    first_spawn: float | None = None,
    horizon: float | None = None,
    max_spawns: int | None = None,
) -> SpawnTimeline:
    """Deterministic spawn schedule for a periodic building or troop.

    By default the first unit appears one interval after deployment
    (``first_spawn=interval``); pass ``first_spawn=0`` for an immediate
    spawn. Spawns at or before min(lifetime, horizon) are listed. When both
    lifetime and horizon are unknown without ``max_spawns``, the schedule
    is INCOMPLETE.
    """
    invalid: list[str] = []
    if interval is not None and interval <= 0:
        invalid.append("spawn interval must be positive")
    if lifetime is not None and lifetime < 0:
        invalid.append("lifetime must be non-negative")
    if first_spawn is not None and first_spawn < 0:
        invalid.append("first_spawn must be non-negative")
    if horizon is not None and horizon < 0:
        invalid.append("horizon must be non-negative")
    if max_spawns is not None and max_spawns < 0:
        invalid.append("max_spawns must be non-negative")
    if invalid:
        return SpawnTimeline(
            CalculationStatus.INVALID,
            interval,
            first_spawn,
            lifetime,
            horizon,
            (),
            tuple(invalid),
        )
    if interval is None:
        return SpawnTimeline(
            CalculationStatus.INCOMPLETE,
            None,
            first_spawn,
            lifetime,
            horizon,
            (),
            ("spawn interval unknown",),
        )
    start = interval if first_spawn is None else first_spawn
    limit_time: float | None
    if lifetime is not None and horizon is not None:
        limit_time = min(lifetime, horizon)
    elif lifetime is not None:
        limit_time = lifetime
    elif horizon is not None:
        limit_time = horizon
    else:
        limit_time = None
    if limit_time is None and max_spawns is None:
        return SpawnTimeline(
            CalculationStatus.INCOMPLETE,
            interval,
            start,
            lifetime,
            horizon,
            (),
            ("spawn horizon and lifetime unknown",),
        )
    times: list[float] = []
    current = start
    while True:
        if max_spawns is not None and len(times) >= max_spawns:
            break
        if limit_time is not None and current > limit_time + _EPS:
            break
        times.append(round(current, 6))
        current += interval
    return SpawnTimeline(
        CalculationStatus.RESOLVED,
        interval,
        start,
        lifetime,
        horizon,
        tuple(times),
    )

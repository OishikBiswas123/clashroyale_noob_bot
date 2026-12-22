"""Level-aware combat calculations for recognized Clash Royale units.

This is a deterministic short-horizon model, not a complete clone of the game
simulation. It reports unsupported mechanics instead of silently treating
them as zero. Unit positions use arena tiles; movement conversion is only
available when explicitly supplied by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, hypot

from clashroyale_noob_bot.game import card_reference, game_data


@dataclass(frozen=True)
class Combatant:
    """A unit instance in a hypothetical interaction."""

    name: str
    x: float
    y: float
    level: int = game_data.DEFAULT_LEVEL
    hp: float | None = None
    shield_hp: float | None = None
    count: int = 1
    side: str = "ally"


@dataclass(frozen=True)
class AttackProfile:
    damage: float
    interval: float
    first_hit_delay: float
    range_tiles: float
    attacks_air: bool
    attacks_ground: bool
    splash_radius: float
    target_buildings_only: bool


@dataclass
class CombatResult:
    status: str
    duration: float
    winner: str | None
    survivors: dict[str, float | None]
    damage_dealt: dict[str, float]
    hits: dict[str, int]
    hit_times: dict[str, list[float]]
    notes: list[str] = field(default_factory=list)
    source: str = "project game_data.json; source game version unrecorded"


def attack_profile(
    name: str, level: int = game_data.DEFAULT_LEVEL
) -> AttackProfile:
    """Return a basic attack profile from the project's level-scaled unit data."""
    s, _ = card_reference.unit_stats(name, level)
    return AttackProfile(
        damage=float(s["damage"] or 0),
        interval=float(s["hit_speed"] or 0),
        first_hit_delay=float(s["first_hit"] or 0),
        range_tiles=float(s["range"] or 0),
        attacks_air=bool(s["attacks_air"]),
        attacks_ground=bool(s["attacks_ground"]),
        splash_radius=float(s["area_damage_radius"] or 0),
        target_buildings_only=bool(s["targets_only_buildings"]),
    )


def hits_to_kill(
    hp: float, damage_per_hit: float, shield_hp: float = 0
) -> int | None:
    """Exact hit count for a constant direct-damage attack, including shield HP."""
    if hp < 0 or shield_hp < 0 or damage_per_hit <= 0:
        return None
    return ceil((hp + shield_hp) / damage_per_hit)


def direct_damage_timeline(
    hp: float,
    damage_per_hit: float,
    interval: float,
    first_hit_delay: float = 0,
    shield_hp: float = 0,
    max_time: float = 60,
) -> dict[str, object]:
    """Resolve a single uninterrupted attack sequence, with overkill tracked."""
    if (
        min(hp, shield_hp, first_hit_delay, max_time) < 0
        or damage_per_hit <= 0
        or interval <= 0
    ):
        return {
            "status": "invalid_input",
            "hit_times": [],
            "damage": 0,
            "remaining_hp": hp,
            "remaining_shield": shield_hp,
        }
    times: list[float] = []
    raw = 0.0
    shield, health = shield_hp, hp
    t = first_hit_delay
    while t <= max_time and health + shield > 0:
        times.append(round(t, 6))
        raw += damage_per_hit
        absorbed = min(shield, damage_per_hit)
        shield -= absorbed
        health = max(0.0, health - (damage_per_hit - absorbed))
        t += interval
    return {
        "status": "resolved" if health == 0 else "horizon_reached",
        "hit_times": times,
        "hits": len(times),
        "raw_damage": raw,
        "effective_damage": hp + shield_hp - health - shield,
        "overkill": max(0.0, raw - hp - shield_hp),
        "remaining_hp": health,
        "remaining_shield": shield,
        "kill_time": times[-1] if health == 0 and times else None,
    }


def simulate_duel(
    first: Combatant,
    second: Combatant,
    *,
    max_time: float = 30,
    move_speed_tiles_per_second: dict[str, float] | None = None,
    collision_radii: dict[str, float] | None = None,
) -> CombatResult:
    """Simulate two unit tracks exchanging attacks at discrete hit times.

    This first version models target eligibility, reach time when callers
    provide a verified tile-speed conversion, first-hit delays, hit intervals,
    direct damage and shields. It does not guess projectile travel, retargets,
    stun/knockback, charge mechanics, tower fire, or splash target clusters.
    """
    a_stats, _ = card_reference.unit_stats(first.name, first.level)
    b_stats, _ = card_reference.unit_stats(second.name, second.level)
    notes: list[str] = []
    speeds = move_speed_tiles_per_second or {}
    radii = collision_radii or {}
    units = {"ally": first, "enemy": second}
    stats = {"ally": a_stats, "enemy": b_stats}
    hp = {
        side: float(
            u.hp if u.hp is not None else stats[side]["hitpoints"] or 0
        )
        * max(1, u.count)
        for side, u in units.items()
    }
    shields = {
        side: float(
            u.shield_hp
            if u.shield_hp is not None
            else stats[side]["shield_hitpoints"] or 0
        )
        * max(1, u.count)
        for side, u in units.items()
    }
    damage = {"ally": 0.0, "enemy": 0.0}
    hits = {"ally": 0, "enemy": 0}
    hit_times: dict[str, list[float]] = {"ally": [], "enemy": []}
    next_hit: dict[str, float | None] = {"ally": None, "enemy": None}

    def can_attack(side: str, target: str) -> bool:
        own, foe = units[side], units[target]
        s = stats[side]
        foe_air = bool(stats[target]["flying"])
        if s["targets_only_buildings"] and not stats[target]["building"]:
            return False
        if foe_air and not s["attacks_air"]:
            return False
        if not foe_air and not s["attacks_ground"]:
            return False
        dist = hypot(own.x - foe.x, own.y - foe.y)
        reach = (
            float(s["range"] or 0)
            + float(radii.get(own.name, 0))
            + float(radii.get(foe.name, 0))
        )
        if dist > reach:
            speed = speeds.get(own.name)
            if speed is None or speed <= 0:
                notes.append(
                    f"{own.name}: movement-to-range unknown; no speed conversion supplied"
                )
                return False
            return True
        return True

    for side, target in (("ally", "enemy"), ("enemy", "ally")):
        if can_attack(side, target):
            s = stats[side]
            dist = hypot(
                units[side].x - units[target].x,
                units[side].y - units[target].y,
            )
            reach = (
                float(s["range"] or 0)
                + float(radii.get(units[side].name, 0))
                + float(radii.get(units[target].name, 0))
            )
            travel = (
                max(0.0, dist - reach) / speeds[units[side].name]
                if dist > reach and units[side].name in speeds
                else 0.0
            )
            next_hit[side] = travel + float(s["first_hit"] or 0)
        else:
            notes.append(
                f"{units[side].name} cannot attack {units[target].name} with the recorded target rules"
            )

    t = 0.0
    while (
        t <= max_time
        and hp["ally"] + shields["ally"] > 0
        and hp["enemy"] + shields["enemy"] > 0
    ):
        due = [
            (when, side)
            for side, when in next_hit.items()
            if when is not None and when <= t + 1e-9
        ]
        if not due:
            future = [
                when
                for when in next_hit.values()
                if when is not None and when > t
            ]
            if not future:
                break
            t = min(future)
            due = [
                (when, side)
                for side, when in next_hit.items()
                if when is not None and when <= t + 1e-9
            ]
        # Simultaneous hits resolve in the same event step.
        for _, side in due:
            target = "enemy" if side == "ally" else "ally"
            if hp[target] + shields[target] <= 0:
                next_hit[side] = None
                continue
            # Count is a first-order swarm approximation: same-frame attacks
            # are aggregated against one target. Spatial spread and retargets
            # remain outside this duel model.
            dealt = float(stats[side]["damage"] or 0) * max(
                1, units[side].count
            )
            if dealt <= 0:
                notes.append(
                    f"{units[side].name}: damage is unknown or zero in current data"
                )
                next_hit[side] = None
                continue
            damage[side] += dealt
            hits[side] += 1
            hit_times[side].append(round(t, 6))
            absorb = min(shields[target], dealt)
            shields[target] -= absorb
            hp[target] = max(0.0, hp[target] - (dealt - absorb))
            interval = float(stats[side]["hit_speed"] or 0)
            next_hit[side] = t + interval if interval > 0 else None

    alive_a, alive_b = (
        hp["ally"] + shields["ally"] > 0,
        hp["enemy"] + shields["enemy"] > 0,
    )
    winner = (
        "ally"
        if alive_a and not alive_b
        else "enemy"
        if alive_b and not alive_a
        else None
    )
    if any(float(stats[s]["area_damage_radius"] or 0) > 0 for s in stats):
        notes.append(
            "splash damage radius is recorded, but this two-unit duel does not model splash against additional targets"
        )
    if any(stats[s]["projectile"] for s in stats):
        notes.append("projectile travel time and interception are not modeled")
    if any(stats[s]["death_damage"] for s in stats):
        notes.append("death damage is not applied in this first-version duel")
    notes.append(
        "combat data derives from the project's legacy export; its game build is not verified against December 2026"
    )
    return CombatResult(
        "resolved" if winner else "inconclusive",
        min(t, max_time),
        winner,
        {s: hp[s] + shields[s] for s in units},
        damage,
        hits,
        hit_times,
        notes,
    )


def candidate_combat_score(
    action: object, state: object
) -> tuple[float, list[str]]:
    """A conservative combat tie-breaker for an affordable troop placement.

    It scores only combat that the current model can resolve from recognized
    enemies and recorded ranges. It assumes Level 11 for both sides because
    the live state currently carries no troop-level estimate. Spells and
    unsupported interactions score zero and leave the existing action score
    untouched.
    """
    card = action.CARD
    if not card.units or not state.enemies:
        return 0.0, []
    card_data = game_data.data()["cards"].get(card.name)
    summons = {
        s["unit"]: s.get("count", 1)
        for s in (card_data or {}).get("summons", [])
    }
    score = 0.0
    explanations: list[str] = []
    for own_unit in card.units:
        own_count = int(summons.get(own_unit.name, 1))
        for enemy_det in state.enemies:
            result = simulate_duel(
                Combatant(
                    own_unit.name,
                    action.tile_x,
                    action.tile_y,
                    count=own_count,
                ),
                Combatant(
                    enemy_det.unit.name,
                    enemy_det.position.tile_x,
                    enemy_det.position.tile_y,
                    side="enemy",
                ),
                max_time=8,
            )
            if not result.hits["ally"] and not result.hits["enemy"]:
                continue
            enemy_stats, _ = card_reference.unit_stats(
                enemy_det.unit.name, game_data.DEFAULT_LEVEL
            )
            enemy_pool = float(enemy_stats["hitpoints"] or 0) + float(
                enemy_stats["shield_hitpoints"] or 0
            )
            own_stats, _ = card_reference.unit_stats(
                own_unit.name, game_data.DEFAULT_LEVEL
            )
            our_pool = float(own_stats["hitpoints"] or 0) * own_count
            effective_to_enemy = min(result.damage_dealt["ally"], enemy_pool)
            received = min(result.damage_dealt["enemy"], our_pool)
            # One point of damage dealt and prevented have equal local value;
            # this term is strictly a tie-breaker behind the existing policy.
            score += effective_to_enemy - received
            explanations.append(
                f"{own_unit.name} vs {enemy_det.unit.name}: {result.hits['ally']} / {result.hits['enemy']} hits, "
                f"{effective_to_enemy:g} damage dealt, {received:g} received (Level 11 assumed)"
            )
    if explanations:
        explanations.append(
            "tie-break estimate only: legacy stats, full-health enemies, equal Level 11, no tower/projectile/splash support"
        )
    return score, explanations

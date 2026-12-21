"""Deterministic short-horizon battle simulator.

The simulator is a time-stepped entity model (default 20 ticks per second),
not a damage-per-second comparison. Units deploy, acquire legal targets,
walk routes around the river and towers, attack on their own timings, and
resolve simultaneous hits against a shared health pool with shields.

It is deliberately honest about scope. Unsupported mechanics (charge, spawn
cadence, projectile travel, spell wave timing, and so on) are listed in the
result's ``incomplete_reasons`` instead of being silently treated as zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import cos, pi, sin

from clashroyale_noob_bot.intelligence import arena as arena_module
from clashroyale_noob_bot.intelligence import mechanics
from clashroyale_noob_bot.intelligence.arena import (
    TOWER_CENTRES,
    TOWER_RADIUS,
    Arena,
    Point,
    default_arena,
)
from clashroyale_noob_bot.intelligence.catalog import (
    Catalog,
    CatalogError,
    default_catalog,
)
from clashroyale_noob_bot.intelligence.mechanics import (
    speed_tiles_per_second,
)

# Secondary effects of one-shot spirits that the entity model cannot express.
ONE_SHOT_EFFECT_NOTES = {
    "ice_spirit": "freeze/slow secondary effect",
    "electro_spirit": "stun/chain secondary effect",
    "heal_spirit": "ally healing secondary effect",
}


class Side(StrEnum):
    ALLY = "ally"
    ENEMY = "enemy"

    @property
    def opponent(self) -> Side:
        return Side.ENEMY if self is Side.ALLY else Side.ALLY


class EntityKind(StrEnum):
    UNIT = "unit"
    BUILDING = "building"
    TOWER = "tower"


@dataclass(frozen=True)
class SpawnRequest:
    side: Side
    card_key: str
    unit_key: str
    point: Point
    level: int = 11
    count: int | None = None
    hp: float | None = None
    shield_hp: float | None = None
    # State units have already finished deploying; a newly played card has not.
    already_deployed: bool = False
    # Seconds after the scenario starts before this spawn is placed. Used by
    # multi-card plans to represent a follow-up play without pretending both
    # cards landed at the same instant.
    delay: float = 0.0


@dataclass(frozen=True)
class SpellCast:
    side: Side
    card_key: str
    point: Point
    level: int = 11
    delay: float = 0.0


@dataclass(frozen=True)
class TowerSetup:
    name: str
    hp: float | None = None
    level: int = 11
    active: bool | None = None


@dataclass(frozen=True)
class Scenario:
    allies: tuple[SpawnRequest, ...] = ()
    enemies: tuple[SpawnRequest, ...] = ()
    towers: tuple[TowerSetup, ...] = ()
    spells: tuple[SpellCast, ...] = ()
    duration: float = 8.0
    dt: float = 0.05

    def with_spawn(self, request: SpawnRequest) -> Scenario:
        if request.side is Side.ALLY:
            return Scenario(
                allies=(*self.allies, request),
                enemies=self.enemies,
                towers=self.towers,
                spells=self.spells,
                duration=self.duration,
                dt=self.dt,
            )
        return Scenario(
            allies=self.allies,
            enemies=(*self.enemies, request),
            towers=self.towers,
            spells=self.spells,
            duration=self.duration,
            dt=self.dt,
        )


@dataclass(frozen=True)
class SimEvent:
    time: float
    kind: str
    side: str
    source_id: int | None = None
    target_id: int | None = None
    amount: float = 0.0
    detail: str = ""


@dataclass(frozen=True)
class EntitySnapshot:
    id: int
    side: str
    kind: str
    card_key: str
    unit_key: str
    name: str
    x: float
    y: float
    hp: float
    max_hp: float
    shield: float
    max_shield: float
    alive: bool
    tower_name: str | None = None


@dataclass(frozen=True)
class SimulationResult:
    status: str
    duration: float
    ticks: int
    snapshots: tuple[EntitySnapshot, ...]
    tower_hp_before: dict[str, float]
    tower_hp_after: dict[str, float]
    damage_to_towers: dict[str, float]
    damage_to_units: dict[str, float]
    kills: dict[str, int]
    towers_destroyed: dict[str, int]
    spell_damage: dict[str, float]
    events: tuple[SimEvent, ...]
    incomplete_reasons: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return not self.incomplete_reasons

    def surviving(self, side: Side) -> list[EntitySnapshot]:
        return [
            snap
            for snap in self.snapshots
            if snap.side == side.value
            and snap.alive
            and snap.kind != EntityKind.TOWER.value
        ]

    def remaining_hp(self, side: Side) -> float:
        return sum(
            snap.hp + snap.shield
            for snap in self.snapshots
            if snap.side == side.value
            and snap.alive
            and snap.kind != EntityKind.TOWER.value
        )


@dataclass
class _Entity:
    id: int
    side: Side
    tower_name: str | None
    card_key: str
    unit_key: str
    name: str
    level: int
    x: float
    y: float
    hp: float
    max_hp: float
    shield: float
    max_shield: float
    radius: float
    flying: bool
    building: bool
    damage: float | None
    hit_speed: float | None
    first_hit: float
    attack_range: float | None
    attacks_air: bool
    attacks_ground: bool
    targets_only_buildings: bool
    area_radius: float
    speed_tps: float | None
    deploy_remaining: float
    lifetime_remaining: float | None
    attack_ready_at: float
    target_id: int | None = None
    alive: bool = True
    active: bool = True
    death_damage: float | None = None
    death_spawns: tuple[tuple[str, int], ...] = ()
    death_spawns_applied: bool = False
    one_shot: bool = False

    @property
    def is_tower(self) -> bool:
        return self.tower_name is not None

    @property
    def kind(self) -> EntityKind:
        if self.is_tower:
            return EntityKind.TOWER
        if self.building:
            return EntityKind.BUILDING
        return EntityKind.UNIT

    @property
    def can_attack(self) -> bool:
        return bool(
            self.damage
            and self.damage > 0
            and self.hit_speed
            and self.hit_speed > 0
            and self.attack_range is not None
        )

    def can_target(self, target: _Entity) -> bool:
        if target.building and self.targets_only_buildings:
            return True
        if self.targets_only_buildings:
            return False
        if target.flying:
            return self.attacks_air
        return self.attacks_ground

    def snapshot(self) -> EntitySnapshot:
        return EntitySnapshot(
            id=self.id,
            side=self.side.value,
            kind=self.kind.value,
            card_key=self.card_key,
            unit_key=self.unit_key,
            name=self.name,
            x=round(self.x, 4),
            y=round(self.y, 4),
            hp=round(max(0.0, self.hp), 4),
            max_hp=round(self.max_hp, 4),
            shield=round(max(0.0, self.shield), 4),
            max_shield=round(self.max_shield, 4),
            alive=self.alive,
            tower_name=self.tower_name,
        )


def _unit_offsets(count: int) -> list[tuple[float, float]]:
    if count <= 1:
        return [(0.0, 0.0)]
    radius = 0.28
    return [
        (
            radius * cos(2 * pi * index / count),
            radius * sin(2 * pi * index / count),
        )
        for index in range(count)
    ]


def _tower_kind(name: str) -> str:
    return "king" if "king" in name else "princess"


def _tower_side(name: str) -> Side:
    return Side.ALLY if "ally" in name else Side.ENEMY


def run_simulation(
    scenario: Scenario,
    *,
    catalog: Catalog | None = None,
    arena: Arena | None = None,
) -> SimulationResult:
    """Run a scenario and return final state plus calculation caveats."""
    engine = _Simulation(
        scenario,
        catalog=catalog or default_catalog(),
        arena=arena or default_arena(),
    )
    return engine.run()


class _Simulation:
    def __init__(
        self,
        scenario: Scenario,
        *,
        catalog: Catalog,
        arena: Arena,
    ) -> None:
        self.scenario = scenario
        self.catalog = catalog
        self.arena = arena
        self.entities: list[_Entity] = []
        self._next_id = 1
        self.events: list[SimEvent] = []
        self.reasons: list[str] = []
        self._reasons_seen: set[str] = set()
        self.spells: list[tuple[float, SpellCast]] = sorted(
            ((cast.delay, cast) for cast in scenario.spells),
            key=lambda item: item[0],
        )
        self._spell_index = 0
        self._pending_spawns: list[tuple[float, int, SpawnRequest]] = []
        self._spawn_order = 0
        self.damage_to_towers = {"ally": 0.0, "enemy": 0.0}
        self.damage_to_units = {"ally": 0.0, "enemy": 0.0}
        self.spell_damage = {"ally": 0.0, "enemy": 0.0}
        self.kills = {"ally": 0, "enemy": 0}
        self.towers_destroyed = {"ally": 0, "enemy": 0}
        self.tower_hp_before: dict[str, float] = {}

    def note(self, reason: str) -> None:
        if reason not in self._reasons_seen:
            self._reasons_seen.add(reason)
            self.reasons.append(reason)

    def _new_id(self) -> int:
        value = self._next_id
        self._next_id += 1
        return value

    def _tower_targetable(self, tower: _Entity) -> bool:
        return tower.alive and (not tower.is_tower or tower.active)

    def _spawn_tower(self, setup: TowerSetup) -> None:
        name = setup.name
        if name not in TOWER_CENTRES:
            raise ValueError(f"Unknown tower {name!r}")
        kind = _tower_kind(name)
        try:
            stats = self.catalog.tower_stats(kind, setup.level)
        except CatalogError as error:
            self.note(str(error))
            return
        center = TOWER_CENTRES[name]
        max_hp = stats.hitpoints if setup.hp is None else float(setup.hp)
        if max_hp is None:
            self.note(f"{name}: tower hitpoints unknown; tower omitted")
            return
        if max_hp <= 0:
            self.tower_hp_before[name] = 0.0
            return
        self.tower_hp_before[name] = max_hp
        active = setup.active if setup.active is not None else (kind != "king")
        spec_ok = bool(stats.damage and stats.hit_speed and stats.range)
        if not spec_ok:
            self.note(f"{kind} tower: attack statistics incomplete")
        entity = _Entity(
            id=self._new_id(),
            side=_tower_side(name),
            tower_name=name,
            card_key=name,
            unit_key=kind,
            name=name,
            level=setup.level,
            x=center[0],
            y=center[1],
            hp=max_hp,
            max_hp=max_hp,
            shield=0.0,
            max_shield=0.0,
            radius=TOWER_RADIUS[kind],
            flying=False,
            building=True,
            damage=stats.damage if spec_ok else None,
            hit_speed=stats.hit_speed,
            first_hit=0.0,
            attack_range=stats.range,
            attacks_air=True,
            attacks_ground=True,
            targets_only_buildings=False,
            area_radius=0.0,
            speed_tps=None,
            deploy_remaining=0.0,
            lifetime_remaining=None,
            attack_ready_at=0.0,
            active=active,
        )
        self.entities.append(entity)

    def _resolve_spawn_card(self, parent_card: str, unit_key: str) -> str:
        try:
            card = self.catalog.card(parent_card)
            if unit_key in card.units:
                return parent_card
        except CatalogError:
            pass
        try:
            return self.catalog.canonical_card_for_unit(unit_key).key
        except CatalogError:
            return parent_card

    def _spawn_units(
        self,
        *,
        side: Side,
        card_key: str,
        unit_key: str,
        point: Point,
        level: int,
        count: int | None,
        hp_override: float | None = None,
        shield_override: float | None = None,
        already_deployed: bool = False,
    ) -> list[_Entity]:
        resolved_card = self._resolve_spawn_card(card_key, unit_key)
        try:
            card = self.catalog.card(resolved_card)
            stats = self.catalog.unit_stats(resolved_card, unit_key, level)
        except CatalogError as error:
            self.note(f"cannot spawn {card_key}/{unit_key}: {error}")
            return []
        if count is None:
            count = card.summon_count(unit_key)
        if count <= 0:
            self.note(f"{resolved_card}/{unit_key}: summon count is unknown")
            return []
        if stats.effect_entity:
            self.note(
                f"{resolved_card}/{unit_key}: auxiliary death-effect entity; "
                "its effect is represented by the parent card's death "
                "damage/spawn mechanics"
            )
            return []
        base_hp = hp_override if hp_override is not None else stats.hitpoints
        if base_hp is None:
            self.note(
                f"{resolved_card}/{unit_key}: hitpoints unknown; unit omitted"
            )
            return []
        missing = stats.missing_fields
        if missing:
            self.note(
                f"{resolved_card}/{unit_key}: missing {', '.join(missing)}; "
                "those effects are not calculated"
            )
        for effect in card.note_unmodelled_card_effects():
            self.note(f"{resolved_card}: {effect} not modelled")
        unmodelled = self.catalog.unmodelled_mechanics(
            resolved_card, unit_key, level
        )
        if unmodelled:
            mechanic_gaps = [
                gap.field
                for gap in self.catalog.mechanic_gaps(
                    resolved_card, level, unit_key=unit_key
                )
            ]
            gap_note = (
                f"; unknown parameters: {', '.join(mechanic_gaps)}"
                if mechanic_gaps
                else ""
            )
            self.note(
                f"{resolved_card}/{unit_key}: unmodelled mechanics "
                f"({', '.join(unmodelled)}){gap_note}"
            )
        if stats.one_shot:
            effect_note = ONE_SHOT_EFFECT_NOTES.get(unit_key)
            detail = f"; {effect_note} not modelled" if effect_note else ""
            self.note(
                f"{resolved_card}/{unit_key}: single-use unit removed after "
                f"its first attack (one explosion per spirit){detail}"
            )
        if stats.projectile:
            self.note(
                f"{resolved_card}/{unit_key}: projectile travel timing not modelled"
            )
        if stats.spawns:
            cadence = ", ".join(
                f"{item.unit_key} x{item.count}"
                + (
                    f" every {item.interval:g}s"
                    if item.interval is not None
                    else " (interval unknown)"
                )
                for item in stats.spawns
            )
            self.note(
                f"{resolved_card}: spawn cadence not modelled ({cadence})"
            )
        elif stats.building and any(
            unit != unit_key and unit not in {s.unit_key for s in card.summons}
            for unit in card.units
        ):
            self.note(f"{resolved_card}: spawn cadence not present in data")
        spec = mechanics.attack_spec_from(stats)
        speed = speed_tiles_per_second(stats.speed)
        if stats.speed is not None and speed is None:
            self.note(
                f"{resolved_card}/{unit_key}: movement speed is zero/unknown"
            )
        first_hit = stats.first_hit if stats.first_hit is not None else 0.0
        if stats.first_hit is None and spec.can_attack:
            self.note(
                f"{resolved_card}/{unit_key}: first-hit delay unknown; "
                "treated as zero for this run"
            )
        deploy = (
            0.0
            if already_deployed
            else (stats.deploy_time if stats.deploy_time is not None else 0.0)
        )
        shield = (
            shield_override
            if shield_override is not None
            else (stats.shield_hitpoints or 0.0)
        )
        attack_range = stats.range
        can_attack_data = bool(
            stats.damage
            and stats.damage > 0
            and stats.hit_speed
            and stats.hit_speed > 0
            and attack_range is not None
        )
        created: list[_Entity] = []
        offsets = _unit_offsets(count)
        for dx, dy in offsets:
            entity = _Entity(
                id=self._new_id(),
                side=side,
                tower_name=None,
                card_key=resolved_card,
                unit_key=unit_key,
                name=stats.name,
                level=level,
                x=min(
                    arena_module.WIDTH,
                    max(0.0, point[0] + dx),
                ),
                y=min(
                    arena_module.HEIGHT,
                    max(0.0, point[1] + dy),
                ),
                hp=float(base_hp),
                max_hp=float(base_hp),
                shield=float(shield),
                max_shield=float(shield),
                radius=stats.collision_radius or 0.0,
                flying=bool(stats.flying),
                building=bool(stats.building),
                damage=(
                    float(stats.damage)
                    if can_attack_data and stats.damage is not None
                    else None
                ),
                hit_speed=stats.hit_speed if can_attack_data else None,
                first_hit=first_hit,
                attack_range=attack_range if can_attack_data else None,
                attacks_air=bool(stats.attacks_air),
                attacks_ground=bool(stats.attacks_ground),
                targets_only_buildings=bool(stats.targets_only_buildings),
                area_radius=float(stats.area_damage_radius or 0.0),
                speed_tps=None if stats.building else speed,
                deploy_remaining=deploy,
                lifetime_remaining=(
                    float(stats.lifetime)
                    if stats.lifetime is not None
                    else None
                ),
                attack_ready_at=self.current_time + deploy + first_hit,
                death_damage=float(stats.death_damage)
                if stats.death_damage is not None
                else None,
                death_spawns=stats.death_spawns,
                one_shot=stats.one_shot,
            )
            self.entities.append(entity)
            created.append(entity)
            self.events.append(
                SimEvent(
                    time=self.current_time,
                    kind="spawn",
                    side=side.value,
                    source_id=entity.id,
                    detail=f"{resolved_card}/{unit_key}",
                )
            )
        return created

    def _apply_spell(self, cast: SpellCast) -> None:
        try:
            card = self.catalog.card(cast.card_key)
            spell = self.catalog.spell_stats(cast.card_key, cast.level)
        except CatalogError as error:
            self.note(f"spell {cast.card_key}: {error}")
            return
        if not card.spell:
            self.note(f"{cast.card_key}: not a spell card")
            return
        if spell.waves > 1:
            self.note(
                f"{cast.card_key}: multi-wave spell timing collapsed into one cast"
            )
        for effect in card.note_unmodelled_spell_effects():
            self.note(f"{cast.card_key}: {effect} not modelled")
        for effect in card.note_unmodelled_card_effects():
            self.note(f"{cast.card_key}: {effect} not modelled")
        unquantified = self.catalog.mechanic_gaps(cast.card_key, cast.level)
        if unquantified:
            self.note(
                f"{cast.card_key}: unquantified mechanics "
                f"({', '.join(gap.field for gap in unquantified)})"
            )
        deployable_units = [
            unit
            for unit in card.units
            if not self.catalog.is_spell_payload(
                cast.card_key, unit, cast.level
            )
        ]
        if card.summons:
            for summon in card.summons:
                self._spawn_units(
                    side=cast.side,
                    card_key=cast.card_key,
                    unit_key=summon.unit_key,
                    point=cast.point,
                    level=cast.level,
                    count=summon.count,
                )
        elif deployable_units:
            self.note(
                f"{cast.card_key}: spell-spawned units have no summon count in data"
            )
        if spell.radius is None:
            if spell.damage:
                self.note(
                    f"{cast.card_key}: spell radius unknown; damage skipped"
                )
            elif not card.summons:
                self.note(f"{cast.card_key}: spell effect not modelled")
            return
        if spell.damage is None and spell.crown_tower_damage is None:
            if not card.summons and not card.units:
                self.note(f"{cast.card_key}: spell effect not modelled")
            return
        packets: list[tuple[_Entity, float]] = []
        for target in self.entities:
            if not target.alive or target.side is cast.side:
                continue
            if target.deploy_remaining > 1e-9:
                continue
            if (
                target.is_tower
                and _tower_kind(target.tower_name or "") == "king"
                and not target.active
            ):
                # Spells can hit a bound king tower, but not while it is still
                # behind both princess towers and inactive.
                continue
            distance = mechanics.distance_between(
                cast.point, (target.x, target.y)
            )
            if distance > spell.radius + target.radius:
                continue
            per_hit = (
                spell.crown_tower_damage if target.is_tower else spell.damage
            )
            if per_hit is None:
                self.note(
                    f"{cast.card_key}: {'crown tower' if target.is_tower else 'unit'} "
                    "damage unknown"
                )
                continue
            packets.append((target, per_hit * spell.waves))
        if packets:
            at_time = self.current_time
            self.events.append(
                SimEvent(
                    time=at_time,
                    kind="spell",
                    side=cast.side.value,
                    amount=sum(amount for _, amount in packets),
                    detail=cast.card_key,
                )
            )
            self._apply_packets(
                [
                    (None, target, amount, cast.side)
                    for target, amount in packets
                ],
                at_time,
                from_spell=True,
            )

    def _apply_packets(
        self,
        packets: list[tuple[_Entity | None, _Entity, float, Side]],
        at_time: float,
        *,
        from_spell: bool = False,
    ) -> None:
        totals: dict[int, float] = {}
        targets: dict[int, _Entity] = {}
        attackers: dict[int, _Entity | None] = {}
        attacker_sides: dict[int, Side] = {}
        for attacker, target, amount, side in packets:
            if not target.alive or amount <= 0:
                continue
            totals[target.id] = totals.get(target.id, 0.0) + amount
            targets[target.id] = target
            attackers.setdefault(target.id, attacker)
            attacker_sides[target.id] = side
        for target_id, total in totals.items():
            target = targets[target_id]
            if not target.alive:
                continue
            attacker = attackers[target_id]
            side = attacker_sides[target_id]
            result = mechanics.apply_damage(target.hp, target.shield, total)
            target.hp = result.hp_after
            target.shield = result.shield_after
            if from_spell:
                self.spell_damage[side.value] += result.effective_damage
            if target.is_tower:
                self.damage_to_towers[side.value] += result.effective_damage
            else:
                self.damage_to_units[side.value] += result.effective_damage
            self.events.append(
                SimEvent(
                    time=at_time,
                    kind="damage",
                    side=side.value,
                    source_id=attacker.id if attacker else None,
                    target_id=target.id,
                    amount=round(result.effective_damage, 4),
                    detail="overkill=" + str(round(result.overkill, 4)),
                )
            )
            if target.is_tower and result.health_damage > 0:
                self._activate_king_for_side(target.side)
            if result.killed and target.alive:
                target.alive = False
                if target.is_tower:
                    self.events.append(
                        SimEvent(
                            time=at_time,
                            kind="tower_destroyed",
                            side=side.value,
                            target_id=target.id,
                            detail=target.tower_name or "",
                        )
                    )
                    self.towers_destroyed[side.value] += 1
                    self._activate_king_for_side(target.side)
                else:
                    self.kills[side.value] += 1
                    self.events.append(
                        SimEvent(
                            time=at_time,
                            kind="death",
                            side=target.side.value,
                            target_id=target.id,
                            detail=f"{target.card_key}/{target.unit_key}",
                        )
                    )
                    if target.death_damage:
                        radius = max(target.area_radius, 0.5)
                        self.note(
                            f"{target.card_key}/{target.unit_key}: death damage "
                            "uses local area approximation"
                        )
                        death_packets = [
                            (
                                target,
                                other,
                                target.death_damage,
                                target.side,
                            )
                            for other in self.entities
                            if (
                                other.alive
                                and other.side is not target.side
                                and other is not target
                                and mechanics.distance_between(
                                    (target.x, target.y), (other.x, other.y)
                                )
                                <= radius + other.radius
                            )
                        ]
                        if death_packets:
                            # Avoid unbounded recursion with a flat apply.
                            for (
                                _attacker,
                                other,
                                amount,
                                _side,
                            ) in death_packets:
                                if not other.alive:
                                    continue
                                res = mechanics.apply_damage(
                                    other.hp, other.shield, amount
                                )
                                other.hp, other.shield = (
                                    res.hp_after,
                                    res.shield_after,
                                )
                                if other.is_tower:
                                    self.damage_to_towers[
                                        target.side.value
                                    ] += res.effective_damage
                                else:
                                    self.damage_to_units[
                                        target.side.value
                                    ] += res.effective_damage
                                if res.killed and other.alive:
                                    other.alive = False
                                    if not other.is_tower:
                                        self.kills[target.side.value] += 1
                    self._apply_death_spawns(target)

    def _apply_death_spawns(self, entity: _Entity) -> None:
        if entity.death_spawns_applied or not entity.death_spawns:
            return
        entity.death_spawns_applied = True
        for unit_key, count in entity.death_spawns:
            self._spawn_units(
                side=entity.side,
                card_key=entity.card_key,
                unit_key=unit_key,
                point=(entity.x, entity.y),
                level=entity.level,
                count=count,
            )

    def _activate_king_for_side(self, side: Side) -> None:
        for entity in self.entities:
            if (
                entity.is_tower
                and entity.side is side
                and entity.tower_name is not None
                and _tower_kind(entity.tower_name) == "king"
                and entity.alive
            ):
                entity.active = True

    def _targets(self, entity: _Entity) -> _Entity | None:
        if not entity.can_attack:
            return None
        current = next(
            (e for e in self.entities if e.id == entity.target_id), None
        )
        if current is not None and self._valid_target(entity, current):
            return current
        best: _Entity | None = None
        best_distance = float("inf")
        for candidate in self.entities:
            if not self._valid_target(entity, candidate):
                continue
            distance = mechanics.distance_between(
                (entity.x, entity.y), (candidate.x, candidate.y)
            )
            if distance < best_distance - 1e-9:
                best = candidate
                best_distance = distance
        if best is not None:
            if best.id != entity.target_id:
                entity.target_id = best.id
                entity.attack_ready_at = max(
                    entity.attack_ready_at,
                    self.current_time + entity.first_hit,
                )
        else:
            entity.target_id = None
        return best

    def _valid_target(self, attacker: _Entity, target: _Entity) -> bool:
        if not target.alive or target.side is attacker.side:
            return False
        if target.deploy_remaining > 1e-9:
            return False
        if target.is_tower and not target.active:
            return False
        return attacker.can_target(target)

    def _move_towards(
        self,
        entity: _Entity,
        target: _Entity,
        dt: float,
        reach: float,
    ) -> None:
        if entity.speed_tps is None or entity.speed_tps <= 0:
            return
        distance = mechanics.distance_between(
            (entity.x, entity.y), (target.x, target.y)
        )
        gap = distance - reach
        if gap <= 0:
            return
        step = min(entity.speed_tps * dt, gap + 0.01)
        if step <= 0:
            return
        path = self.arena.path(
            (entity.x, entity.y), (target.x, target.y), flying=entity.flying
        )
        point = self.arena.advance_along_path((entity.x, entity.y), path, step)
        entity.x, entity.y = point

    def _tick(self, t: float, dt: float) -> None:
        self.current_time = t
        # Apply delayed unit spawns scheduled at or before this tick.
        while self._pending_spawns and self._pending_spawns[0][0] <= t + 1e-9:
            _, _, request = self._pending_spawns.pop(0)
            self._spawn_request(request)
        # Apply spells scheduled at or before this tick.
        while (
            self._spell_index < len(self.spells)
            and self.spells[self._spell_index][0] <= t + 1e-9
        ):
            _, cast = self.spells[self._spell_index]
            self._spell_index += 1
            self._apply_spell(cast)

        # Expire timed buildings.
        expired: list[_Entity] = []
        for entity in self.entities:
            if (
                entity.alive
                and entity.lifetime_remaining is not None
                and entity.lifetime_remaining > 0
            ):
                entity.lifetime_remaining -= dt
                if entity.lifetime_remaining <= 1e-9:
                    expired.append(entity)
        for entity in expired:
            entity.alive = False
            self.events.append(
                SimEvent(
                    time=t,
                    kind="expired",
                    side=entity.side.value,
                    target_id=entity.id,
                    detail=f"{entity.card_key}/{entity.unit_key}",
                )
            )
            self._apply_death_spawns(entity)

        # Decide and register actions from the start-of-tick snapshot.
        actions: list[tuple[_Entity, _Entity]] = []
        for entity in self.entities:
            if not entity.alive:
                continue
            if entity.is_tower and not entity.active:
                continue
            if entity.deploy_remaining > 1e-9:
                continue
            target = self._targets(entity)
            if target is None:
                continue
            reach = mechanics.effective_reach(
                entity.attack_range or 0.0, entity.radius, target.radius
            )
            distance = mechanics.distance_between(
                (entity.x, entity.y), (target.x, target.y)
            )
            if distance <= reach + 1e-9:
                if entity.can_attack and entity.attack_ready_at <= t + 1e-9:
                    actions.append((entity, target))
                    assert entity.hit_speed is not None
                    entity.attack_ready_at = t + entity.hit_speed
            else:
                self._move_towards(entity, target, dt, reach)

        # All attacks this tick resolve simultaneously against shared HP.
        packets: list[tuple[_Entity | None, _Entity, float, Side]] = []
        for attacker, target in actions:
            if attacker.damage is None:
                continue
            splash = attacker.area_radius
            if splash > 0:
                packets.extend(
                    (attacker, other, attacker.damage, attacker.side)
                    for other in self.entities
                    if (
                        other.alive
                        and other.side is not attacker.side
                        and other.deploy_remaining <= 1e-9
                        and (not other.is_tower or other.active)
                        and mechanics.distance_between(
                            (target.x, target.y), (other.x, other.y)
                        )
                        <= splash + other.radius
                    )
                )
            else:
                packets.append(
                    (attacker, target, attacker.damage, attacker.side)
                )
            self.events.append(
                SimEvent(
                    time=t,
                    kind="attack",
                    side=attacker.side.value,
                    source_id=attacker.id,
                    target_id=target.id,
                    amount=attacker.damage,
                )
            )
        if packets:
            self._apply_packets(packets, t)
        # Single-use spirits explode on their first attack and are removed
        # afterwards. The attack above has already landed; a spirit killed by
        # a simultaneous counter-attack is not removed a second time.
        for attacker, _target in actions:
            if attacker.one_shot and attacker.alive:
                attacker.alive = False
                self.events.append(
                    SimEvent(
                        time=t,
                        kind="death",
                        side=attacker.side.value,
                        target_id=attacker.id,
                        detail=f"{attacker.card_key}/{attacker.unit_key} one_shot_consumed",
                    )
                )
                self._apply_death_spawns(attacker)
        # Deployment counts the tick interval that just finished, so a unit
        # with a one-second deploy becomes active at exactly t=1.0.
        for entity in self.entities:
            if entity.alive and entity.deploy_remaining > 1e-9:
                entity.deploy_remaining = max(
                    0.0, entity.deploy_remaining - dt
                )

    def _has_active_field_units(self) -> bool:
        return any(
            entity.alive and not entity.is_tower for entity in self.entities
        )

    def _spawn_request(self, request: SpawnRequest) -> list[_Entity]:
        return self._spawn_units(
            side=request.side,
            card_key=request.card_key,
            unit_key=request.unit_key,
            point=request.point,
            level=request.level,
            count=request.count,
            hp_override=request.hp,
            shield_override=request.shield_hp,
            already_deployed=request.already_deployed,
        )

    def run(self) -> SimulationResult:
        self.current_time = 0.0
        for requests in (self.scenario.allies, self.scenario.enemies):
            for request in requests:
                if request.delay > 0:
                    self._pending_spawns.append(
                        (request.delay, self._spawn_order, request)
                    )
                    self._spawn_order += 1
                else:
                    self._spawn_request(request)
        self._pending_spawns.sort(key=lambda item: (item[0], item[1]))
        for setup in self.scenario.towers:
            self._spawn_tower(setup)
        # A side whose princess tower is already destroyed has an active king.
        sides_with_setup = {_tower_side(s.name) for s in self.scenario.towers}
        for side in sides_with_setup:
            has_princess_setup = any(
                _tower_side(s.name) is side
                and _tower_kind(s.name) == "princess"
                for s in self.scenario.towers
            )
            if not has_princess_setup:
                continue
            alive_princess = any(
                e.alive
                and e.is_tower
                and e.side is side
                and _tower_kind(e.tower_name or "") == "princess"
                for e in self.entities
            )
            if not alive_princess:
                self._activate_king_for_side(side)

        dt = self.scenario.dt
        if dt <= 0:
            raise ValueError("scenario dt must be positive")
        duration = max(0.0, self.scenario.duration)
        steps = round(duration / dt)
        self.current_time = 0.0
        ticks = 0
        for index in range(steps + 1):
            t = round(index * dt, 9)
            self._tick(t, dt)
            ticks += 1
            # Nothing can change tower health once all field units and
            # spells are gone; stop early without inventing more events.
            if (
                index > 0
                and not self._has_active_field_units()
                and self._spell_index >= len(self.spells)
                and not self._pending_spawns
                and not self._pending_death_spawns()
                and not any(e.alive for e in self.entities if not e.is_tower)
            ):
                break
        # Force any spells or spawns with a delay beyond the horizon to be
        # reported instead of silently disappearing.
        if self._spell_index < len(self.spells):
            self.note(
                "some spells were scheduled after the simulation horizon"
            )
        if self._pending_spawns:
            self.note(
                "some unit spawns were scheduled after the simulation horizon"
            )

        snapshots = tuple(entity.snapshot() for entity in self.entities)
        tower_after = {
            name: next(
                (
                    max(0.0, e.hp)
                    for e in self.entities
                    if e.tower_name == name
                ),
                0.0,
            )
            for name in self.tower_hp_before
        }
        for setup in self.scenario.towers:
            if setup.name not in self.tower_hp_before:
                self.tower_hp_before[setup.name] = 0.0
                tower_after[setup.name] = 0.0
        status = "completed_incomplete" if self.reasons else "completed"
        return SimulationResult(
            status=status,
            duration=min(duration, (ticks - 1) * dt),
            ticks=ticks,
            snapshots=snapshots,
            tower_hp_before=dict(self.tower_hp_before),
            tower_hp_after=tower_after,
            damage_to_towers=dict(self.damage_to_towers),
            damage_to_units=dict(self.damage_to_units),
            kills=dict(self.kills),
            towers_destroyed=dict(self.towers_destroyed),
            spell_damage=dict(self.spell_damage),
            events=tuple(self.events),
            incomplete_reasons=tuple(self.reasons),
        )

    def _pending_death_spawns(self) -> bool:
        return any(
            entity.alive
            and entity.lifetime_remaining is not None
            and entity.lifetime_remaining > 0
            and not entity.is_tower
            for entity in self.entities
        )

    current_time: float = 0.0

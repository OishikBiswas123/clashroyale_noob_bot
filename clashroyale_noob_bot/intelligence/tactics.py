"""Tactical situation recognition and geometry-aware placement generation.

The calculation engine can simulate a play, but it only sees the handful of
placement tiles it is given. This module reads the detected battle state
with the catalog's unit statistics and describes what is actually happening:
which enemy units threaten which tower, which units are grouped into a push
around a tank or building-targeting win condition, which enemy supports sit
behind that anchor, and where enemy units cluster tightly enough for a spell.

It then proposes placement geometry derived from those facts -- building
pull tiles, intercept positions outside enemy reach, and spell cluster
centres. Proposals are still passed through the deterministic simulator and
strategic scorer; nothing here is a hard-coded counter table or an automatic
play. Every threshold used to recognise a role or a push is explicit in
:class:`TacticalSettings`, and missing catalog statistics produce a note
instead of an invented value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from clashroyale_noob_bot.intelligence import mechanics
from clashroyale_noob_bot.intelligence.arena import (
    HEIGHT,
    TOWER_CENTRES,
    TOWER_RADIUS,
    WIDTH,
    Arena,
    PlacementCandidate,
    Point,
    all_tiles,
    default_arena,
    tile_centre,
)
from clashroyale_noob_bot.intelligence.catalog import (
    CardInfo,
    Catalog,
    CatalogError,
    SpellStats,
    UnitStats,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from clashroyale_noob_bot.game.state import State

# Tactical classification is a set of explicit, tunable heuristics, not game
# data. They are reported with every tactical assessment so a decision can
# be read without guessing what "tank" or "support" meant.
DEFAULT_TANK_HITPOINTS = 1500.0
DEFAULT_RANGED_MIN_RANGE = 3.0
DEFAULT_PUSH_GROUP_DISTANCE = 4.5
DEFAULT_SUPPORT_RADIUS = 5.5
DEFAULT_THREAT_HORIZON = 6.0
DEFAULT_SPELL_CLUSTER_RADIUS = 2.5
DEFAULT_MIN_SPELL_CLUSTER = 2
DEFAULT_MAX_PLACEMENTS = 4
DEFAULT_MAX_CLUSTERS = 3
DEFAULT_TANK_BEHIND_KING = True
DEFAULT_TANK_BEHIND_KING_TILES = ((8, 0), (9, 0))
DEFAULT_SUPPORT_BEHIND_TANK_OFFSET = (2, 0)
DEFAULT_SUPPORT_BEHIND_TANK_MAX_DISTANCE = 3.0


@dataclass(frozen=True)
class TacticalSettings:
    """Explicit thresholds for tactical recognition and placement search."""

    tank_hitpoints: float = DEFAULT_TANK_HITPOINTS
    ranged_min_range: float = DEFAULT_RANGED_MIN_RANGE
    push_group_distance: float = DEFAULT_PUSH_GROUP_DISTANCE
    support_radius: float = DEFAULT_SUPPORT_RADIUS
    threat_horizon: float = DEFAULT_THREAT_HORIZON
    spell_cluster_radius: float = DEFAULT_SPELL_CLUSTER_RADIUS
    min_spell_cluster: int = DEFAULT_MIN_SPELL_CLUSTER
    max_placements: int = DEFAULT_MAX_PLACEMENTS
    max_clusters: int = DEFAULT_MAX_CLUSTERS
    tank_behind_king: bool = DEFAULT_TANK_BEHIND_KING
    tank_behind_king_tiles: tuple[tuple[int, int], ...] = (
        DEFAULT_TANK_BEHIND_KING_TILES
    )
    support_behind_tank_offset: tuple[int, int] = (
        DEFAULT_SUPPORT_BEHIND_TANK_OFFSET
    )
    support_behind_tank_max_distance: float = (
        DEFAULT_SUPPORT_BEHIND_TANK_MAX_DISTANCE
    )

    def __post_init__(self) -> None:
        for name in (
            "tank_hitpoints",
            "ranged_min_range",
            "push_group_distance",
            "support_radius",
            "threat_horizon",
            "spell_cluster_radius",
            "support_behind_tank_max_distance",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    f"Tactical setting {name} must be finite and positive"
                )
        if self.min_spell_cluster < 1:
            raise ValueError("min_spell_cluster must be >= 1")
        if self.max_placements < 1:
            raise ValueError("max_placements must be >= 1")
        if self.max_clusters < 1:
            raise ValueError("max_clusters must be >= 1")
        if not isinstance(self.tank_behind_king, bool):
            raise ValueError("tank_behind_king must be true or false")
        if not isinstance(self.tank_behind_king_tiles, (list, tuple)):
            raise ValueError(
                "tank_behind_king_tiles must be a list of [x, y] pairs"
            )
        for tile in self.tank_behind_king_tiles:
            if not isinstance(tile, (list, tuple)) or len(tile) != 2:
                raise ValueError("Each tank_behind_king_tile must be [x, y]")
        if (
            not isinstance(self.support_behind_tank_offset, (list, tuple))
            or len(self.support_behind_tank_offset) != 2
        ):
            raise ValueError("support_behind_tank_offset must be [x, y]")

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> TacticalSettings:
        def number(name: str, default: float) -> float:
            raw = values.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Tactical setting {name} must be a number")
            return float(raw)

        def integer(name: str, default: int) -> int:
            raw = values.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Tactical setting {name} must be a number")
            if int(raw) != raw:
                raise ValueError(f"Tactical setting {name} must be an integer")
            return int(raw)

        def tile_list(
            name: str, default: tuple[tuple[int, int], ...]
        ) -> tuple[tuple[int, int], ...]:
            raw = values.get(name, default)
            if raw is None:
                return default
            if not isinstance(raw, (list, tuple)):
                raise ValueError(f"Tactical setting {name} must be a list")
            result = []
            for item in raw:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError(f"Each item in {name} must be [x, y]")
                result.append((int(item[0]), int(item[1])))
            return tuple(result)

        def offset_pair(
            name: str, default: tuple[int, int]
        ) -> tuple[int, int]:
            raw = values.get(name, default)
            if not isinstance(raw, (list, tuple)) or len(raw) != 2:
                raise ValueError(f"Tactical setting {name} must be [x, y]")
            return (int(raw[0]), int(raw[1]))

        return cls(
            tank_hitpoints=number("tank_hitpoints", DEFAULT_TANK_HITPOINTS),
            ranged_min_range=number(
                "ranged_min_range", DEFAULT_RANGED_MIN_RANGE
            ),
            push_group_distance=number(
                "push_group_distance", DEFAULT_PUSH_GROUP_DISTANCE
            ),
            support_radius=number("support_radius", DEFAULT_SUPPORT_RADIUS),
            threat_horizon=number("threat_horizon", DEFAULT_THREAT_HORIZON),
            spell_cluster_radius=number(
                "spell_cluster_radius", DEFAULT_SPELL_CLUSTER_RADIUS
            ),
            min_spell_cluster=integer(
                "min_spell_cluster", DEFAULT_MIN_SPELL_CLUSTER
            ),
            max_placements=integer("max_placements", DEFAULT_MAX_PLACEMENTS),
            max_clusters=integer("max_clusters", DEFAULT_MAX_CLUSTERS),
            tank_behind_king=values.get(
                "tank_behind_king", DEFAULT_TANK_BEHIND_KING
            ),
            tank_behind_king_tiles=tile_list(
                "tank_behind_king_tiles", DEFAULT_TANK_BEHIND_KING_TILES
            ),
            support_behind_tank_offset=offset_pair(
                "support_behind_tank_offset",
                DEFAULT_SUPPORT_BEHIND_TANK_OFFSET,
            ),
            support_behind_tank_max_distance=number(
                "support_behind_tank_max_distance",
                DEFAULT_SUPPORT_BEHIND_TANK_MAX_DISTANCE,
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "tank_hitpoints": self.tank_hitpoints,
            "ranged_min_range": self.ranged_min_range,
            "push_group_distance": self.push_group_distance,
            "support_radius": self.support_radius,
            "threat_horizon": self.threat_horizon,
            "spell_cluster_radius": self.spell_cluster_radius,
            "min_spell_cluster": self.min_spell_cluster,
            "max_placements": self.max_placements,
            "max_clusters": self.max_clusters,
            "tank_behind_king": self.tank_behind_king,
            "tank_behind_king_tiles": [
                [x, y] for x, y in self.tank_behind_king_tiles
            ],
            "support_behind_tank_offset": list(
                self.support_behind_tank_offset
            ),
            "support_behind_tank_max_distance": self.support_behind_tank_max_distance,
        }


@dataclass(frozen=True)
class EnemyThreat:
    """One observed enemy unit with its role tags and tower pressure."""

    index: int
    card_key: str
    unit_key: str
    name: str
    tile_x: int
    tile_y: int
    point: Point
    hitpoints: float
    collision_radius: float | None
    dps: float | None
    speed_tiles_per_second: float | None
    attack_range: float | None
    roles: tuple[str, ...]
    target_tower: str
    lane: str
    path_length_to_tower: float
    eta_to_tower: float | None
    estimated_tower_damage: float | None
    missing_fields: tuple[str, ...]
    one_shot: bool = False
    single_hit_damage: float | None = None

    @property
    def is_tank(self) -> bool:
        return "tank" in self.roles

    @property
    def targets_only_buildings(self) -> bool:
        return "building_targeter" in self.roles

    @property
    def flying(self) -> bool:
        return "flying" in self.roles

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "card_key": self.card_key,
            "unit_key": self.unit_key,
            "name": self.name,
            "tile": [self.tile_x, self.tile_y],
            "roles": list(self.roles),
            "hitpoints": self.hitpoints,
            "collision_radius": self.collision_radius,
            "dps": None if self.dps is None else round(self.dps, 3),
            "speed_tiles_per_second": (
                None
                if self.speed_tiles_per_second is None
                else round(self.speed_tiles_per_second, 3)
            ),
            "attack_range": self.attack_range,
            "target_tower": self.target_tower,
            "lane": self.lane,
            "path_length_to_tower": round(self.path_length_to_tower, 3),
            "eta_to_tower": (
                None
                if self.eta_to_tower is None
                else round(self.eta_to_tower, 3)
            ),
            "estimated_tower_damage": (
                None
                if self.estimated_tower_damage is None
                else round(self.estimated_tower_damage, 3)
            ),
            "one_shot": self.one_shot,
            "single_hit_damage": self.single_hit_damage,
            "missing_fields": list(self.missing_fields),
        }


@dataclass(frozen=True)
class PushThreat:
    """A group of enemy units recognised as moving together."""

    anchor_index: int
    anchor_card_key: str
    anchor_tile_x: int
    anchor_tile_y: int
    anchor_point: Point
    target_tower: str
    lane: str
    member_indices: tuple[int, ...]
    support_indices: tuple[int, ...]
    total_hitpoints: float
    total_dps: float
    estimated_tower_damage: float | None
    earliest_eta: float | None

    @property
    def has_support(self) -> bool:
        return bool(self.support_indices)

    @property
    def label(self) -> str:
        return (
            "tank_with_support"
            if self.has_support and self.anchor_card_key
            else "push_with_support"
            if self.has_support
            else "tank_push"
        )

    def to_dict(self, threats: Mapping[int, EnemyThreat]) -> dict[str, object]:
        return {
            "label": self.label,
            "anchor_card_key": self.anchor_card_key,
            "anchor_tile": [self.anchor_tile_x, self.anchor_tile_y],
            "target_tower": self.target_tower,
            "lane": self.lane,
            "member_cards": [
                threats[index].card_key
                for index in self.member_indices
                if index in threats
            ],
            "support_cards": [
                threats[index].card_key
                for index in self.support_indices
                if index in threats
            ],
            "total_hitpoints": round(self.total_hitpoints, 3),
            "total_dps": round(self.total_dps, 3),
            "estimated_tower_damage": (
                None
                if self.estimated_tower_damage is None
                else round(self.estimated_tower_damage, 3)
            ),
            "earliest_eta": (
                None
                if self.earliest_eta is None
                else round(self.earliest_eta, 3)
            ),
        }


@dataclass(frozen=True)
class SpellCluster:
    """Enemy units inside one spell radius around a candidate centre."""

    tile_x: int
    tile_y: int
    point: Point
    radius: float
    member_indices: tuple[int, ...]
    total_hitpoints: float
    total_estimated_tower_damage: float

    @property
    def count(self) -> int:
        return len(self.member_indices)

    def to_dict(self, threats: Mapping[int, EnemyThreat]) -> dict[str, object]:
        return {
            "tile": [self.tile_x, self.tile_y],
            "radius": self.radius,
            "count": self.count,
            "member_cards": [
                threats[index].card_key
                for index in self.member_indices
                if index in threats
            ],
            "total_hitpoints": round(self.total_hitpoints, 3),
            "total_estimated_tower_damage": round(
                self.total_estimated_tower_damage, 3
            ),
        }


@dataclass(frozen=True)
class TacticalAssessment:
    """What the recogniser saw, with explicit assumptions and gaps."""

    situation: str
    threats: tuple[EnemyThreat, ...]
    pushes: tuple[PushThreat, ...]
    clusters: tuple[SpellCluster, ...]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    settings: dict[str, object] = field(default_factory=dict)

    def threat_map(self) -> dict[int, EnemyThreat]:
        return {threat.index: threat for threat in self.threats}

    def to_dict(self) -> dict[str, object]:
        threats = self.threat_map()
        return {
            "situation": self.situation,
            "threats": [threat.to_dict() for threat in self.threats],
            "pushes": [push.to_dict(threats) for push in self.pushes],
            "spell_clusters": [
                cluster.to_dict(threats) for cluster in self.clusters
            ],
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "settings": self.settings,
        }


def _roles(stats: UnitStats, settings: TacticalSettings) -> tuple[str, ...]:
    roles: list[str] = []
    if stats.building:
        roles.append("building")
    if stats.flying:
        roles.append("flying")
    if stats.targets_only_buildings:
        roles.append("building_targeter")
    if (
        not stats.building
        and (stats.hitpoints or 0.0) >= settings.tank_hitpoints
    ):
        roles.append("tank")
    if (
        stats.attacks
        and stats.range is not None
        and stats.range >= settings.ranged_min_range
    ):
        roles.append("ranged")
    if not roles:
        roles.append("unit")
    return tuple(roles)


def _ally_tower_for_lane(state: State, tile_x: int) -> str:
    side = "left" if tile_x < WIDTH / 2 else "right"
    name = f"{side}_ally_princess"
    tower = getattr(state.towers, name)
    if tower.hp == 0:
        return "ally_king"
    return name


def _tower_kind(name: str) -> str:
    return "king" if "king" in name else "princess"


def _estimated_tower_damage(
    state: State,
    *,
    stats: UnitStats,
    target_tower: str,
    eta: float | None,
    horizon: float,
) -> float | None:
    if eta is None:
        return None
    if not stats.damage or not stats.hit_speed or stats.hit_speed <= 0:
        return 0.0
    window = horizon - eta
    first_hit = stats.first_hit if stats.first_hit is not None else 0.0
    if window < first_hit - 1e-9:
        return 0.0
    if stats.one_shot:
        # A single-use spirit (or similar one-shot unit) attacks exactly
        # once and is then removed; repeated hits over the window would
        # overstate its tower pressure.
        raw = float(stats.damage)
    else:
        hits = math.floor((window - first_hit) / stats.hit_speed + 1e-9)
        hits += 1
        raw = hits * stats.damage
    tower = getattr(state.towers, target_tower)
    if math.isfinite(tower.hp):
        return min(raw, max(0.0, float(tower.hp)))
    return raw


def _build_threat(
    state: State,
    *,
    catalog: Catalog,
    settings: TacticalSettings,
    opponent_level: int,
    arena: Arena,
    index: int,
    tile_x: int,
    tile_y: int,
    unit_key: str,
    limitations: list[str],
) -> EnemyThreat | None:
    try:
        stats = catalog.detected_unit_stats(unit_key, opponent_level)
    except CatalogError as error:
        limitations.append(
            f"Enemy detection {unit_key!r} could not be resolved ({error}); "
            "omitted from tactical recognition."
        )
        return None
    point = tile_centre(tile_x, tile_y)
    target_tower = _ally_tower_for_lane(state, tile_x)
    tower_centre = TOWER_CENTRES[target_tower]
    kind = _tower_kind(target_tower)
    path_length = arena.path_length(
        point, tower_centre, flying=bool(stats.flying)
    )
    speed = mechanics.speed_tiles_per_second(stats.speed)
    attack_range = stats.range if stats.attacks else None
    reach = mechanics.effective_reach(
        attack_range or 0.0,
        stats.collision_radius or 0.0,
        TOWER_RADIUS[kind],
    )
    eta: float | None = None
    if speed is not None and speed > 0:
        eta = max(0.0, path_length - reach) / speed
    estimated_damage = _estimated_tower_damage(
        state,
        stats=stats,
        target_tower=target_tower,
        eta=eta,
        horizon=settings.threat_horizon,
    )
    roles = _roles(stats, settings)
    if not stats.building and (stats.speed is None or speed is None):
        limitations.append(
            f"{stats.card_key}/{stats.unit_key}: movement speed unknown; "
            "time to reach a tower was not estimated."
        )
    if (
        stats.first_hit is None
        and stats.damage is not None
        and stats.damage > 0
        and stats.hit_speed
    ):
        limitations.append(
            f"{stats.card_key}/{stats.unit_key}: first-hit delay unknown; "
            "treated as zero for the tower-damage estimate (conservative)."
        )
    return EnemyThreat(
        index=index,
        card_key=stats.card_key,
        unit_key=stats.unit_key,
        name=stats.name,
        tile_x=tile_x,
        tile_y=tile_y,
        point=point,
        hitpoints=float(stats.hitpoints or 0.0),
        collision_radius=stats.collision_radius,
        dps=stats.dps,
        speed_tiles_per_second=speed,
        attack_range=attack_range,
        roles=roles,
        target_tower=target_tower,
        lane="left" if tile_x < WIDTH / 2 else "right",
        path_length_to_tower=path_length,
        eta_to_tower=eta,
        estimated_tower_damage=estimated_damage,
        missing_fields=stats.missing_fields,
        one_shot=stats.one_shot,
        single_hit_damage=(
            float(stats.damage)
            if stats.one_shot and stats.damage is not None
            else None
        ),
    )


def _distance(a: Point, b: Point) -> float:
    return mechanics.distance_between(a, b)


def _build_pushes(
    threats: Sequence[EnemyThreat], settings: TacticalSettings
) -> list[PushThreat]:
    anchors = [
        threat
        for threat in threats
        if threat.is_tank or threat.targets_only_buildings
    ]
    anchors.sort(
        key=lambda threat: (
            -(threat.estimated_tower_damage or 0.0),
            threat.eta_to_tower
            if threat.eta_to_tower is not None
            else float("inf"),
            threat.index,
        )
    )
    claimed: set[int] = set()
    pushes: list[PushThreat] = []
    for anchor in anchors:
        if anchor.index in claimed:
            continue
        members = [
            threat
            for threat in threats
            if threat.index == anchor.index
            or _distance(anchor.point, threat.point)
            <= settings.push_group_distance
        ]
        members.sort(key=lambda threat: threat.index)
        member_indices = tuple(threat.index for threat in members)
        claimed.update(member_indices)
        support = [
            threat
            for threat in members
            if threat.index != anchor.index
            and _distance(anchor.point, threat.point)
            <= settings.support_radius
        ]
        damages = [
            threat.estimated_tower_damage
            for threat in members
            if threat.estimated_tower_damage is not None
        ]
        etas = [
            threat.eta_to_tower
            for threat in members
            if threat.eta_to_tower is not None
        ]
        pushes.append(
            PushThreat(
                anchor_index=anchor.index,
                anchor_card_key=anchor.card_key,
                anchor_tile_x=anchor.tile_x,
                anchor_tile_y=anchor.tile_y,
                anchor_point=anchor.point,
                target_tower=anchor.target_tower,
                lane=anchor.lane,
                member_indices=member_indices,
                support_indices=tuple(threat.index for threat in support),
                total_hitpoints=sum(threat.hitpoints for threat in members),
                total_dps=sum(threat.dps or 0.0 for threat in members),
                estimated_tower_damage=(sum(damages) if damages else None),
                earliest_eta=min(etas) if etas else None,
            )
        )
    return pushes


def _nearest_tile(point: Point) -> tuple[int, int]:
    x = min(int(WIDTH) - 1, max(0, math.floor(point[0])))
    y = min(int(HEIGHT) - 1, max(0, math.floor(point[1])))
    return x, y


def _find_spell_clusters(
    threats: Sequence[EnemyThreat],
    *,
    radius: float,
    min_size: int,
    max_clusters: int,
    legal_tiles: Sequence[tuple[int, int]] | None = None,
) -> list[SpellCluster]:
    if radius <= 0 or not threats:
        return []
    # Candidate centres are real placement tiles (the arena's all-tile set
    # excludes the river and tower footprints). This way a cluster describes
    # exactly where a spell aimed at that tile would land, and the strategy
    # pass never has to discard a proposal as illegal after the fact.
    tiles = (
        list(dict.fromkeys(legal_tiles))
        if legal_tiles is not None
        else all_tiles()
    )

    assigned: set[int] = set()
    clusters: list[SpellCluster] = []
    while len(clusters) < max_clusters:
        best: (
            tuple[tuple[float, ...], tuple[int, int], Point, list[EnemyThreat]]
            | None
        ) = None
        for tile in tiles:
            point = tile_centre(*tile)
            covered = [
                threat
                for threat in threats
                if threat.index not in assigned
                and _distance(point, threat.point) <= radius + 1e-9
            ]
            if len(covered) < min_size:
                continue
            hitpoints = sum(threat.hitpoints for threat in covered)
            damage = sum(
                threat.estimated_tower_damage or 0.0 for threat in covered
            )
            key = (
                float(len(covered)),
                damage,
                hitpoints,
                -abs(point[0] - WIDTH / 2),
                -point[1],
                -point[0],
            )
            if best is None or key > best[0]:
                best = (key, tile, point, covered)
        if best is None:
            break
        _, tile, point, covered = best
        member_indices = tuple(sorted(threat.index for threat in covered))
        assigned.update(member_indices)
        clusters.append(
            SpellCluster(
                tile_x=tile[0],
                tile_y=tile[1],
                point=point,
                radius=radius,
                member_indices=member_indices,
                total_hitpoints=sum(threat.hitpoints for threat in covered),
                total_estimated_tower_damage=sum(
                    threat.estimated_tower_damage or 0.0 for threat in covered
                ),
            )
        )
    return clusters


def assess_tactics(
    state: State,
    *,
    catalog: Catalog,
    settings: TacticalSettings | None = None,
    opponent_level: int = 11,
    arena: Arena | None = None,
) -> TacticalAssessment:
    """Recognise enemy threats, pushes and spell clusters from the state."""
    tactical = settings or TacticalSettings()
    arena = arena or default_arena()
    assumptions: list[str] = [
        "Enemy detections are treated as already-deployed single entities at their tile centres.",
        "Time-to-tower uses the shortest legal arena path and assumes no defenders or further opponent plays.",
        (
            "Tactical role tags come from catalog statistics and explicit thresholds: "
            f"tank HP >= {tactical.tank_hitpoints:g}, ranged range >= {tactical.ranged_min_range:g}, "
            f"push grouping <= {tactical.push_group_distance:g} tiles, support radius <= {tactical.support_radius:g} tiles."
        ),
        f"Estimated tower damage covers the next {tactical.threat_horizon:g}s assuming an uninterrupted attack.",
    ]
    limitations: list[str] = []
    threats: list[EnemyThreat] = []
    for index, detection in enumerate(state.enemies):
        threat = _build_threat(
            state,
            catalog=catalog,
            settings=tactical,
            opponent_level=opponent_level,
            arena=arena,
            index=index,
            tile_x=detection.position.tile_x,
            tile_y=detection.position.tile_y,
            unit_key=detection.unit.name,
            limitations=limitations,
        )
        if threat is not None:
            threats.append(threat)
    if not threats and state.enemies:
        limitations.append(
            "No enemy detections could be resolved into known units; no tactical situation was recognised."
        )
    pushes = _build_pushes(threats, tactical)
    clusters = _find_spell_clusters(
        threats,
        radius=tactical.spell_cluster_radius,
        min_size=tactical.min_spell_cluster,
        max_clusters=tactical.max_clusters,
    )
    if pushes:
        situation = (
            "tank_push_with_support"
            if any(push.has_support for push in pushes)
            else "tank_push"
        )
    elif threats:
        situation = "enemy_pressure"
    else:
        situation = "neutral"
    if threats and all(threat.eta_to_tower is None for threat in threats):
        limitations.append(
            "No enemy movement speed was known; tower arrival times remain unestimated."
        )
    return TacticalAssessment(
        situation=situation,
        threats=tuple(threats),
        pushes=tuple(pushes),
        clusters=tuple(clusters),
        assumptions=tuple(assumptions),
        limitations=tuple(dict.fromkeys(limitations)),
        settings=tactical.to_dict(),
    )


def _legal_near(
    point: Point,
    legal: set[tuple[int, int]],
    *,
    radius: int = 0,
) -> list[tuple[int, int]]:
    cx, cy = _nearest_tile(point)
    tiles: list[tuple[int, int]] = []
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            tile = (cx + dx, cy + dy)
            if tile in legal:
                tiles.append(tile)
    return sorted(set(tiles))


def _pull_candidates(
    assessment: TacticalAssessment,
    *,
    legal: set[tuple[int, int]],
    settings: TacticalSettings,
) -> list[PlacementCandidate]:
    if not assessment.pushes:
        return []
    threats = assessment.threat_map()
    ranked: list[tuple[float, str, int, int]] = []
    for push in assessment.pushes:
        anchor = threats.get(push.anchor_index)
        if anchor is None or not anchor.targets_only_buildings:
            # Only building-targeting attackers can be redirected by a
            # building; other tanks and melee units are handled by
            # interception placements instead.
            continue
        tower_point = TOWER_CENTRES[anchor.target_tower]
        supports = [
            threats[index]
            for index in push.support_indices
            if index in threats
        ]
        support_points = [threat.point for threat in supports]
        seen: set[tuple[int, int]] = set()
        for radius in (3.0, 4.0, 5.0, 6.0):
            for step in range(24):
                angle = 2.0 * math.pi * step / 24.0
                ring_x = anchor.point[0] + radius * math.cos(angle)
                ring_y = anchor.point[1] + radius * math.sin(angle)
                for tile in _legal_near((ring_x, ring_y), legal, radius=0):
                    if tile in seen:
                        continue
                    seen.add(tile)
                    point = tile_centre(*tile)
                    d_anchor = _distance(point, anchor.point)
                    d_tower = _distance(point, tower_point)
                    # A building only pulls a building-targeting attacker
                    # when it is closer to the attacker than the tower the
                    # attacker is currently heading for.
                    if d_anchor >= d_tower:
                        continue
                    # Place toward our side (smaller y), never behind the
                    # attacker on the enemy side of the attack path.
                    if point[1] >= anchor.point[1] - 0.25:
                        continue
                    clearance = (
                        min(
                            _distance(point, support)
                            for support in support_points
                        )
                        if support_points
                        else 0.0
                    )
                    centre_pull = (
                        point[0] - anchor.point[0]
                        if anchor.point[0] < WIDTH / 2
                        else anchor.point[0] - point[0]
                    )
                    # Prefer a classical side/centre pull about four tiles
                    # from the attacker, clear of the supporting units and
                    # a few tiles in front of the threatened tower.
                    score = (
                        0.55 * clearance
                        + 0.35 * centre_pull
                        - 0.35 * abs(radius - 4.0)
                        - 0.05 * abs(d_tower - 5.5)
                        - 0.02 * d_anchor
                    )
                    reason = (
                        "tactical_pull_building: redirect "
                        f"{anchor.card_key} away from {anchor.target_tower}"
                    )
                    if supports:
                        reason += " and its support"
                    ranked.append((score, reason, tile[0], tile[1]))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    result: list[PlacementCandidate] = []
    used: set[tuple[int, int]] = set()
    for _score, reason, x, y in ranked:
        if (x, y) in used:
            continue
        used.add((x, y))
        result.append(PlacementCandidate(x, y, tile_centre(x, y), reason))
        if len(result) >= settings.max_placements:
            break
    return result


def _intercept_candidates(
    assessment: TacticalAssessment,
    *,
    own_stats: UnitStats,
    legal: set[tuple[int, int]],
    settings: TacticalSettings,
) -> list[PlacementCandidate]:
    if not assessment.threats:
        return []
    threats = assessment.threat_map()
    can_air = bool(own_stats.attacks_air)
    own_range = (
        own_stats.range
        if own_stats.attacks and own_stats.range is not None
        else 1.0
    )
    own_is_ranged = (
        own_stats.attacks and own_range >= settings.ranged_min_range
    )
    own_radius = own_stats.collision_radius or 0.0

    # Build target list: push anchors and their support units first, then
    # any remaining detected enemy.
    targets: list[tuple[EnemyThreat, str]] = []
    for push in assessment.pushes:
        anchor = threats.get(push.anchor_index)
        if anchor is not None and (can_air or not anchor.flying):
            targets.append((anchor, f"engage {anchor.card_key}"))
        for support_index in push.support_indices:
            support = threats.get(support_index)
            if support is None or (not can_air and support.flying):
                continue
            targets.append(
                (
                    support,
                    f"intercept {support.card_key} supporting {push.anchor_card_key}",
                )
            )
    seen_targets = {threat.index for threat, _ in targets}
    for threat in assessment.threats:
        if threat.index in seen_targets:
            continue
        if not can_air and threat.flying:
            continue
        targets.append((threat, f"engage {threat.card_key}"))

    ranked: list[tuple[float, str, int, int]] = []
    for target, label in targets:
        others = [
            threat
            for threat in assessment.threats
            if threat.index != target.index
        ]
        target_reach = mechanics.effective_reach(
            target.attack_range or 0.0,
            target.collision_radius or 0.5,
            own_radius,
        )
        if own_is_ranged:
            own_reach = mechanics.effective_reach(
                own_range,
                own_radius,
                target.collision_radius or 0.0,
            )
            radii = sorted(
                {
                    max(2.5, own_reach * 0.5),
                    max(3.0, own_reach * 0.75),
                    max(3.5, own_reach * 0.95),
                }
            )
        else:
            own_reach = target_reach
            radii = [1.5, 2.5]
        other_reaches = [
            mechanics.effective_reach(
                other.attack_range or 0.0,
                other.collision_radius or 0.5,
                own_radius,
            )
            for other in others
        ]
        for radius in radii:
            for step in range(24):
                angle = 2.0 * math.pi * step / 24.0
                ring_x = target.point[0] + radius * math.cos(angle)
                ring_y = target.point[1] + radius * math.sin(angle)
                for tile in _legal_near((ring_x, ring_y), legal, radius=0):
                    point = tile_centre(*tile)
                    distance = _distance(point, target.point)
                    if own_is_ranged and distance > own_reach + 0.75:
                        # Too far outside this defender's attack reach to
                        # contribute; the wider ring snap can drift.
                        continue
                    # Prefer our side of the target so the defender meets
                    # the push before it reaches the tower.
                    own_side = target.point[1] - point[1]
                    if own_side < 0.25:
                        continue
                    safe = distance - target_reach
                    # Safety from every other enemy, measured relative to
                    # that enemy's reach. Positive means it cannot hit the
                    # defender where it stands.
                    min_other_safety = (
                        min(
                            _distance(point, other.point) - reach
                            for other, reach in zip(
                                others, other_reaches, strict=True
                            )
                        )
                        if others
                        else 10.0
                    )
                    # Ranged defenders value standing outside enemy reach;
                    # melee defenders value closing the distance while
                    # avoiding other enemies' reach.
                    if own_is_ranged:
                        score = (
                            0.8 * min(safe, 2.0)
                            + 0.9 * max(min_other_safety, -4.0)
                            - 0.08 * abs(distance - own_reach * 0.7)
                            + 0.1 * min(own_side, 3.0)
                        )
                    else:
                        score = (
                            1.0 * max(min_other_safety, -4.0)
                            - 0.45 * abs(distance - 2.0)
                            + 0.1 * min(own_side, 3.0)
                        )
                    reason = f"tactical_intercept_{target.card_key}: {label}"
                    if target.flying:
                        reason += " (air)"
                    ranked.append((score, reason, tile[0], tile[1]))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    max_placements = settings.max_placements
    selected: list[tuple[int, float, str, int, int]] = []
    used: set[tuple[int, int]] = set()
    for order, (score, reason, x, y) in enumerate(ranked):
        if (x, y) in used:
            continue
        used.add((x, y))
        selected.append((order, score, reason, x, y))
        if len(selected) >= max_placements:
            break
    # Keep at least one placement aimed at a support unit when one exists
    # and there is room for more than a single proposal, without forcing it
    # ahead of a geometrically better intercept.
    support_labels = [
        label for _, label in targets if label.startswith("intercept ")
    ]
    if support_labels and max_placements > 1:
        wanted = f"intercept {support_labels[0][len('intercept ') :]}"
        if not any(wanted in item[2] for item in selected):
            for order, (score, reason, x, y) in enumerate(ranked):
                if wanted not in reason or (x, y) in used:
                    continue
                if len(selected) >= max_placements:
                    _, _, _, dropped_x, dropped_y = selected.pop()
                    used.discard((dropped_x, dropped_y))
                used.add((x, y))
                selected.append((order, score, reason, x, y))
                break
    selected.sort(key=lambda item: item[0])
    return [
        PlacementCandidate(x, y, tile_centre(x, y), reason)
        for _, _, reason, x, y in selected[:max_placements]
    ]


def _kite_candidates(
    assessment: TacticalAssessment,
    *,
    own_stats: UnitStats,
    legal: set[tuple[int, int]],
    settings: TacticalSettings,
) -> list[PlacementCandidate]:
    """Ranged placements that hit a threat while staying out of its reach.

    A kite position is within the defender's attack reach of a target but
    outside the target's attack reach, so the defender lands hits while the
    target must walk in. Only generated for ranged defenders against threats
    whose reach is known, so kiting safety is never guessed.
    """
    if not assessment.threats:
        return []
    can_air = bool(own_stats.attacks_air)
    own_range = (
        own_stats.range
        if own_stats.attacks and own_stats.range is not None
        else None
    )
    if own_range is None or own_range <= 0:
        return []
    if own_range < settings.ranged_min_range:
        return []
    own_radius = own_stats.collision_radius or 0.0

    ranked: list[tuple[float, str, int, int]] = []
    for threat in assessment.threats:
        if not can_air and threat.flying:
            continue
        if threat.attack_range is None or threat.attack_range <= 0:
            # Cannot confirm the enemy's reach; kiting safety would be a guess.
            continue
        target_radius = threat.collision_radius or 0.5
        own_reach = mechanics.effective_reach(
            own_range, own_radius, target_radius
        )
        target_reach = mechanics.effective_reach(
            threat.attack_range, target_radius, own_radius
        )
        if own_reach <= target_reach + 1e-9:
            # Defender cannot out-range the threat; kiting is not viable.
            continue
        # Stand near the edge of our reach, just outside the enemy's reach.
        radius = min(
            own_reach - 1e-6,
            max(own_reach * 0.85, target_reach + 0.6),
        )
        if radius <= 0:
            continue
        threat_point = threat.point
        for step in range(24):
            angle = 2.0 * math.pi * step / 24.0
            ring_x = threat_point[0] + radius * math.cos(angle)
            ring_y = threat_point[1] + radius * math.sin(angle)
            # Our side of the target: smaller y (enemy pushes upward).
            if ring_y >= threat_point[1] - 0.25:
                continue
            for tile in _legal_near((ring_x, ring_y), legal, radius=0):
                point = tile_centre(*tile)
                distance = _distance(point, threat_point)
                if distance > own_reach + 1e-9 or distance <= (
                    target_reach + 1e-9
                ):
                    continue
                others = [
                    t for t in assessment.threats if t.index != threat.index
                ]
                min_safety = 10.0
                for other in others:
                    if not can_air and other.flying:
                        continue
                    other_reach = mechanics.effective_reach(
                        other.attack_range or 0.0,
                        other.collision_radius or 0.5,
                        own_radius,
                    )
                    min_safety = min(
                        min_safety,
                        _distance(point, other.point) - other_reach,
                    )
                score = (
                    0.9 * max(min_safety, -4.0)
                    + 0.6 * (own_reach - distance)
                    + 0.2 * min(threat_point[1] - point[1], 3.0)
                )
                reason = (
                    f"tactical_kite_{threat.card_key}: outshoot {threat.card_key} "
                    "while staying out of its reach"
                )
                ranked.append((score, reason, tile[0], tile[1]))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    selected: list[tuple[int, float, str, int, int]] = []
    used: set[tuple[int, int]] = set()
    for order, (score, reason, x, y) in enumerate(ranked):
        if (x, y) in used:
            continue
        used.add((x, y))
        selected.append((order, score, reason, x, y))
        if len(selected) >= settings.max_placements:
            break
    selected.sort(key=lambda item: item[0])
    return [
        PlacementCandidate(x, y, tile_centre(x, y), reason)
        for _, _, reason, x, y in selected[: settings.max_placements]
    ]


def _protect_support_candidates(
    assessment: TacticalAssessment,
    *,
    own_stats: UnitStats,
    legal: set[tuple[int, int]],
    settings: TacticalSettings,
) -> list[PlacementCandidate]:
    """Interpose the defender between a threatened tower and its nearest threat.

    Body-blocks the push so the tower is shielded while the defender absorbs
    the incoming units. Only placed between the threat and the tower it is
    heading for, on our side of the threat.
    """
    if not assessment.threats:
        return []
    threats_by_tower: dict[str, list[EnemyThreat]] = {}
    for threat in assessment.threats:
        threats_by_tower.setdefault(threat.target_tower, []).append(threat)
    own_radius = own_stats.collision_radius or 0.0

    ranked: list[tuple[float, str, int, int]] = []
    for tower_name, threats in threats_by_tower.items():
        tower_point = TOWER_CENTRES.get(tower_name)
        if tower_point is None:
            continue
        # The most damaging unit toward this tower leads the protect spot.
        lead = max(threats, key=lambda t: t.estimated_tower_damage or 0.0)
        threat_point = lead.point
        direction_x = tower_point[0] - threat_point[0]
        direction_y = tower_point[1] - threat_point[1]
        length = math.hypot(direction_x, direction_y)
        if length <= 1e-9:
            continue
        ux, uy = direction_x / length, direction_y / length
        for distance in (2.0, 3.0, 4.0):
            place_x = threat_point[0] + ux * distance
            place_y = threat_point[1] + uy * distance
            # Remain on our side of the threat (toward the ally baseline).
            if place_y >= threat_point[1] - 0.25:
                continue
            for tile in _legal_near((place_x, place_y), legal, radius=1):
                point = tile_centre(*tile)
                if _distance(point, threat_point) > 5.0:
                    continue
                min_safety = 10.0
                for other in threats:
                    other_reach = mechanics.effective_reach(
                        other.attack_range or 0.0,
                        other.collision_radius or 0.5,
                        own_radius,
                    )
                    min_safety = min(
                        min_safety,
                        _distance(point, other.point) - other_reach,
                    )
                score = (
                    0.9 * max(min_safety, -4.0)
                    + 0.5 * max(5.0 - _distance(point, threat_point), 0.0)
                    + 0.3 * (lead.estimated_tower_damage or 0.0) / 100.0
                )
                reason = (
                    f"tactical_protect_{tower_name}: block {lead.card_key} "
                    "approaching the tower"
                )
                ranked.append((score, reason, tile[0], tile[1]))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    selected: list[tuple[int, float, str, int, int]] = []
    used: set[tuple[int, int]] = set()
    for order, (score, reason, x, y) in enumerate(ranked):
        if (x, y) in used:
            continue
        used.add((x, y))
        selected.append((order, score, reason, x, y))
        if len(selected) >= settings.max_placements:
            break
    selected.sort(key=lambda item: item[0])
    return [
        PlacementCandidate(x, y, tile_centre(x, y), reason)
        for _, _, reason, x, y in selected[: settings.max_placements]
    ]


def _tank_behind_king_candidates(
    card_info: CardInfo,
    catalog: Catalog,
    level: int,
    legal: set[tuple[int, int]],
    settings: TacticalSettings,
) -> list[PlacementCandidate]:
    """Generate tank-behind-king and support-behind-tank placements.

    Places a tank (high-HP troop) behind the king tower so it walks while
    elixir regenerates, then places support behind the tank.
    """
    if not settings.tank_behind_king:
        return []
    if card_info.card_type != "troop":
        return []
    unit_key = card_info.primary_unit
    if unit_key is None:
        return []
    try:
        stats = catalog.unit_stats(card_info.key, unit_key, level)
    except CatalogError:
        return []
    if (stats.hitpoints or 0) < settings.tank_hitpoints:
        return []
    if stats.attacks_air and not stats.attacks_ground:
        # Air-only troops don't walk from behind the king.
        return []

    result: list[PlacementCandidate] = []
    # Tank placements behind king tower. Support is no longer generated here:
    # a support tile depends on where the tank has actually walked when the
    # follow-up is played, so macro planning derives it from the tank's
    # projected position.
    for tile_x, tile_y in settings.tank_behind_king_tiles:
        if (tile_x, tile_y) in legal:
            result.append(
                PlacementCandidate(
                    tile_x,
                    tile_y,
                    tile_centre(tile_x, tile_y),
                    f"tactical_tank_behind_king: {card_info.key} walks while elixir regenerates",
                )
            )
            if len(result) >= settings.max_placements:
                break
    return result


def _defensive_line_candidates(
    assessment: TacticalAssessment,
    *,
    legal: set[tuple[int, int]],
    max_per_tower: int = 2,
) -> list[PlacementCandidate]:
    """Guaranteed fallback tiles between each threatened tower and the river.

    Geometry-aware intercepts can be empty when an enemy is still on its own
    side of the map or when the legal candidate budget is tight. These tiles
    sit in the threatened lane a few tiles in front of the tower so the
    simulator always gets a chance to test a direct defence there.
    """
    towers = sorted({threat.target_tower for threat in assessment.threats})
    result: list[PlacementCandidate] = []
    for tower_name in towers:
        tower_point = TOWER_CENTRES.get(tower_name)
        if tower_point is None:
            continue
        ideal = (tower_point[0], tower_point[1] + 4.0)
        ranked: list[tuple[float, int, int]] = []
        for tile_x, tile_y in legal:
            point = tile_centre(tile_x, tile_y)
            if abs(point[0] - tower_point[0]) > 4.5:
                continue
            if not (tower_point[1] + 1.0 <= point[1] <= tower_point[1] + 7.0):
                continue
            score = _distance(point, ideal) + 0.1 * abs(
                point[0] - tower_point[0]
            )
            ranked.append((score, tile_x, tile_y))
        ranked.sort()
        for _, tile_x, tile_y in ranked[:max_per_tower]:
            result.append(
                PlacementCandidate(
                    tile_x,
                    tile_y,
                    tile_centre(tile_x, tile_y),
                    f"defense_line_{tower_name}: block the approach to {tower_name}",
                )
            )
    return result


def defensive_placements_for_card(
    assessment: TacticalAssessment,
    *,
    card_info: CardInfo,
    catalog: Catalog,
    level: int,
    legal_tiles: Sequence[tuple[int, int]],
    settings: TacticalSettings | None = None,
    spell: SpellStats | None = None,
    include_tactical: bool = True,
    max_placements: int = 6,
) -> list[PlacementCandidate]:
    """Placements that can actually stop or delay a threat right now.

    Unlike the general offensive proposal list this never includes a
    tank-behind-king build-up tile. It always adds fallback tiles in the
    threatened lane/tower so defensive options are present even when the
    per-card candidate budget is small.
    """
    tactical = settings or TacticalSettings()
    legal = set(legal_tiles)
    if not legal or max_placements < 1:
        return []
    # The guaranteed fallback line tiles are reserved first so a long list of
    # tactical proposals cannot crowd them out; the rest of the budget is
    # shared across the defensive intents (intercept, kite, protect-support)
    # so no single generator monopolises the candidate set.
    line = [
        placement
        for placement in _defensive_line_candidates(assessment, legal=legal)
        if (placement.tile_x, placement.tile_y) in legal
    ]
    reserved = min(len(line), max_placements)
    primary_budget = max(0, max_placements - reserved)
    proposals: list[PlacementCandidate] = []
    if card_info.spell is not None:
        damage_spell = spell is not None and (
            spell.damage is not None or spell.crown_tower_damage is not None
        )
        if not damage_spell:
            return []
        radius = (
            spell.radius
            if spell is not None and spell.radius is not None
            else tactical.spell_cluster_radius
        )
        if include_tactical:
            proposals.extend(
                PlacementCandidate(
                    cluster.tile_x,
                    cluster.tile_y,
                    cluster.point,
                    f"tactical_spell_cluster: hit {cluster.count} enemy units",
                )
                for cluster in _find_spell_clusters(
                    assessment.threats,
                    radius=radius,
                    min_size=tactical.min_spell_cluster,
                    max_clusters=tactical.max_clusters,
                    legal_tiles=sorted(legal),
                )
            )
        # A single Prince or Mini P.E.K.K.A is still a valid spell target.
        proposals.extend(
            PlacementCandidate(
                cluster.tile_x,
                cluster.tile_y,
                cluster.point,
                f"defense_spell_cluster: hit {cluster.count} enemy units",
            )
            for cluster in _find_spell_clusters(
                assessment.threats,
                radius=radius,
                min_size=1,
                max_clusters=tactical.max_clusters,
                legal_tiles=sorted(legal),
            )
        )
    elif card_info.card_type == "building":
        if include_tactical:
            proposals.extend(
                _pull_candidates(assessment, legal=legal, settings=tactical)
            )
    else:
        unit_key = card_info.primary_unit
        if unit_key is not None:
            try:
                stats = catalog.unit_stats(card_info.key, unit_key, level)
            except CatalogError:
                stats = None
            if stats is not None and include_tactical:
                # Share the primary budget across the defensive intents so a
                # single generator cannot crowd out kiting or protect-support
                # placements when they are viable.
                intent_budget = max(1, primary_budget // 3)
                proposals.extend(
                    _intercept_candidates(
                        assessment,
                        own_stats=stats,
                        legal=legal,
                        settings=tactical,
                    )[:intent_budget]
                )
                proposals.extend(
                    _kite_candidates(
                        assessment,
                        own_stats=stats,
                        legal=legal,
                        settings=tactical,
                    )[:intent_budget]
                )
                proposals.extend(
                    _protect_support_candidates(
                        assessment,
                        own_stats=stats,
                        legal=legal,
                        settings=tactical,
                    )[:intent_budget]
                )
    ordered = [*proposals, *line]
    seen: set[tuple[int, int]] = set()
    result: list[PlacementCandidate] = []
    for placement in ordered:
        tile = (placement.tile_x, placement.tile_y)
        if tile not in legal or tile in seen:
            continue
        seen.add(tile)
        result.append(placement)
        if len(result) >= max_placements:
            break
    return result


def tactical_placements_for_card(
    assessment: TacticalAssessment,
    *,
    card_info: CardInfo,
    catalog: Catalog,
    level: int,
    legal_tiles: Sequence[tuple[int, int]],
    settings: TacticalSettings | None = None,
    spell: SpellStats | None = None,
) -> list[PlacementCandidate]:
    """Geometry-aware placement proposals for one card, still unscored."""
    tactical = settings or TacticalSettings()
    legal = set(legal_tiles)
    if not legal:
        return []
    if card_info.spell is not None:
        damage_spell = spell is not None and (
            spell.damage is not None or spell.crown_tower_damage is not None
        )
        if not damage_spell:
            return []
        radius = (
            spell.radius
            if spell is not None and spell.radius is not None
            else tactical.spell_cluster_radius
        )
        clusters = _find_spell_clusters(
            assessment.threats,
            radius=radius,
            min_size=tactical.min_spell_cluster,
            max_clusters=tactical.max_clusters,
            legal_tiles=sorted(legal),
        )
        result: list[PlacementCandidate] = []
        for cluster in clusters:
            if (cluster.tile_x, cluster.tile_y) not in legal:
                continue
            result.append(
                PlacementCandidate(
                    cluster.tile_x,
                    cluster.tile_y,
                    cluster.point,
                    f"tactical_spell_cluster: hit {cluster.count} enemy units",
                )
            )
            if len(result) >= tactical.max_placements:
                break
        return result

    if card_info.card_type == "building":
        return _pull_candidates(assessment, legal=legal, settings=tactical)

    # For troops, also consider tank-behind-king and support-behind-tank
    # build-up placements, merged with intercept candidates.
    tank_candidates = _tank_behind_king_candidates(
        card_info, catalog, level, legal, tactical
    )

    unit_key = card_info.primary_unit
    if unit_key is None:
        return tank_candidates
    try:
        stats = catalog.unit_stats(card_info.key, unit_key, level)
    except CatalogError:
        return tank_candidates
    intercept_candidates = _intercept_candidates(
        assessment,
        own_stats=stats,
        legal=legal,
        settings=tactical,
    )
    # Merge: tank candidates first (they are the setup play), then intercepts.
    combined = tank_candidates + intercept_candidates
    # Deduplicate by tile, keeping the first (tank-behind-king) reason.
    seen: set[tuple[int, int]] = set()
    result: list[PlacementCandidate] = []
    for placement in combined:
        tile = (placement.tile_x, placement.tile_y)
        if tile not in seen:
            seen.add(tile)
            result.append(placement)
            if len(result) >= tactical.max_placements:
                break
    return result


__all__ = [
    "EnemyThreat",
    "PushThreat",
    "SpellCluster",
    "TacticalAssessment",
    "TacticalSettings",
    "assess_tactics",
    "tactical_placements_for_card",
]

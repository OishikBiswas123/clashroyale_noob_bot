"""Calculation-driven strategic evaluation of every affordable play.

The engine compares every candidate card placement (and doing nothing) by
running the deterministic simulator from the observed battle state and
scoring the resulting outcome differences with explicit, configurable
weights. The record it returns carries the simulated numbers, assumptions and
known modelling gaps, so a decision can be explained from its calculations
rather than from a fixed counter table.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from clashroyale_noob_bot.bot import plays
from clashroyale_noob_bot.game import game_data
from clashroyale_noob_bot.game.towers import UNKNOWN_HP, UNKNOWN_LEVEL
from clashroyale_noob_bot.intelligence.arena import (
    HEIGHT,
    TOWER_CENTRES,
    TOWER_SIDES,
    WIDTH,
    PlacementCandidate,
    Point,
    candidate_placements,
    tile_centre,
)
from clashroyale_noob_bot.intelligence.catalog import (
    CardInfo,
    Catalog,
    CatalogError,
    default_catalog,
)
from clashroyale_noob_bot.intelligence.simulator import (
    Scenario,
    Side,
    SimulationResult,
    SpawnRequest,
    SpellCast,
    TowerSetup,
    run_simulation,
)
from clashroyale_noob_bot.intelligence.tactics import (
    TacticalAssessment,
    TacticalSettings,
    assess_tactics,
    tactical_placements_for_card,
)

if TYPE_CHECKING:
    from clashroyale_noob_bot.game.cards import Card
    from clashroyale_noob_bot.game.state import State
    from clashroyale_noob_bot.intelligence.economy import BattleEconomy

MAX_TILE_X = int(WIDTH) - 1
MAX_TILE_Y = int(HEIGHT) - 1


class ScenarioError(ValueError):
    """A scenario description is structurally invalid."""


@dataclass(frozen=True)
class StrategyWeights:
    """Positive magnitudes used in the signed strategic score.

    Damage to enemy towers is the primary objective; damage to enemy units
    and destroyed enemy towers add value; damage to our towers and units and
    the elixir spent are penalties. The score is the change against doing
    nothing, so every term is a simulated difference.
    """

    enemy_tower_damage: float = 1.0
    enemy_unit_damage: float = 0.45
    enemy_tower_destroyed: float = 250.0
    ally_tower_damage: float = 1.25
    ally_tower_destroyed: float = 300.0
    ally_unit_damage: float = 0.15
    elixir_spent: float = 1.25

    def __post_init__(self) -> None:
        for name, value in self.as_dict().items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"Strategy weight {name} must be finite and non-negative"
                )

    def as_dict(self) -> dict[str, float]:
        return {
            "enemy_tower_damage": self.enemy_tower_damage,
            "enemy_unit_damage": self.enemy_unit_damage,
            "enemy_tower_destroyed": self.enemy_tower_destroyed,
            "ally_tower_damage": self.ally_tower_damage,
            "ally_tower_destroyed": self.ally_tower_destroyed,
            "ally_unit_damage": self.ally_unit_damage,
            "elixir_spent": self.elixir_spent,
        }


def _weight_from(
    values: Mapping[str, object],
    nested: Mapping[str, object],
    name: str,
    default: float,
) -> float:
    raw = nested.get(name, values.get(f"{name}_weight", default))
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Strategy weight {name} must be a number")
    return float(raw)


def _number(
    values: Mapping[str, object],
    name: str,
    default: float,
    *,
    integer: bool = False,
) -> float:
    raw = values.get(name, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Strategy setting {name} must be a number")
    if not math.isfinite(raw):
        raise ValueError(f"Strategy setting {name} must be finite")
    if integer:
        if int(raw) != raw:
            raise ValueError(f"Strategy setting {name} must be an integer")
        return int(raw)
    return float(raw)


@dataclass(frozen=True)
class MacroSettings:
    """Settings for extended multi-play (macro) planning."""

    enabled: bool = True
    horizon: float = 20.0
    max_plan_depth: int = 4
    max_plan_pairs: int = 24
    reserve_elixir: float = 3.0
    emergency_override_threshold: float = 0.3
    weight_resource_efficiency: float = 0.5
    weight_projected_waste: float = 0.3

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("macro.enabled must be true or false")
        if not math.isfinite(self.horizon) or self.horizon <= 0:
            raise ValueError("macro.horizon must be positive")
        if self.max_plan_depth < 2 or self.max_plan_depth > 8:
            raise ValueError("macro.max_plan_depth must be between 2 and 8")
        if self.max_plan_pairs < 0:
            raise ValueError("macro.max_plan_pairs must be >= 0")
        if not math.isfinite(self.reserve_elixir) or self.reserve_elixir < 0:
            raise ValueError("macro.reserve_elixir must be >= 0")
        if not math.isfinite(self.emergency_override_threshold) or not (
            0 <= self.emergency_override_threshold <= 1
        ):
            raise ValueError(
                "macro.emergency_override_threshold must be between 0 and 1"
            )
        if not math.isfinite(self.weight_resource_efficiency) or (
            self.weight_resource_efficiency < 0
        ):
            raise ValueError("macro.weight_resource_efficiency must be >= 0")
        if not math.isfinite(self.weight_projected_waste) or (
            self.weight_projected_waste < 0
        ):
            raise ValueError("macro.weight_projected_waste must be >= 0")

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> MacroSettings:
        def number(name: str, default: float) -> float:
            raw = values.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Macro setting {name} must be a number")
            return float(raw)

        def integer(name: str, default: int) -> int:
            raw = values.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Macro setting {name} must be a number")
            if int(raw) != raw:
                raise ValueError(f"Macro setting {name} must be an integer")
            return int(raw)

        return cls(
            enabled=values.get("enabled", True),
            horizon=number("horizon", 20.0),
            max_plan_depth=integer("max_plan_depth", 4),
            max_plan_pairs=integer("max_plan_pairs", 24),
            reserve_elixir=number("reserve_elixir", 3.0),
            emergency_override_threshold=number(
                "emergency_override_threshold", 0.3
            ),
            weight_resource_efficiency=number(
                "weight_resource_efficiency", 0.5
            ),
            weight_projected_waste=number("weight_projected_waste", 0.3),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "horizon": self.horizon,
            "max_plan_depth": self.max_plan_depth,
            "max_plan_pairs": self.max_plan_pairs,
            "reserve_elixir": self.reserve_elixir,
            "emergency_override_threshold": self.emergency_override_threshold,
            "weight_resource_efficiency": self.weight_resource_efficiency,
            "weight_projected_waste": self.weight_projected_waste,
        }


@dataclass(frozen=True)
class StrategySettings:
    own_level: int = 11
    opponent_level: int = 11
    tower_level: int = 11
    horizon: float = 6.0
    dt: float = 0.1
    max_candidates_per_card: int = 8
    weights: StrategyWeights = field(default_factory=StrategyWeights)
    tactical: bool = True
    tactics: TacticalSettings = field(default_factory=TacticalSettings)
    planning: bool = True
    follow_up_delay: float = 1.0
    max_plan_pairs: int = 12
    macro: MacroSettings = field(default_factory=MacroSettings)

    def __post_init__(self) -> None:
        for name in ("own_level", "opponent_level", "tower_level"):
            if getattr(self, name) < 1:
                raise ValueError(f"Strategy setting {name} must be >= 1")
        if not math.isfinite(self.horizon) or self.horizon <= 0:
            raise ValueError("Strategy setting horizon must be positive")
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Strategy setting dt must be positive")
        if self.max_candidates_per_card < 1:
            raise ValueError(
                "Strategy setting max_candidates_per_card must be >= 1"
            )
        if not math.isfinite(self.follow_up_delay) or (
            self.follow_up_delay < 0
        ):
            raise ValueError(
                "Strategy setting follow_up_delay must be non-negative"
            )
        if self.max_plan_pairs < 0:
            raise ValueError("Strategy setting max_plan_pairs must be >= 0")
        if not isinstance(self.tactical, bool) or not isinstance(
            self.planning, bool
        ):
            raise ValueError(
                "Strategy settings tactical and planning must be true or false"
            )

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> StrategySettings:
        nested = values.get("weights", {})
        if not isinstance(nested, Mapping):
            raise ValueError("Strategy setting weights must be a mapping")
        weights = StrategyWeights(
            enemy_tower_damage=_weight_from(
                values, nested, "enemy_tower_damage", 1.0
            ),
            enemy_unit_damage=_weight_from(
                values, nested, "enemy_unit_damage", 0.45
            ),
            enemy_tower_destroyed=_weight_from(
                values, nested, "enemy_tower_destroyed", 250.0
            ),
            ally_tower_damage=_weight_from(
                values, nested, "ally_tower_damage", 1.25
            ),
            ally_tower_destroyed=_weight_from(
                values, nested, "ally_tower_destroyed", 300.0
            ),
            ally_unit_damage=_weight_from(
                values, nested, "ally_unit_damage", 0.15
            ),
            elixir_spent=_weight_from(values, nested, "elixir_spent", 1.25),
        )
        raw_tactics = values.get("tactics", {})
        if not isinstance(raw_tactics, Mapping):
            raise ValueError("Strategy setting tactics must be a mapping")
        raw_macro = values.get("macro", {})
        if not isinstance(raw_macro, Mapping):
            raise ValueError("Strategy setting macro must be a mapping")
        tactical_raw = values.get("tactical", True)
        planning_raw = values.get("planning", True)
        if not isinstance(tactical_raw, bool) or not isinstance(
            planning_raw, bool
        ):
            raise ValueError(
                "Strategy settings tactical and planning must be true or false"
            )
        return cls(
            own_level=int(_number(values, "own_level", 11, integer=True)),
            opponent_level=int(
                _number(values, "opponent_level", 11, integer=True)
            ),
            tower_level=int(_number(values, "tower_level", 11, integer=True)),
            horizon=_number(values, "horizon", 6.0),
            dt=_number(values, "dt", 0.1),
            max_candidates_per_card=int(
                _number(
                    values,
                    "max_candidates_per_card",
                    8,
                    integer=True,
                )
            ),
            weights=weights,
            tactical=tactical_raw,
            tactics=TacticalSettings.from_dict(raw_tactics),
            planning=planning_raw,
            follow_up_delay=_number(values, "follow_up_delay", 1.0),
            max_plan_pairs=int(
                _number(values, "max_plan_pairs", 12, integer=True)
            ),
            macro=MacroSettings.from_dict(raw_macro),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "own_level": self.own_level,
            "opponent_level": self.opponent_level,
            "tower_level": self.tower_level,
            "horizon": self.horizon,
            "dt": self.dt,
            "max_candidates_per_card": self.max_candidates_per_card,
            "weights": self.weights.as_dict(),
            "tactical": self.tactical,
            "tactics": self.tactics.to_dict(),
            "planning": self.planning,
            "follow_up_delay": self.follow_up_delay,
            "max_plan_pairs": self.max_plan_pairs,
            "macro": self.macro.to_dict(),
        }


@dataclass(frozen=True)
class SimulationSummary:
    status: str
    duration: float
    ticks: int
    complete: bool
    incomplete_reasons: tuple[str, ...]
    damage_to_towers: dict[str, float]
    damage_to_units: dict[str, float]
    kills: dict[str, int]
    towers_destroyed: dict[str, int]
    spell_damage: dict[str, float]
    tower_hp_before: dict[str, float]
    tower_hp_after: dict[str, float]

    @classmethod
    def of(cls, result: SimulationResult) -> SimulationSummary:
        return cls(
            status=result.status,
            duration=result.duration,
            ticks=result.ticks,
            complete=result.complete,
            incomplete_reasons=result.incomplete_reasons,
            damage_to_towers=dict(result.damage_to_towers),
            damage_to_units=dict(result.damage_to_units),
            kills=dict(result.kills),
            towers_destroyed=dict(result.towers_destroyed),
            spell_damage=dict(result.spell_damage),
            tower_hp_before=dict(result.tower_hp_before),
            tower_hp_after=dict(result.tower_hp_after),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "duration": self.duration,
            "ticks": self.ticks,
            "complete": self.complete,
            "incomplete_reasons": list(self.incomplete_reasons),
            "damage_to_towers": self.damage_to_towers,
            "damage_to_units": self.damage_to_units,
            "kills": self.kills,
            "towers_destroyed": self.towers_destroyed,
            "spell_damage": self.spell_damage,
            "tower_hp_before": self.tower_hp_before,
            "tower_hp_after": self.tower_hp_after,
        }


def outcome_vector(
    result: SimulationResult, *, elixir_spent: float
) -> dict[str, float]:
    """The raw simulated outcome components used for comparison."""
    return {
        "enemy_tower_damage": float(result.damage_to_towers["ally"]),
        "enemy_unit_damage": float(result.damage_to_units["ally"]),
        "enemy_towers_destroyed": float(result.towers_destroyed["ally"]),
        "ally_tower_damage": float(result.damage_to_towers["enemy"]),
        "ally_unit_damage": float(result.damage_to_units["enemy"]),
        "ally_towers_destroyed": float(result.towers_destroyed["enemy"]),
        "elixir_spent": float(elixir_spent),
    }


def score_terms(
    delta: dict[str, float],
    *,
    cost: float,
    weights: StrategyWeights,
) -> dict[str, float]:
    """Signed per-term contributions to the strategic score."""
    return {
        "enemy_tower_damage": weights.enemy_tower_damage
        * delta.get("enemy_tower_damage", 0.0),
        "enemy_unit_damage": weights.enemy_unit_damage
        * delta.get("enemy_unit_damage", 0.0),
        "enemy_towers_destroyed": weights.enemy_tower_destroyed
        * delta.get("enemy_towers_destroyed", 0.0),
        "ally_tower_damage": -weights.ally_tower_damage
        * delta.get("ally_tower_damage", 0.0),
        "ally_towers_destroyed": -weights.ally_tower_destroyed
        * delta.get("ally_towers_destroyed", 0.0),
        "ally_unit_damage": -weights.ally_unit_damage
        * delta.get("ally_unit_damage", 0.0),
        "elixir_spent": -weights.elixir_spent * cost,
    }


def score_delta(
    delta: dict[str, float],
    *,
    cost: float,
    weights: StrategyWeights,
) -> float:
    """Weighted strategic improvement over doing nothing."""
    return sum(score_terms(delta, cost=cost, weights=weights).values())


@dataclass(frozen=True)
class CandidateRecord:
    label: str
    kind: str
    hand_index: int | None
    card_key: str | None
    tile_x: int | None
    tile_y: int | None
    cost: float
    score: float
    outcome: dict[str, float]
    delta: dict[str, float]
    simulation: SimulationSummary
    terms: dict[str, float] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    explanation: tuple[str, ...] = ()
    placement_reason: str = ""

    @property
    def is_no_op(self) -> bool:
        return self.kind == "no_op"

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "kind": self.kind,
            "hand_index": self.hand_index,
            "card_key": self.card_key,
            "tile_x": self.tile_x,
            "tile_y": self.tile_y,
            "placement_reason": self.placement_reason,
            "cost": self.cost,
            "score": round(self.score, 4),
            "terms": {
                key: round(value, 4) for key, value in self.terms.items()
            },
            "outcome": {
                key: round(value, 4) for key, value in self.outcome.items()
            },
            "delta_vs_do_nothing": {
                key: round(value, 4) for key, value in self.delta.items()
            },
            "simulation": self.simulation.to_dict(),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "explanation": list(self.explanation),
        }


@dataclass(frozen=True)
class TacticalPlan:
    """A simulated two-card sequence: first play now, follow-up later."""

    label: str
    kind: str
    first_hand_index: int
    first_card_key: str
    first_tile_x: int
    first_tile_y: int
    first_cost: float
    first_placement_reason: str
    follow_up_hand_index: int
    follow_up_card_key: str
    follow_up_tile_x: int
    follow_up_tile_y: int
    follow_up_cost: float
    follow_up_placement_reason: str
    follow_up_delay: float
    total_cost: float
    score: float
    outcome: dict[str, float]
    delta: dict[str, float]
    simulation: SimulationSummary
    terms: dict[str, float] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    explanation: tuple[str, ...] = ()

    def first_play(self) -> plays.Play:
        return plays.Play(
            self.first_hand_index, self.first_tile_x, self.first_tile_y
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "kind": self.kind,
            "first": {
                "hand_index": self.first_hand_index,
                "card_key": self.first_card_key,
                "tile_x": self.first_tile_x,
                "tile_y": self.first_tile_y,
                "cost": self.first_cost,
                "placement_reason": self.first_placement_reason,
            },
            "follow_up": {
                "hand_index": self.follow_up_hand_index,
                "card_key": self.follow_up_card_key,
                "tile_x": self.follow_up_tile_x,
                "tile_y": self.follow_up_tile_y,
                "cost": self.follow_up_cost,
                "placement_reason": self.follow_up_placement_reason,
                "delay": self.follow_up_delay,
            },
            "total_cost": self.total_cost,
            "score": round(self.score, 4),
            "terms": {
                key: round(value, 4) for key, value in self.terms.items()
            },
            "outcome": {
                key: round(value, 4) for key, value in self.outcome.items()
            },
            "delta_vs_do_nothing": {
                key: round(value, 4) for key, value in self.delta.items()
            },
            "simulation": self.simulation.to_dict(),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "explanation": list(self.explanation),
        }


@dataclass(frozen=True)
class DecisionRecord:
    chosen: CandidateRecord | None
    no_op: CandidateRecord
    candidates: tuple[CandidateRecord, ...]
    horizon: float
    dt: float
    elixir: int
    weights: dict[str, float]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    explanation: tuple[str, ...]
    decision_basis: str = "none"
    settings: dict[str, object] = field(default_factory=dict)
    chosen_plan: TacticalPlan | None = None
    plans: tuple[TacticalPlan, ...] = ()
    tactics: dict[str, object] = field(default_factory=dict)
    chosen_macro_plan: MacroPlan | None = None
    macro_plans: tuple[MacroPlan, ...] = ()

    @property
    def chosen_card(self) -> str | None:
        return None if self.chosen is None else self.chosen.card_key

    @property
    def chosen_score(self) -> float:
        if self.chosen_plan is not None:
            return self.chosen_plan.score
        return 0.0 if self.chosen is None else self.chosen.score

    def to_play(self) -> plays.Play | None:
        if (
            self.chosen is None
            or self.chosen.hand_index is None
            or self.chosen.tile_x is None
            or self.chosen.tile_y is None
        ):
            return None
        return plays.Play(
            self.chosen.hand_index, self.chosen.tile_x, self.chosen.tile_y
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "decision": (
                "do_nothing" if self.chosen is None else self.chosen.card_key
            ),
            "decision_basis": self.decision_basis,
            "chosen_card": self.chosen_card,
            "chosen_score": round(self.chosen_score, 4),
            "chosen": None if self.chosen is None else self.chosen.to_dict(),
            "chosen_plan": (
                None
                if self.chosen_plan is None
                else self.chosen_plan.to_dict()
            ),
            "plans": [plan.to_dict() for plan in self.plans],
            "chosen_macro_plan": (
                None
                if self.chosen_macro_plan is None
                else self.chosen_macro_plan.to_dict()
            ),
            "macro_plans": [plan.to_dict() for plan in self.macro_plans],
            "tactics": self.tactics,
            "no_op": self.no_op.to_dict(),
            "candidates": [item.to_dict() for item in self.candidates],
            "horizon": self.horizon,
            "dt": self.dt,
            "elixir": self.elixir,
            "weights": self.weights,
            "settings": self.settings,
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "explanation": list(self.explanation),
        }


def _tower_kind(name: str) -> str:
    return "king" if "king" in name else "princess"


def _card_min_cost(card: Card) -> int:
    if card.name == "mirror":
        return card.cost + 1
    return card.cost


def _build_base_scenario(
    state: State,
    settings: StrategySettings,
    catalog: Catalog,
) -> tuple[Scenario, list[str], list[str]]:
    assumptions: list[str] = [
        f"Own card and unit level assumed {settings.own_level}.",
        f"Opponent unit level assumed {settings.opponent_level}.",
        "Opponent elixir and hand are not observed; only our affordable cards are considered.",
        "Unit detections are treated as one entity per detection at its tile centre; detection noise and counts are not modelled.",
        "Movement speed conversion: 60 game speed units = 1 tile/s (derived estimate).",
        f"Simulated {settings.horizon:.1f}s ahead at {settings.dt:.2f}s steps.",
        "A play is valued only for damage or kills inside the simulation horizon; setup or tempo that pays off later is not scored.",
    ]
    limitations: list[str] = []
    towers: list[TowerSetup] = []
    unknown_tower_levels: list[str] = []
    unknown_tower_hp: list[str] = []
    for name, tower in state.towers.items():
        kind = _tower_kind(name)
        hp = None if math.isinf(tower.hp) else float(tower.hp)
        level_known = tower.level != UNKNOWN_LEVEL and tower.level > 0
        level = tower.level if level_known else settings.tower_level
        if not level_known:
            unknown_tower_levels.append(name)
        if math.isinf(tower.hp):
            unknown_tower_hp.append(name)
        active: bool | None = None
        if kind == "king":
            side = TOWER_SIDES[name]
            princess_dead = any(
                TOWER_SIDES[other_name] == side
                and _tower_kind(other_name) == "princess"
                and other.hp == 0
                for other_name, other in state.towers.items()
            )
            if tower.hp == 0:
                active = False
            else:
                # An untouched king shows no HP bar; a finite HP means it was
                # damaged and is therefore active. It also activates when a
                # friendly princess tower falls.
                damaged = tower.hp != UNKNOWN_HP and not math.isinf(tower.hp)
                active = damaged or princess_dead
        towers.append(TowerSetup(name=name, hp=hp, level=level, active=active))
    if unknown_tower_levels:
        names = ", ".join(unknown_tower_levels)
        limitations.append(
            f"Tower level not read for {names}; assumed "
            f"{settings.tower_level}."
        )
    if unknown_tower_hp:
        names = ", ".join(unknown_tower_hp)
        limitations.append(
            f"Tower HP not read yet for {names}; assumed full HP at tower "
            "level."
        )
    allies: list[SpawnRequest] = []
    enemies: list[SpawnRequest] = []
    for side, detections in (
        (Side.ALLY, state.allies),
        (Side.ENEMY, state.enemies),
    ):
        level = (
            settings.own_level
            if side is Side.ALLY
            else settings.opponent_level
        )
        for detection in detections:
            unit_key = detection.unit.name
            try:
                stats = catalog.detected_unit_stats(unit_key, level)
            except CatalogError as error:
                limitations.append(
                    f"Detected unit {unit_key!r} could not be resolved "
                    f"({error}); omitted from simulation."
                )
                continue
            point = tile_centre(
                detection.position.tile_x, detection.position.tile_y
            )
            request = SpawnRequest(
                side=side,
                card_key=stats.card_key,
                unit_key=stats.unit_key,
                point=point,
                level=level,
                count=1,
                already_deployed=True,
            )
            if side is Side.ALLY:
                allies.append(request)
            else:
                enemies.append(request)
    scenario = Scenario(
        allies=tuple(allies),
        enemies=tuple(enemies),
        towers=tuple(towers),
        spells=(),
        duration=settings.horizon,
        dt=settings.dt,
    )
    return scenario, assumptions, limitations


def _candidate_points(state: State) -> tuple[Point, ...]:
    return tuple(
        tile_centre(detection.position.tile_x, detection.position.tile_y)
        for detection in (*state.enemies, *state.allies)
    )


def _card_spawns(card_info: CardInfo) -> list[tuple[str, int]]:
    """Unit slots and counts a non-spell card puts on the field."""
    counts: dict[str, int] = {}
    order: list[str] = []
    for summon in card_info.summons:
        if summon.unit_key not in counts:
            counts[summon.unit_key] = 0
            order.append(summon.unit_key)
        counts[summon.unit_key] += summon.count
    if order:
        return [(unit_key, counts[unit_key]) for unit_key in order]
    primary = card_info.primary_unit
    if card_info.units and primary is not None:
        return [(primary, 1)]
    return []


def _card_limitations(card: Card, info: CardInfo) -> list[str]:
    limitations: list[str] = []
    summon_units = {summon.unit_key for summon in info.summons}
    missing = [unit for unit in info.units if unit not in summon_units]
    if missing and info.spell is None:
        limitations.append(
            f"{card.name}: {', '.join(missing)} has no spawn count in the "
            "card data; omitted from simulation."
        )
    if card.name == "mirror":
        limitations.append(
            "mirror: copied card is not known from the state; only its "
            "minimum cost and unmodelled effect are represented."
        )
    return limitations


def _add_card_to_scenario(
    base: Scenario,
    card: Card,
    info: CardInfo,
    point: Point,
    level: int,
    *,
    delay: float = 0.0,
    duration: float | None = None,
) -> Scenario:
    # ``duration`` overrides the base scenario duration. Macro planning
    # simulates over ``macro.horizon`` (e.g. 20s) so a tank behind the king
    # has time to walk, while single/two-card planning keeps ``base.duration``
    # (``settings.horizon``).
    sim_duration = base.duration if duration is None else duration
    if info.spell is not None:
        cast = SpellCast(
            side=Side.ALLY,
            card_key=card.name,
            point=point,
            level=level,
            delay=delay,
        )
        return Scenario(
            allies=base.allies,
            enemies=base.enemies,
            towers=base.towers,
            spells=(*base.spells, cast),
            duration=sim_duration,
            dt=base.dt,
        )
    requests = tuple(
        SpawnRequest(
            side=Side.ALLY,
            card_key=card.name,
            unit_key=unit_key,
            point=point,
            level=level,
            count=count,
            delay=delay,
        )
        for unit_key, count in _card_spawns(info)
    )
    return Scenario(
        allies=(*base.allies, *requests),
        enemies=base.enemies,
        towers=base.towers,
        spells=base.spells,
        duration=sim_duration,
        dt=base.dt,
    )


def _scenario_for_candidate(
    base: Scenario,
    card: Card,
    info: CardInfo,
    point: Point,
    level: int,
) -> Scenario:
    return _add_card_to_scenario(base, card, info, point, level)


def _format_number(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return str(round(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _format_terms(terms: Mapping[str, float]) -> str:
    nonzero = [
        f"{name.replace('_', ' ')} {_format_number(value)}"
        for name, value in terms.items()
        if abs(value) >= 1e-9
    ]
    return ", ".join(nonzero) if nonzero else "all terms zero"


def _candidate_explanation(
    record: CandidateRecord,
    baseline: dict[str, float],
) -> tuple[str, ...]:
    delta = record.delta
    simulation = record.simulation
    return (
        f"{record.label} scored {record.score:+.2f} versus doing nothing.",
        "Score terms: " + _format_terms(record.terms) + ".",
        f"Change: enemy tower damage {_format_number(delta.get('enemy_tower_damage', 0.0))}, enemy unit damage {_format_number(delta.get('enemy_unit_damage', 0.0))}, ally tower damage {_format_number(delta.get('ally_tower_damage', 0.0))}, ally unit damage {_format_number(delta.get('ally_unit_damage', 0.0))}, elixir spent {_format_number(record.cost)}.",
        f"Result: enemy tower damage {_format_number(record.outcome.get('enemy_tower_damage', 0.0))}, enemy units {_format_number(record.outcome.get('enemy_unit_damage', 0.0))} damage, ally tower {_format_number(record.outcome.get('ally_tower_damage', 0.0))} damage (doing nothing: {_format_number(baseline.get('ally_tower_damage', 0.0))}); simulated {simulation.duration:.1f}s over {simulation.ticks} ticks ({simulation.status}).",
    )


@dataclass(frozen=True)
class _EvaluatedCandidate:
    record: CandidateRecord
    card: Card
    info: CardInfo
    placement: PlacementCandidate
    cost: float


def _evaluate_plans(
    *,
    state: State,
    base_scenario: Scenario,
    baseline_outcome: dict[str, float],
    evaluated: Sequence[_EvaluatedCandidate],
    catalog: Catalog,
    settings: StrategySettings,
    weights: StrategyWeights,
) -> list[TacticalPlan]:
    """Simulate a bounded set of two-card sequences.

    A pair is only tried when both cards are in hand, distinct and their
    total cost fits the elixir on screen. The follow-up is spawned after
    ``settings.follow_up_delay`` so the pair is not pretending two cards can
    land on the same tick.
    """
    if (
        not settings.planning
        or settings.max_plan_pairs < 1
        or len(evaluated) < 2
    ):
        return []

    def order(item: _EvaluatedCandidate) -> tuple[object, ...]:
        return (
            -item.record.score,
            item.record.label,
            item.record.hand_index
            if item.record.hand_index is not None
            else -1,
        )

    ordered = sorted(evaluated, key=order)
    best_per_hand: dict[int, _EvaluatedCandidate] = {}
    best_tactical_per_hand: dict[int, _EvaluatedCandidate] = {}
    for item in ordered:
        hand_index = item.record.hand_index
        if hand_index is None:
            continue
        if hand_index not in best_per_hand:
            best_per_hand[hand_index] = item
        if (
            item.placement.reason.startswith("tactical_")
            and hand_index not in best_tactical_per_hand
        ):
            best_tactical_per_hand[hand_index] = item
    # As the first play of a plan, prefer the card's best geometry-aware
    # placement (pull, intercept or spell cluster) when one exists; it is
    # often the setup play whose value only appears with a follow-up. Keep
    # one first candidate per hand so the bounded pair budget covers every
    # distinct card in hand.
    firsts = [
        best_tactical_per_hand.get(hand, item)
        for hand, item in best_per_hand.items()
    ]
    firsts.sort(key=order)
    seconds = sorted(best_per_hand.values(), key=order)

    pairs: list[tuple[_EvaluatedCandidate, _EvaluatedCandidate]] = []
    for first in firsts:
        for second in seconds:
            if first.record.hand_index == second.record.hand_index:
                continue
            if first.cost + second.cost > state.elixir + 1e-9:
                continue
            pairs.append((first, second))
            if len(pairs) >= settings.max_plan_pairs:
                break
        if len(pairs) >= settings.max_plan_pairs:
            break

    plans: list[TacticalPlan] = []
    for first, second in pairs:
        total_cost = first.cost + second.cost
        scenario = _add_card_to_scenario(
            base_scenario,
            first.card,
            first.info,
            first.placement.point,
            settings.own_level,
            delay=0.0,
        )
        scenario = _add_card_to_scenario(
            scenario,
            second.card,
            second.info,
            second.placement.point,
            settings.own_level,
            delay=settings.follow_up_delay,
        )
        result = run_simulation(scenario, catalog=catalog)
        outcome = outcome_vector(result, elixir_spent=total_cost)
        delta = {
            key: outcome.get(key, 0.0) - baseline_outcome.get(key, 0.0)
            for key in outcome
        }
        terms = score_terms(delta, cost=total_cost, weights=weights)
        score = sum(terms.values())
        reason = first.placement.reason
        if reason.startswith("tactical_pull_building"):
            kind = "pull_then_follow_up"
        elif reason.startswith("tactical_intercept"):
            kind = "intercept_then_follow_up"
        elif reason.startswith("tactical_spell_cluster"):
            kind = "spell_then_follow_up"
        else:
            kind = "two_card_plan"
        label = (
            f"{first.card.name} at "
            f"({first.placement.tile_x}, {first.placement.tile_y}) + "
            f"{second.card.name} at "
            f"({second.placement.tile_x}, {second.placement.tile_y})"
        )
        limitations = tuple(
            dict.fromkeys(
                (
                    *first.record.limitations,
                    *second.record.limitations,
                    *result.incomplete_reasons,
                )
            )
        )
        assumption = (
            "Two-card plan assumes the first play lands and the follow-up "
            f"card is still in hand and affordable {settings.follow_up_delay:.2f}s "
            "later, without reacting to new frames or opponent plays."
        )
        explanation = (
            (
                f"Plan {label} scored {score:+.2f} versus doing nothing over "
                f"{settings.horizon:.1f}s (total cost {total_cost:g})."
            ),
            (
                "First play: "
                f"{first.record.label} "
                f"({first.placement.reason or 'candidate'}); follow-up: "
                f"{second.record.label} "
                f"({second.placement.reason or 'candidate'}) after "
                f"{settings.follow_up_delay:.2f}s."
            ),
            (
                "Plan result: enemy tower damage "
                f"{_format_number(outcome.get('enemy_tower_damage', 0.0))}, "
                "enemy unit damage "
                f"{_format_number(outcome.get('enemy_unit_damage', 0.0))}, "
                "ally tower damage "
                f"{_format_number(outcome.get('ally_tower_damage', 0.0))}, "
                "ally unit damage "
                f"{_format_number(outcome.get('ally_unit_damage', 0.0))}; "
                f"charges both card costs ({total_cost:g})."
            ),
        )
        plans.append(
            TacticalPlan(
                label=label,
                kind=kind,
                first_hand_index=int(first.record.hand_index or 0),
                first_card_key=first.card.name,
                first_tile_x=first.placement.tile_x,
                first_tile_y=first.placement.tile_y,
                first_cost=first.cost,
                first_placement_reason=first.placement.reason,
                follow_up_hand_index=int(second.record.hand_index or 0),
                follow_up_card_key=second.card.name,
                follow_up_tile_x=second.placement.tile_x,
                follow_up_tile_y=second.placement.tile_y,
                follow_up_cost=second.cost,
                follow_up_placement_reason=second.placement.reason,
                follow_up_delay=settings.follow_up_delay,
                total_cost=total_cost,
                score=score,
                outcome=outcome,
                delta=delta,
                simulation=SimulationSummary.of(result),
                terms=terms,
                assumptions=(assumption,),
                limitations=limitations,
                explanation=explanation,
            )
        )
    return sorted(plans, key=lambda plan: (-plan.score, plan.label))


@dataclass(frozen=True)
class MacroPlan:
    """A simulated multi-card sequence with elixir regeneration between plays."""

    label: str
    kind: str
    steps: tuple[dict[str, object], ...]
    total_cost: float
    score: float
    outcome: dict[str, float]
    delta: dict[str, float]
    simulation: SimulationSummary
    terms: dict[str, float] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    explanation: tuple[str, ...] = ()
    reserve_elixir: float = 0.0
    emergency_override: bool = False

    def first_play(self) -> plays.Play | None:
        if not self.steps:
            return None
        step = self.steps[0]
        return plays.Play(step["hand_index"], step["tile_x"], step["tile_y"])

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "kind": self.kind,
            "steps": [
                {
                    "hand_index": step["hand_index"],
                    "card_key": step["card_key"],
                    "tile_x": step["tile_x"],
                    "tile_y": step["tile_y"],
                    "cost": step["cost"],
                    "delay": step["delay"],
                    "placement_reason": step["placement_reason"],
                }
                for step in self.steps
            ],
            "total_cost": self.total_cost,
            "score": round(self.score, 4),
            "terms": {
                key: round(value, 4) for key, value in self.terms.items()
            },
            "outcome": {
                key: round(value, 4) for key, value in self.outcome.items()
            },
            "delta_vs_do_nothing": {
                key: round(value, 4) for key, value in self.delta.items()
            },
            "simulation": self.simulation.to_dict(),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "explanation": list(self.explanation),
            "reserve_elixir": self.reserve_elixir,
            "emergency_override": self.emergency_override,
        }


def _evaluate_macro_plans(
    *,
    state: State,
    base_scenario: Scenario,
    baseline_outcome: dict[str, float],
    evaluated: Sequence[_EvaluatedCandidate],
    catalog: Catalog,
    settings: StrategySettings,
    weights: StrategyWeights,
    economy: BattleEconomy | None,
) -> list[MacroPlan]:
    """Simulate extended multi-play sequences with elixir regeneration.

    Uses the battle economy tracker to project elixir availability at each
    scheduled play time, applies reserve rules with emergency override,
    and scores with resource-efficiency and projected-waste terms.
    """
    macro_settings = settings.macro
    if (
        not macro_settings.enabled
        or macro_settings.max_plan_pairs < 1
        or len(evaluated) < 2
    ):
        return []

    # Get current elixir from economy tracker or fall back to screen reading.
    if economy is not None and economy.in_battle:
        current_elixir = economy.elixir_lower_bound
        elapsed = economy.model_elapsed
        timer_known = economy.timer_known
    else:
        current_elixir = float(state.elixir)
        elapsed = game_data.seconds_since_start(state.timer)
        timer_known = elapsed is not None

    if elapsed is None:
        elapsed = 0.0
        timer_known = False

    # Build list of affordable first plays (like two-card planning).
    def order(item: _EvaluatedCandidate) -> tuple[object, ...]:
        return (
            -item.record.score,
            item.record.label,
            item.record.hand_index
            if item.record.hand_index is not None
            else -1,
        )

    ordered = sorted(evaluated, key=order)
    best_per_hand: dict[int, _EvaluatedCandidate] = {}
    for item in ordered:
        hand_index = item.record.hand_index
        if hand_index is not None and hand_index not in best_per_hand:
            best_per_hand[hand_index] = item

    firsts = list(best_per_hand.values())
    firsts.sort(key=order)

    # For each first play, try to build a sequence of follow-up plays.
    plans: list[MacroPlan] = []
    assumptions = [
        "Macro planning uses economy tracker for elixir projections."
    ]
    limitations = []

    if not timer_known:
        limitations.append(
            "Battle timer not readable; macro elixir regeneration uses "
            "starting phase rates from the current elapsed estimate."
        )
    if economy is None or not economy.in_battle:
        limitations.append(
            "No economy tracker available; macro planning uses screen elixir "
            "only and cannot project regeneration."
        )

    # Determine emergency override: if opponent tower is low HP.
    left_enemy_hp = state.towers.left_enemy_princess.hp
    right_enemy_hp = state.towers.right_enemy_princess.hp
    emergency = False
    tower_max_hp = (
        game_data.tower_hitpoints("princess", settings.tower_level) or 1.0
    )
    if left_enemy_hp != UNKNOWN_HP and left_enemy_hp > 0:
        emergency = emergency or (
            left_enemy_hp / max(1.0, tower_max_hp)
            < macro_settings.emergency_override_threshold
        )
    if right_enemy_hp != UNKNOWN_HP and right_enemy_hp > 0:
        emergency = emergency or (
            right_enemy_hp / max(1.0, tower_max_hp)
            < macro_settings.emergency_override_threshold
        )
    if emergency:
        assumptions.append(
            "Emergency override active: opponent tower below "
            f"{macro_settings.emergency_override_threshold:.0%} HP; "
            "reserve elixir rule is suspended."
        )

    # For each first play, try to extend with follow-ups.
    for first in firsts:
        first_cost = first.cost
        first_elixir = current_elixir
        if first_elixir + 1e-9 < first_cost:
            continue

        # First play at delay 0.
        scenario = _add_card_to_scenario(
            base_scenario,
            first.card,
            first.info,
            first.placement.point,
            settings.own_level,
            delay=0.0,
            duration=macro_settings.horizon,
        )

        # Track the sequence.
        steps = [
            {
                "hand_index": first.record.hand_index,
                "card_key": first.card.name,
                "tile_x": first.placement.tile_x,
                "tile_y": first.placement.tile_y,
                "cost": first_cost,
                "delay": 0.0,
                "placement_reason": first.placement.reason,
            }
        ]
        total_cost = first_cost
        current_elixir_after_first = first_elixir - first_cost
        current_elapsed = elapsed
        # Hand indices already committed to the sequence, so a follow-up is
        # never played from the same physical hand slot twice.
        used_hand_indices: set[int] = set()
        if first.record.hand_index is not None:
            used_hand_indices.add(first.record.hand_index)

        # Try to add follow-up plays up to max_plan_depth.
        for _depth in range(1, macro_settings.max_plan_depth):
            # Wait for follow_up_delay to let elixir regenerate.
            follow_up_delay = settings.follow_up_delay
            next_elapsed = current_elapsed + follow_up_delay

            # Project elixir at next play time.
            if economy is not None and economy.in_battle:
                # Use economy model to project elixir with regeneration.
                model = economy.model
                projected_elixir, _ = model.advance(
                    current_elixir_after_first, current_elapsed, next_elapsed
                )
            else:
                # Fall back to game_data phase rates.
                projected_elixir = current_elixir_after_first
                # Simple phase-based regeneration (approximate).
                for phase_start, phase_end, rate in (
                    (0.0, 120.0, 2.8),
                    (120.0, 240.0, 1.4),
                    (240.0, 300.0, 0.9333333333333333),
                ):
                    if next_elapsed <= phase_start:
                        continue
                    gain_start = max(current_elapsed, phase_start)
                    gain_end = min(next_elapsed, phase_end)
                    if gain_end > gain_start:
                        projected_elixir += (gain_end - gain_start) / rate
                projected_elixir = min(projected_elixir, 10.0)

            # Apply reserve rule (unless emergency override).
            available_elixir = projected_elixir
            if not emergency:
                available_elixir = max(
                    0.0, projected_elixir - macro_settings.reserve_elixir
                )

            # Find best affordable follow-up from remaining hand.
            best_follow_up: _EvaluatedCandidate | None = None
            for candidate in ordered:
                if candidate.record.hand_index in used_hand_indices:
                    continue
                if candidate.cost <= available_elixir + 1e-9:
                    best_follow_up = candidate
                    break

            if best_follow_up is None:
                break

            # Add follow-up to sequence.
            scenario = _add_card_to_scenario(
                scenario,
                best_follow_up.card,
                best_follow_up.info,
                best_follow_up.placement.point,
                settings.own_level,
                delay=next_elapsed - elapsed,
                duration=macro_settings.horizon,
            )

            steps.append(
                {
                    "hand_index": best_follow_up.record.hand_index,
                    "card_key": best_follow_up.card.name,
                    "tile_x": best_follow_up.placement.tile_x,
                    "tile_y": best_follow_up.placement.tile_y,
                    "cost": best_follow_up.cost,
                    "delay": next_elapsed - elapsed,
                    "placement_reason": best_follow_up.placement.reason,
                }
            )
            total_cost += best_follow_up.cost
            if best_follow_up.record.hand_index is not None:
                used_hand_indices.add(best_follow_up.record.hand_index)
            current_elixir_after_first = projected_elixir - best_follow_up.cost
            current_elapsed = next_elapsed

            if len(steps) >= macro_settings.max_plan_depth:
                break

        if len(steps) < 2:
            continue

        # Simulate the full sequence.
        result = run_simulation(scenario, catalog=catalog)
        outcome = outcome_vector(result, elixir_spent=total_cost)
        delta = {
            key: outcome.get(key, 0.0) - baseline_outcome.get(key, 0.0)
            for key in outcome
        }

        # Score with macro weights.
        terms = score_terms(delta, cost=total_cost, weights=weights)

        # Add resource efficiency: damage per elixir spent.
        total_damage = delta.get("enemy_tower_damage", 0.0) + delta.get(
            "enemy_unit_damage", 0.0
        )
        resource_efficiency = total_damage / max(1.0, total_cost)
        terms["resource_efficiency"] = (
            resource_efficiency * macro_settings.weight_resource_efficiency
        )

        # Add projected waste penalty: elixir that will cap out.
        final_elixir = current_elixir_after_first
        if economy is not None and economy.in_battle:
            model = economy.model
            # Project waste over the macro horizon.
            _, projected_waste = model.advance(
                final_elixir, current_elapsed, elapsed + macro_settings.horizon
            )
        else:
            projected_waste = 0.0
        terms["projected_waste"] = (
            -projected_waste * macro_settings.weight_projected_waste
        )

        score = sum(terms.values())

        # Determine plan kind based on first placement reason.
        reason = first.placement.reason
        if reason.startswith("tactical_tank_behind_king"):
            kind = "tank_build_up"
        elif reason.startswith("tactical_pull_building"):
            kind = "pull_then_follow_up"
        elif reason.startswith("tactical_intercept"):
            kind = "intercept_then_follow_up"
        elif reason.startswith("tactical_spell_cluster"):
            kind = "spell_then_follow_up"
        else:
            kind = "macro_plan"

        label_parts = [
            f"{step['card_key']} at ({step['tile_x']}, {step['tile_y']})"
            for step in steps
        ]
        label = " + ".join(label_parts)

        explanation = [
            (
                f"Macro plan with {len(steps)} plays over "
                f"{steps[-1]['delay']:.1f}s (macro horizon {macro_settings.horizon:.1f}s)."
            ),
        ]
        if emergency:
            explanation.append(
                "Emergency override: reserve elixir rule suspended."
            )
        if macro_settings.weight_resource_efficiency > 0:
            explanation.append(
                f"Resource efficiency: {resource_efficiency:.1f} damage/elixir."
            )
        if macro_settings.weight_projected_waste > 0 and projected_waste > 0:
            explanation.append(
                f"Projected capacity waste: {projected_waste:.1f} elixir."
            )

        plans.append(
            MacroPlan(
                label=label,
                kind=kind,
                steps=tuple(steps),
                total_cost=total_cost,
                score=score,
                outcome=outcome,
                delta=delta,
                simulation=SimulationSummary.of(result),
                terms=terms,
                assumptions=tuple(assumptions),
                limitations=tuple(limitations),
                explanation=tuple(explanation),
                reserve_elixir=macro_settings.reserve_elixir
                if not emergency
                else 0.0,
                emergency_override=emergency,
            )
        )

    return sorted(plans, key=lambda plan: (-plan.score, plan.label))


class StrategyEngine:
    """Evaluates live battle states with the catalog and simulator."""

    def __init__(
        self,
        *,
        settings: StrategySettings | None = None,
        catalog: Catalog | None = None,
    ) -> None:
        self.settings = settings or StrategySettings()
        self.catalog = catalog or default_catalog()

    def evaluate(
        self, state: State, economy: BattleEconomy | None = None
    ) -> DecisionRecord:
        settings = self.settings
        catalog = self.catalog
        weights = settings.weights
        base_scenario, assumptions, limitations = _build_base_scenario(
            state, settings, catalog
        )
        limitations_list = list(limitations)
        if settings.tactical:
            assessment = assess_tactics(
                state,
                catalog=catalog,
                settings=settings.tactics,
                opponent_level=settings.opponent_level,
            )
            assumptions.extend(assessment.assumptions)
            for reason in assessment.limitations:
                if reason not in limitations_list:
                    limitations_list.append(reason)
        else:
            assessment = TacticalAssessment(
                situation="neutral",
                threats=(),
                pushes=(),
                clusters=(),
                assumptions=(),
                limitations=(),
                settings=settings.tactics.to_dict(),
            )
        baseline_result = run_simulation(base_scenario, catalog=catalog)
        baseline_outcome = outcome_vector(baseline_result, elixir_spent=0.0)
        baseline_terms = score_terms(
            dict.fromkeys(baseline_outcome, 0.0),
            cost=0.0,
            weights=weights,
        )
        for reason in baseline_result.incomplete_reasons:
            if reason not in limitations_list:
                limitations_list.append(reason)
        no_op = CandidateRecord(
            label="do_nothing",
            kind="no_op",
            hand_index=None,
            card_key=None,
            tile_x=None,
            tile_y=None,
            cost=0.0,
            score=0.0,
            outcome=baseline_outcome,
            delta=dict.fromkeys(baseline_outcome, 0.0),
            simulation=SimulationSummary.of(baseline_result),
            terms=baseline_terms,
            assumptions=tuple(assumptions),
            limitations=tuple(limitations_list),
            explanation=(
                f"Doing nothing is the baseline: score 0.0, ally tower damage {baseline_outcome['ally_tower_damage']} and enemy tower damage {baseline_outcome['enemy_tower_damage']} over {baseline_result.duration:.1f}s.",
            ),
        )
        evaluated: list[_EvaluatedCandidate] = []
        points = _candidate_points(state)
        left_dead = state.towers.left_enemy_princess.hp == 0
        right_dead = state.towers.right_enemy_princess.hp == 0
        affordable = plays.affordable_hand(state)
        for hand_index, card in affordable:
            cost = float(_card_min_cost(card))
            try:
                info = catalog.card(card.name)
            except CatalogError as error:
                limitations_list.append(
                    f"Card {card.name!r} is not in the catalog ({error}); "
                    "no candidate was simulated for it."
                )
                continue
            card_limitations = _card_limitations(card, info)
            for reason in card_limitations:
                if reason not in limitations_list:
                    limitations_list.append(reason)
            legal = {(int(x), int(y)) for x, y in plays.tiles_for(card, state)}
            tentative_placements = candidate_placements(
                target_anywhere=card.target_anywhere,
                points=points,
                left_enemy_princess_destroyed=left_dead,
                right_enemy_princess_destroyed=right_dead,
                max_candidates=max(1, settings.max_candidates_per_card),
            )
            tactical_placements: list[PlacementCandidate] = []
            if settings.tactical:
                spell = None
                if info.spell is not None:
                    try:
                        spell = catalog.spell_stats(
                            card.name, settings.own_level
                        )
                    except CatalogError:
                        spell = None
                tactical_placements = tactical_placements_for_card(
                    assessment,
                    card_info=info,
                    catalog=catalog,
                    level=settings.own_level,
                    legal_tiles=sorted(legal),
                    settings=settings.tactics,
                    spell=spell,
                )
            legal_placements: list[PlacementCandidate] = []
            seen_tiles: set[tuple[int, int]] = set()
            for placement in (
                *tactical_placements,
                *tentative_placements,
            ):
                tile = (placement.tile_x, placement.tile_y)
                if tile not in legal or tile in seen_tiles:
                    continue
                seen_tiles.add(tile)
                legal_placements.append(placement)
                if len(legal_placements) >= max(
                    1, settings.max_candidates_per_card
                ):
                    break
            if not legal_placements:
                legal_placements = [
                    PlacementCandidate(
                        x, y, tile_centre(x, y), "legal_fallback"
                    )
                    for x, y in sorted(legal)[
                        : settings.max_candidates_per_card
                    ]
                ]
            for placement in legal_placements:
                scenario = _scenario_for_candidate(
                    base_scenario,
                    card,
                    info,
                    placement.point,
                    settings.own_level,
                )
                result = run_simulation(scenario, catalog=catalog)
                outcome = outcome_vector(result, elixir_spent=cost)
                delta = {
                    key: outcome.get(key, 0.0) - baseline_outcome.get(key, 0.0)
                    for key in outcome
                }
                terms = score_terms(delta, cost=cost, weights=weights)
                score = sum(terms.values())
                candidate_limitations = tuple(
                    dict.fromkeys(
                        (*card_limitations, *result.incomplete_reasons)
                    )
                )
                for reason in candidate_limitations:
                    if reason not in limitations_list:
                        limitations_list.append(reason)
                label = (
                    f"{card.name} at ({placement.tile_x}, {placement.tile_y})"
                )
                record = CandidateRecord(
                    label=label,
                    kind=(
                        "spell"
                        if info.spell is not None
                        else (
                            "building"
                            if info.card_type == "building"
                            else "troop"
                        )
                    ),
                    hand_index=hand_index,
                    card_key=card.name,
                    tile_x=placement.tile_x,
                    tile_y=placement.tile_y,
                    cost=cost,
                    score=score,
                    outcome=outcome,
                    delta=delta,
                    simulation=SimulationSummary.of(result),
                    terms=terms,
                    assumptions=tuple(assumptions),
                    limitations=candidate_limitations,
                    explanation=(),
                    placement_reason=placement.reason,
                )
                record_with_explanation = CandidateRecord(
                    **{
                        **record.__dict__,
                        "explanation": _candidate_explanation(
                            record, baseline_outcome
                        ),
                    }
                )
                evaluated.append(
                    _EvaluatedCandidate(
                        record=record_with_explanation,
                        card=card,
                        info=info,
                        placement=placement,
                        cost=cost,
                    )
                )

        ranked = sorted(
            (item.record for item in evaluated),
            key=lambda item: (
                -item.score,
                item.label,
                item.hand_index if item.hand_index is not None else -1,
            ),
        )
        best_single = ranked[0] if ranked and ranked[0].score > 1e-9 else None
        plans = _evaluate_plans(
            state=state,
            base_scenario=base_scenario,
            baseline_outcome=baseline_outcome,
            evaluated=evaluated,
            catalog=catalog,
            settings=settings,
            weights=weights,
        )
        best_plan = plans[0] if plans and plans[0].score > 1e-9 else None

        # Macro planning (extended multi-play sequences with elixir regeneration).
        macro_plans = _evaluate_macro_plans(
            state=state,
            base_scenario=base_scenario,
            baseline_outcome=baseline_outcome,
            evaluated=evaluated,
            catalog=catalog,
            settings=settings,
            weights=weights,
            economy=economy,
        )
        best_macro_plan = (
            macro_plans[0]
            if macro_plans and macro_plans[0].score > 1e-9
            else None
        )
        for reason in best_macro_plan.limitations if best_macro_plan else ():
            if reason not in limitations_list:
                limitations_list.append(reason)

        chosen: CandidateRecord | None = None
        chosen_plan: TacticalPlan | None = None
        chosen_macro_plan: MacroPlan | None = None
        # A plan is only allowed to drive the choice when no single card
        # already pays for itself. This keeps a clear single play intact
        # and uses planning for genuine combinations (for example a pull
        # whose value only appears once the damage dealer follows up).
        # Macro plans are considered after two-card plans.
        if best_single is not None:
            chosen = best_single
        elif best_plan is not None:
            chosen = next(
                (
                    item.record
                    for item in evaluated
                    if item.record.hand_index == best_plan.first_hand_index
                    and item.record.tile_x == best_plan.first_tile_x
                    and item.record.tile_y == best_plan.first_tile_y
                ),
                None,
            )
            if chosen is not None:
                chosen_plan = best_plan
                for reason in best_plan.limitations:
                    if reason not in limitations_list:
                        limitations_list.append(reason)
        elif best_macro_plan is not None:
            chosen = next(
                (
                    item.record
                    for item in evaluated
                    if item.record.hand_index
                    == best_macro_plan.steps[0]["hand_index"]
                    and item.record.tile_x
                    == best_macro_plan.steps[0]["tile_x"]
                    and item.record.tile_y
                    == best_macro_plan.steps[0]["tile_y"]
                ),
                None,
            )
            if chosen is not None:
                chosen_macro_plan = best_macro_plan
                for reason in best_macro_plan.limitations:
                    if reason not in limitations_list:
                        limitations_list.append(reason)

        explanation: list[str] = [
            f"Compared {len(ranked)} candidate placements against doing nothing over {settings.horizon:.1f}s ({baseline_result.duration:.1f}s simulated, {baseline_result.ticks} ticks)."
        ]
        if chosen_plan is not None:
            assert chosen is not None
            explanation.append(
                f"Chose the first play of plan {chosen_plan.label} "
                f"(plan score {chosen_plan.score:+.2f}; this card alone "
                f"scores {chosen.score:+.2f})."
            )
            explanation.extend(chosen_plan.explanation)
            other_plans = [plan for plan in plans if plan is not chosen_plan]
            if other_plans:
                explanation.append(
                    f"Next best plan: {other_plans[0].label} with "
                    f"{other_plans[0].score:+.2f}."
                )
        elif chosen_macro_plan is not None:
            assert chosen is not None
            explanation.append(
                f"Chose the first play of macro plan {chosen_macro_plan.label} "
                f"(plan score {chosen_macro_plan.score:+.2f}; this card alone "
                f"scores {chosen.score:+.2f})."
            )
            explanation.extend(chosen_macro_plan.explanation)
            other_macro = [
                p for p in macro_plans if p is not chosen_macro_plan
            ]
            if other_macro:
                explanation.append(
                    f"Next best macro plan: {other_macro[0].label} with "
                    f"{other_macro[0].score:+.2f}."
                )
        elif chosen is not None:
            explanation.extend(chosen.explanation)
            if len(ranked) > 1:
                explanation.append(
                    f"Next best: {ranked[1].label} with "
                    f"{ranked[1].score:+.2f}."
                )
        else:
            explanation.append(
                "Doing nothing scored 0.00; no candidate play produced a "
                "positive calculated improvement."
            )
            if plans:
                explanation.append(
                    f"The best two-card plan scored {plans[0].score:+.2f}; "
                    "no plan beat doing nothing."
                )
            if macro_plans:
                explanation.append(
                    f"The best macro plan scored {macro_plans[0].score:+.2f}; "
                    "no plan beat doing nothing."
                )
        if settings.tactical and (
            assessment.threats
            or assessment.clusters
            or assessment.situation != "neutral"
        ):
            push_text = (
                f", {len(assessment.pushes)} recognised push(es)"
                if assessment.pushes
                else ""
            )
            explanation.append(
                f"Tactical assessment: {assessment.situation}; "
                f"{len(assessment.threats)} resolved enemy unit(s)"
                f"{push_text}, {len(assessment.clusters)} spell "
                "cluster(s)."
            )
        if limitations_list:
            explanation.append(
                "Calculation limitations: "
                + "; ".join(limitations_list[:5])
                + (" ..." if len(limitations_list) > 5 else "")
            )
        decision_basis = (
            "macro_plan"
            if chosen_macro_plan is not None
            else (
                "plan"
                if chosen_plan is not None
                else ("candidate" if chosen is not None else "none")
            )
        )
        return DecisionRecord(
            chosen=chosen,
            no_op=no_op,
            candidates=tuple(ranked),
            horizon=settings.horizon,
            dt=settings.dt,
            elixir=state.elixir,
            weights=weights.as_dict(),
            assumptions=tuple(dict.fromkeys(assumptions)),
            limitations=tuple(limitations_list),
            explanation=tuple(explanation),
            settings=settings.to_dict(),
            chosen_plan=chosen_plan,
            plans=tuple(plans),
            tactics=assessment.to_dict() if settings.tactical else {},
            decision_basis=decision_basis,
            chosen_macro_plan=chosen_macro_plan,
            macro_plans=tuple(macro_plans),
        )


_TOP_LEVEL_KEYS = frozenset(
    {"allies", "enemies", "towers", "spells", "duration", "dt"}
)
_REQUEST_KEYS = frozenset(
    {
        "side",
        "card",
        "unit",
        "point",
        "tile",
        "tile_x",
        "tile_y",
        "level",
        "count",
        "hp",
        "shield_hp",
        "already_deployed",
        "delay",
    }
)
_SPELL_KEYS = frozenset(
    {
        "side",
        "card",
        "point",
        "tile",
        "tile_x",
        "tile_y",
        "level",
        "delay",
    }
)
_TOWER_KEYS = frozenset({"name", "hp", "level", "active"})


def _mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ScenarioError(f"{context} must be an object")
    for key in value:
        if not isinstance(key, str):
            raise ScenarioError(f"{context} keys must be strings")
    return value


def _check_keys(
    item: Mapping[str, object],
    allowed: frozenset[str],
    context: str,
) -> None:
    unknown = sorted(set(item) - allowed)
    if unknown:
        raise ScenarioError(
            f"{context}: unknown field(s) {', '.join(unknown)}"
        )


def _finite_number(
    value: object,
    context: str,
    *,
    integer: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScenarioError(f"{context} must be a number")
    if not math.isfinite(value):
        raise ScenarioError(f"{context} must be finite")
    if integer and int(value) != value:
        raise ScenarioError(f"{context} must be an integer")
    return float(value)


def _integer_in_range(
    value: object,
    context: str,
    *,
    minimum: int,
    maximum: int,
) -> int:
    number = _finite_number(value, context, integer=True)
    if not minimum <= number <= maximum:
        raise ScenarioError(
            f"{context} must be between {minimum} and {maximum}"
        )
    return int(number)


def _side(value: object, context: str) -> Side:
    if not isinstance(value, str) or value not in {
        Side.ALLY.value,
        Side.ENEMY.value,
    }:
        raise ScenarioError(f"{context} must be 'ally' or 'enemy'")
    return Side(value)


def _point(item: Mapping[str, object], context: str) -> Point:
    if "point" in item:
        raw = item["point"]
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise ScenarioError(
                f"{context}.point must be [x, y] in arena tiles"
            )
        if len(raw) != 2:
            raise ScenarioError(
                f"{context}.point must be [x, y] in arena tiles"
            )
        x = _finite_number(raw[0], f"{context}.point[0]")
        y = _finite_number(raw[1], f"{context}.point[1]")
        if not (0.0 <= x <= WIDTH and 0.0 <= y <= HEIGHT):
            raise ScenarioError(
                f"{context}.point must be inside the {WIDTH:g}x{HEIGHT:g} "
                "arena"
            )
        return (x, y)
    if "tile" in item:
        raw_tile = item["tile"]
        if not isinstance(raw_tile, Sequence) or isinstance(
            raw_tile, (str, bytes)
        ):
            raise ScenarioError(f"{context}.tile must be [x, y]")
        if len(raw_tile) != 2:
            raise ScenarioError(f"{context}.tile must be [x, y]")
        tile_x = _integer_in_range(
            raw_tile[0], f"{context}.tile[0]", minimum=0, maximum=MAX_TILE_X
        )
        tile_y = _integer_in_range(
            raw_tile[1], f"{context}.tile[1]", minimum=0, maximum=MAX_TILE_Y
        )
        return tile_centre(tile_x, tile_y)
    if "tile_x" in item or "tile_y" in item:
        if "tile_x" not in item or "tile_y" not in item:
            raise ScenarioError(
                f"{context}: tile_x and tile_y must be given together"
            )
        tile_x = _integer_in_range(
            item["tile_x"],
            f"{context}.tile_x",
            minimum=0,
            maximum=MAX_TILE_X,
        )
        tile_y = _integer_in_range(
            item["tile_y"],
            f"{context}.tile_y",
            minimum=0,
            maximum=MAX_TILE_Y,
        )
        return tile_centre(tile_x, tile_y)
    raise ScenarioError(f"{context}: point, tile or tile_x/tile_y is required")


def _optional_number(
    item: Mapping[str, object],
    name: str,
    context: str,
    *,
    minimum: float,
    strict: bool = False,
) -> float | None:
    if item.get(name) is None:
        return None
    value = _finite_number(item[name], f"{context}.{name}")
    if value < minimum or (strict and value == minimum):
        comparison = ">" if strict else ">="
        raise ScenarioError(
            f"{context}.{name} must be {comparison} {minimum:g}"
        )
    return value


def scenario_from_dict(data: Mapping[str, object]) -> Scenario:
    """Build a validated simulator Scenario from JSON-like form.

    Structural errors raise ScenarioError naming the offending field. Card
    and unit ids that are well-formed but unknown to the catalog are left to
    the simulator, which reports them in ``incomplete_reasons``.
    """
    root = _mapping(data, "scenario")
    _check_keys(root, _TOP_LEVEL_KEYS, "scenario")

    def request(raw: object, default_side: Side, context: str) -> SpawnRequest:
        item = _mapping(raw, context)
        _check_keys(item, _REQUEST_KEYS, context)
        side = default_side
        if "side" in item:
            side = _side(item["side"], f"{context}.side")
            if side is not default_side:
                raise ScenarioError(
                    f"{context}.side conflicts with the "
                    f"{default_side.value!r} list it is in"
                )
        card = item.get("card")
        if not isinstance(card, str) or not card:
            raise ScenarioError(f"{context}.card is required")
        unit = item.get("unit")
        if not isinstance(unit, str) or not unit:
            raise ScenarioError(f"{context}.unit is required")
        level = _integer_in_range(
            item.get("level", 11), f"{context}.level", minimum=1, maximum=99
        )
        count: int | None = None
        if item.get("count") is not None:
            count = _integer_in_range(
                item["count"],
                f"{context}.count",
                minimum=1,
                maximum=1000,
            )
        hp = _optional_number(item, "hp", context, minimum=0, strict=True)
        shield = _optional_number(item, "shield_hp", context, minimum=0)
        deployed = item.get("already_deployed", False)
        if not isinstance(deployed, bool):
            raise ScenarioError(
                f"{context}.already_deployed must be true or false"
            )
        delay = _finite_number(item.get("delay", 0.0), f"{context}.delay")
        if delay < 0:
            raise ScenarioError(f"{context}.delay must be >= 0")
        return SpawnRequest(
            side=side,
            card_key=card,
            unit_key=unit,
            point=_point(item, context),
            level=level,
            count=count,
            hp=hp,
            shield_hp=shield,
            already_deployed=deployed,
            delay=delay,
        )

    def request_list(
        value: object, default_side: Side, context: str
    ) -> tuple[SpawnRequest, ...]:
        if value is None:
            return ()
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise ScenarioError(f"{context} must be a list")
        return tuple(
            request(raw, default_side, f"{context}[{index}]")
            for index, raw in enumerate(value)
        )

    towers: list[TowerSetup] = []
    towers_raw = root.get("towers", ())
    if isinstance(towers_raw, Mapping):
        tower_items: list[tuple[str, object]] = [
            (str(name), raw) for name, raw in towers_raw.items()
        ]
    elif isinstance(towers_raw, Sequence) and not isinstance(
        towers_raw, (str, bytes)
    ):
        tower_items = []
        for index, raw in enumerate(towers_raw):
            item = _mapping(raw, f"scenario.towers[{index}]")
            name = item.get("name")
            if not isinstance(name, str):
                raise ScenarioError(
                    f"scenario.towers[{index}].name is required"
                )
            tower_items.append((name, raw))
    elif towers_raw is None:
        tower_items = []
    else:
        raise ScenarioError("scenario.towers must be an object or a list")

    seen_towers: set[str] = set()
    for name, raw in tower_items:
        context = f"scenario.towers.{name}"
        if name not in TOWER_CENTRES:
            raise ScenarioError(f"{context}: unknown tower name")
        if name in seen_towers:
            raise ScenarioError(f"{context}: duplicate tower")
        seen_towers.add(name)
        if isinstance(raw, Mapping):
            item = _mapping(raw, context)
            _check_keys(item, _TOWER_KEYS, context)
            if "name" in item and item["name"] != name:
                raise ScenarioError(
                    f"{context}.name must match the tower's key {name!r}"
                )
            hp = _optional_number(item, "hp", context, minimum=0)
            level = _integer_in_range(
                item.get("level", 11),
                f"{context}.level",
                minimum=1,
                maximum=99,
            )
            active = item.get("active")
            if active is not None and not isinstance(active, bool):
                raise ScenarioError(
                    f"{context}.active must be true, false or null"
                )
        else:
            hp = _optional_number({"hp": raw}, "hp", context, minimum=0)
            level = 11
            active = None
        towers.append(TowerSetup(name=name, hp=hp, level=level, active=active))

    spells: list[SpellCast] = []
    spells_raw = root.get("spells", ())
    if spells_raw is None:
        spell_items: tuple[object, ...] = ()
    elif isinstance(spells_raw, Sequence) and not isinstance(
        spells_raw, (str, bytes)
    ):
        spell_items = tuple(spells_raw)
    else:
        raise ScenarioError("scenario.spells must be a list")
    for index, raw in enumerate(spell_items):
        context = f"scenario.spells[{index}]"
        item = _mapping(raw, context)
        _check_keys(item, _SPELL_KEYS, context)
        card = item.get("card")
        if not isinstance(card, str) or not card:
            raise ScenarioError(f"{context}.card is required")
        level = _integer_in_range(
            item.get("level", 11), f"{context}.level", minimum=1, maximum=99
        )
        delay = _finite_number(item.get("delay", 0.0), f"{context}.delay")
        if delay < 0:
            raise ScenarioError(f"{context}.delay must be >= 0")
        spells.append(
            SpellCast(
                side=_side(item.get("side", "ally"), f"{context}.side"),
                card_key=card,
                point=_point(item, context),
                level=level,
                delay=delay,
            )
        )

    duration = _finite_number(root.get("duration", 8.0), "scenario.duration")
    if duration <= 0:
        raise ScenarioError("scenario.duration must be positive")
    dt = _finite_number(root.get("dt", 0.05), "scenario.dt")
    if dt <= 0:
        raise ScenarioError("scenario.dt must be positive")
    return Scenario(
        allies=request_list(
            root.get("allies", ()), Side.ALLY, "scenario.allies"
        ),
        enemies=request_list(
            root.get("enemies", ()), Side.ENEMY, "scenario.enemies"
        ),
        towers=tuple(towers),
        spells=tuple(spells),
        duration=duration,
        dt=dt,
    )


__all__ = [
    "CandidateRecord",
    "DecisionRecord",
    "ScenarioError",
    "SimulationSummary",
    "StrategyEngine",
    "StrategySettings",
    "StrategyWeights",
    "outcome_vector",
    "scenario_from_dict",
    "score_delta",
    "score_terms",
]

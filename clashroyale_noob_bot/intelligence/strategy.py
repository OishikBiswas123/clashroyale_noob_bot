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

if TYPE_CHECKING:
    from clashroyale_noob_bot.game.cards import Card
    from clashroyale_noob_bot.game.state import State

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
class StrategySettings:
    own_level: int = 11
    opponent_level: int = 11
    tower_level: int = 11
    horizon: float = 4.0
    dt: float = 0.1
    max_candidates_per_card: int = 8
    weights: StrategyWeights = field(default_factory=StrategyWeights)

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
        return cls(
            own_level=int(_number(values, "own_level", 11, integer=True)),
            opponent_level=int(
                _number(values, "opponent_level", 11, integer=True)
            ),
            tower_level=int(_number(values, "tower_level", 11, integer=True)),
            horizon=_number(values, "horizon", 4.0),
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
    settings: dict[str, object] = field(default_factory=dict)

    @property
    def chosen_card(self) -> str | None:
        return None if self.chosen is None else self.chosen.card_key

    @property
    def chosen_score(self) -> float:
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
            "chosen_card": self.chosen_card,
            "chosen_score": round(self.chosen_score, 4),
            "chosen": None if self.chosen is None else self.chosen.to_dict(),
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


def _scenario_for_candidate(
    base: Scenario,
    card: Card,
    info: CardInfo,
    point: Point,
    level: int,
) -> Scenario:
    if info.spell is not None:
        cast = SpellCast(
            side=Side.ALLY,
            card_key=card.name,
            point=point,
            level=level,
        )
        return Scenario(
            allies=base.allies,
            enemies=base.enemies,
            towers=base.towers,
            spells=(*base.spells, cast),
            duration=base.duration,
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
        )
        for unit_key, count in _card_spawns(info)
    )
    return Scenario(
        allies=(*base.allies, *requests),
        enemies=base.enemies,
        towers=base.towers,
        spells=base.spells,
        duration=base.duration,
        dt=base.dt,
    )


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

    def evaluate(self, state: State) -> DecisionRecord:
        settings = self.settings
        catalog = self.catalog
        weights = settings.weights
        base_scenario, assumptions, limitations = _build_base_scenario(
            state, settings, catalog
        )
        baseline_result = run_simulation(base_scenario, catalog=catalog)
        baseline_outcome = outcome_vector(baseline_result, elixir_spent=0.0)
        baseline_terms = score_terms(
            dict.fromkeys(baseline_outcome, 0.0),
            cost=0.0,
            weights=weights,
        )
        limitations_list = list(limitations)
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
        candidates: list[CandidateRecord] = [no_op]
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
            placements = candidate_placements(
                target_anywhere=card.target_anywhere,
                points=points,
                left_enemy_princess_destroyed=left_dead,
                right_enemy_princess_destroyed=right_dead,
                max_candidates=max(1, settings.max_candidates_per_card),
            )
            legal = {(int(x), int(y)) for x, y in plays.tiles_for(card, state)}
            legal_placements: list[PlacementCandidate] = [
                placement
                for placement in placements
                if (placement.tile_x, placement.tile_y) in legal
            ]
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
                )
                record_with_explanation = CandidateRecord(
                    **{
                        **record.__dict__,
                        "explanation": _candidate_explanation(
                            record, baseline_outcome
                        ),
                    }
                )
                candidates.append(record_with_explanation)

        ranked = sorted(
            candidates[1:],
            key=lambda item: (
                -item.score,
                item.label,
                item.hand_index if item.hand_index is not None else -1,
            ),
        )
        chosen = ranked[0] if ranked and ranked[0].score > 1e-9 else None
        explanation: list[str] = [
            f"Compared {len(ranked)} candidate placements against doing nothing over {settings.horizon:.1f}s ({baseline_result.duration:.1f}s simulated, {baseline_result.ticks} ticks)."
        ]
        if chosen is not None:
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
        if limitations_list:
            explanation.append(
                "Calculation limitations: "
                + "; ".join(limitations_list[:5])
                + (" ..." if len(limitations_list) > 5 else "")
            )
        return DecisionRecord(
            chosen=chosen,
            no_op=no_op,
            candidates=tuple(ranked),
            horizon=settings.horizon,
            dt=settings.dt,
            elixir=state.elixir,
            weights=weights.as_dict(),
            assumptions=tuple(assumptions),
            limitations=tuple(limitations_list),
            explanation=tuple(explanation),
            settings=settings.to_dict(),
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

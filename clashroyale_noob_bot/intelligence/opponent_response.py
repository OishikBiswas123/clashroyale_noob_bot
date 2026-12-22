"""Bounded opponent-response prediction.

The calculation engine simulates what *we* might do, but an opponent's reply
erodes the value of our play: a spell on our cluster, a counter unit at the
bridge, a building pulling our tank away. This module predicts the responses
the opponent *could* afford and execute within a bounded horizon, based on
their elixir upper bound and known deck/cycle belief.

Everything here is a bounded prediction, not an observation of the opponent's
hand or intent. Only cards the opponent's elixir upper bound can afford are
considered, each with a bounded set of placements, and every result carries
explicit assumptions and limitations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

from clashroyale_noob_bot.intelligence import mechanics
from clashroyale_noob_bot.intelligence.arena import (
    ENEMY_HALF_BOTTOM,
    PlacementCandidate,
    Point,
    all_tiles,
    tile_centre,
)
from clashroyale_noob_bot.intelligence.catalog import (
    CardInfo,
    Catalog,
    CatalogError,
)
from clashroyale_noob_bot.intelligence.economy import (
    BattleEconomy,
    ElixirModel,
    OpponentRead,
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
    from collections.abc import Sequence

    from clashroyale_noob_bot.game.cards import Card
    from clashroyale_noob_bot.game.state import State
    from clashroyale_noob_bot.intelligence.tactics import TacticalAssessment

DEFAULT_REACTION_DELAY = 1.0
"""Seconds the opponent needs to react to our play before responding."""


@dataclass(frozen=True)
class OpponentResponseSettings:
    """Explicit, tunable bounds for opponent-response prediction."""

    enabled: bool = True
    """Whether to predict opponent responses at all."""
    horizon: float = 20.0
    """Seconds ahead to look for an opponent response."""
    max_responses: int = 6
    """At most this many distinct opponent responses are reported."""
    max_placements_per_card: int = 4
    """At most this many placement tiles are simulated per opponent card."""
    elixir_buffer: float = 1.0
    """Don't treat the opponent as able to spend down to zero elixir."""
    min_confidence: float = 0.25
    """Opponent belief confidence must meet this to predict responses."""
    consider_spells: bool = True
    """Whether to predict enemy spell responses on our unit cluster."""
    consider_buildings: bool = True
    """Whether to predict enemy building responses (pull, defensive building)."""
    reaction_delay: float = DEFAULT_REACTION_DELAY
    """Seconds before the opponent can react to our play."""
    ally_tower_damage_weight: float = 1.0
    our_unit_damage_weight: float = 0.1
    our_units_killed_weight: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("opponent_response.enabled must be true or false")
        if not math.isfinite(self.horizon) or self.horizon <= 0:
            raise ValueError("opponent_response.horizon must be positive")
        if self.max_responses < 1:
            raise ValueError("opponent_response.max_responses must be >= 1")
        if self.max_placements_per_card < 1:
            raise ValueError(
                "opponent_response.max_placements_per_card must be >= 1"
            )
        if not math.isfinite(self.elixir_buffer) or self.elixir_buffer < 0:
            raise ValueError("opponent_response.elixir_buffer must be >= 0")
        if not math.isfinite(self.min_confidence) or not (
            0 <= self.min_confidence <= 1
        ):
            raise ValueError(
                "opponent_response.min_confidence must be between 0 and 1"
            )
        if not math.isfinite(self.reaction_delay) or self.reaction_delay < 0:
            raise ValueError(
                "opponent_response.reaction_delay must be non-negative"
            )
        for name in (
            "ally_tower_damage_weight",
            "our_unit_damage_weight",
            "our_units_killed_weight",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"opponent_response.{name} must be finite and non-negative"
                )

    @classmethod
    def from_dict(
        cls, values: Mapping[str, object]
    ) -> OpponentResponseSettings:
        def number(name: str, default: float) -> float:
            raw = values.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(
                    f"Opponent response setting {name} must be a number"
                )
            return float(raw)

        def count(name: str, default: int) -> int:
            raw = values.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(
                    f"Opponent response setting {name} must be a number"
                )
            if int(raw) != raw:
                raise ValueError(
                    f"Opponent response setting {name} must be an integer"
                )
            return int(raw)

        def flag(name: str, default: bool) -> bool:
            raw = values.get(name, default)
            if not isinstance(raw, bool):
                raise ValueError(
                    f"Opponent response setting {name} must be true or false"
                )
            return raw

        return cls(
            enabled=flag("enabled", True),
            horizon=number("horizon", 20.0),
            max_responses=count("max_responses", 6),
            max_placements_per_card=count("max_placements_per_card", 4),
            elixir_buffer=number("elixir_buffer", 1.0),
            min_confidence=number("min_confidence", 0.25),
            consider_spells=flag("consider_spells", True),
            consider_buildings=flag("consider_buildings", True),
            reaction_delay=number("reaction_delay", DEFAULT_REACTION_DELAY),
            ally_tower_damage_weight=number("ally_tower_damage_weight", 1.0),
            our_unit_damage_weight=number("our_unit_damage_weight", 0.1),
            our_units_killed_weight=number("our_units_killed_weight", 0.5),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "horizon": self.horizon,
            "max_responses": self.max_responses,
            "max_placements_per_card": self.max_placements_per_card,
            "elixir_buffer": self.elixir_buffer,
            "min_confidence": self.min_confidence,
            "consider_spells": self.consider_spells,
            "consider_buildings": self.consider_buildings,
            "reaction_delay": self.reaction_delay,
            "ally_tower_damage_weight": self.ally_tower_damage_weight,
            "our_unit_damage_weight": self.our_unit_damage_weight,
            "our_units_killed_weight": self.our_units_killed_weight,
        }


@dataclass(frozen=True)
class OurPlay:
    """The play we are considering, passed to the response predictor."""

    card: Card
    info: CardInfo
    point: Point
    cost: float
    delay: float = 0.0
    unit_key: str | None = None
    is_spell: bool = False


@dataclass(frozen=True)
class OpponentResponse:
    """One bounded prediction of an opponent response to our play."""

    card_key: str
    unit_key: str | None
    placement: PlacementCandidate | None
    cost: float
    delay: float
    elixir_required: float
    affordable: bool
    in_hand: bool
    in_hand_probability: float | None
    # Simulated effect of the opponent response vs our play alone.
    ally_tower_damage_inflicted: float
    our_unit_damage_taken: float
    our_units_killed: int
    towers_threatened: tuple[str, ...]
    threat_score: float
    confidence: float
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "card_key": self.card_key,
            "unit_key": self.unit_key,
            "placement": (
                None
                if self.placement is None
                else {
                    "tile_x": self.placement.tile_x,
                    "tile_y": self.placement.tile_y,
                    "point": list(self.placement.point),
                    "reason": self.placement.reason,
                }
            ),
            "cost": round(self.cost, 4),
            "delay": round(self.delay, 4),
            "elixir_required": round(self.elixir_required, 4),
            "affordable": self.affordable,
            "in_hand": self.in_hand,
            "in_hand_probability": (
                None
                if self.in_hand_probability is None
                else round(self.in_hand_probability, 4)
            ),
            "ally_tower_damage_inflicted": round(
                self.ally_tower_damage_inflicted, 4
            ),
            "our_unit_damage_taken": round(self.our_unit_damage_taken, 4),
            "our_units_killed": self.our_units_killed,
            "towers_threatened": list(self.towers_threatened),
            "threat_score": round(self.threat_score, 4),
            "confidence": round(self.confidence, 4),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class OpponentResponseResult:
    """The bounded set of predicted opponent responses."""

    responses: tuple[OpponentResponse, ...]
    best_response: OpponentResponse | None
    evaluated_count: int
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "responses": [r.to_dict() for r in self.responses],
            "best_response": None
            if self.best_response is None
            else self.best_response.to_dict(),
            "evaluated_count": self.evaluated_count,
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
        }


def _enemy_side_tiles() -> list[tuple[int, int]]:
    """Enemy-side placement tiles (below the river)."""
    return [tile for tile in all_tiles() if tile[1] >= ENEMY_HALF_BOTTOM]


def _nearest_tiles(
    point: Point,
    tiles: Sequence[tuple[int, int]],
    *,
    radius: float,
    limit: int,
) -> list[PlacementCandidate]:
    """The ``limit`` closest legal tiles to ``point`` within ``radius``."""
    nearby: list[tuple[float, int, int]] = []
    for tile_x, tile_y in tiles:
        centre = tile_centre(tile_x, tile_y)
        distance = mechanics.distance_between(centre, point)
        if distance <= radius + 1e-9:
            nearby.append((distance, tile_x, tile_y))
    nearby.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        PlacementCandidate(
            x, y, tile_centre(x, y), "opponent_response_placement"
        )
        for _, x, y in nearby[:limit]
    ]


def _response_placements(
    *,
    point: Point,
    settings: OpponentResponseSettings,
    is_spell: bool,
) -> list[PlacementCandidate]:
    """Bounded placement tiles for an opponent response near ``point``.

    Enemy troops and buildings must be placed on the enemy side of the river
    and walk up to intercept our unit. Enemy spells target anywhere, so they
    are placed on our unit cluster regardless of side.
    """
    radius = 6.0
    if is_spell:
        return _nearest_tiles(
            point,
            all_tiles(),
            radius=radius,
            limit=settings.max_placements_per_card,
        )
    return _nearest_tiles(
        point,
        _enemy_side_tiles(),
        radius=radius,
        limit=settings.max_placements_per_card,
    )


def _card_is_spell(info: CardInfo) -> bool:
    return info.spell is not None


def _base_scenario_from_state(
    state: State,
    catalog: Catalog,
    *,
    own_level: int,
    opponent_level: int,
) -> Scenario:
    """Build a :class:`Scenario` from the currently observed battle state.

    Existing ally and enemy units are spawned already deployed at their
    observed positions so the simulator continues their movement; towers are
    seeded with their observed hit points.
    """
    towers: list[TowerSetup] = []
    for name in (
        "left_ally_princess",
        "right_ally_princess",
        "ally_king",
        "left_enemy_princess",
        "right_enemy_princess",
        "enemy_king",
    ):
        tower = getattr(state.towers, name, None)
        hp = (
            float(tower.hp)
            if tower is not None and math.isfinite(tower.hp)
            else None
        )
        towers.append(TowerSetup(name=name, hp=hp, level=opponent_level))

    allies: list[SpawnRequest] = []
    enemies: list[SpawnRequest] = []
    for detection in state.allies:
        unit_key = detection.unit.name.lower()
        allies.append(
            SpawnRequest(
                side=Side.ALLY,
                card_key=detection.unit.name.lower(),
                unit_key=unit_key,
                point=tile_centre(
                    detection.position.tile_x, detection.position.tile_y
                ),
                level=own_level,
                already_deployed=True,
                delay=0.0,
            )
        )
    for detection in state.enemies:
        unit_key = detection.unit.name.lower()
        enemies.append(
            SpawnRequest(
                side=Side.ENEMY,
                card_key=detection.unit.name.lower(),
                unit_key=unit_key,
                point=tile_centre(
                    detection.position.tile_x, detection.position.tile_y
                ),
                level=opponent_level,
                already_deployed=True,
                delay=0.0,
            )
        )
    return Scenario(
        allies=tuple(allies),
        enemies=tuple(enemies),
        towers=tuple(towers),
        spells=(),
        duration=8.0,
        dt=0.05,
    )


def _add_our_play(
    base: Scenario,
    our_play: OurPlay,
    level: int,
) -> Scenario:
    if our_play.is_spell:
        cast = SpellCast(
            side=Side.ALLY,
            card_key=our_play.card.name,
            point=our_play.point,
            level=level,
            delay=our_play.delay,
        )
        return Scenario(
            allies=base.allies,
            enemies=base.enemies,
            towers=base.towers,
            spells=(*base.spells, cast),
            duration=base.duration,
            dt=base.dt,
        )
    try:
        spawns = [
            SpawnRequest(
                side=Side.ALLY,
                card_key=our_play.card.name,
                unit_key=unit_key,
                point=our_play.point,
                level=level,
                count=count,
                delay=our_play.delay,
            )
            for unit_key, count in _card_spawns(our_play.info)
        ]
    except Exception:  # pragma: no cover - defensive, catalog data drives this
        spawns = []
    return Scenario(
        allies=(*base.allies, *spawns),
        enemies=base.enemies,
        towers=base.towers,
        spells=base.spells,
        duration=base.duration,
        dt=base.dt,
    )


def _add_opponent_response(
    base: Scenario,
    card_key: str,
    unit_key: str | None,
    point: Point,
    level: int,
    *,
    delay: float,
    is_spell: bool,
    count: int = 1,
) -> Scenario:
    if is_spell:
        cast = SpellCast(
            side=Side.ENEMY,
            card_key=card_key,
            point=point,
            level=level,
            delay=delay,
        )
        return Scenario(
            allies=base.allies,
            enemies=base.enemies,
            towers=base.towers,
            spells=(*base.spells, cast),
            duration=base.duration,
            dt=base.dt,
        )
    request = SpawnRequest(
        side=Side.ENEMY,
        card_key=card_key,
        unit_key=unit_key or card_key,
        point=point,
        level=level,
        count=count,
        delay=delay,
    )
    return Scenario(
        allies=base.allies,
        enemies=(*base.enemies, request),
        towers=base.towers,
        spells=base.spells,
        duration=base.duration,
        dt=base.dt,
    )


def _card_spawns(info: CardInfo) -> list[tuple[str, int]]:
    """Unit slots and counts a non-spell card puts on the field.

    Duplicated locally (rather than importing the private strategy helper) so
    this module does not reach into strategy's internals; it mirrors
    ``strategy._card_spawns`` exactly.
    """
    counts: dict[str, int] = {}
    order: list[str] = []
    for summon in info.summons:
        if summon.unit_key not in counts:
            counts[summon.unit_key] = 0
            order.append(summon.unit_key)
        counts[summon.unit_key] += summon.count
    if order:
        return [(unit_key, counts[unit_key]) for unit_key in order]
    primary = info.primary_unit
    if info.units and primary is not None:
        return [(primary, 1)]
    return []


def _outcome(result: SimulationResult) -> dict[str, float]:
    return {
        "ally_tower_damage": float(result.damage_to_towers["enemy"]),
        "ally_unit_damage": float(result.damage_to_units["enemy"]),
        "ally_units_killed": float(result.kills["ally"]),
    }


def _opponent_hand_probability(
    read: OpponentRead, card_key: str
) -> float | None:
    """Probability-like estimate the opponent has ``card_key`` in hand.

    Uses the same labelled estimate as ``OpponentBelief.hand_size_probability``:
    0.5 when the deck is complete and the card's cycle position is unseen,
    otherwise None.
    """
    if card_key not in read.deck:
        return None
    if len(read.deck) == 8:
        return 0.5
    return None


def predict_opponent_responses(
    *,
    state: State,
    assessment: TacticalAssessment,
    our_play: OurPlay,
    catalog: Catalog,
    settings: OpponentResponseSettings | None = None,
    economy: BattleEconomy | None,
) -> OpponentResponseResult:
    """Predict the opponent's bounded responses to ``our_play``.

    Returns the most threatening responses the opponent could afford and
    place within ``settings.horizon``, each simulated as our play plus the
    opponent response versus our play alone. The difference quantifies how
    much the response erodes our play's value.
    """
    settings = settings or OpponentResponseSettings()
    assumptions: list[str] = []
    limitations: list[str] = []

    read: OpponentRead | None = None
    if economy is not None:
        read = economy.opponent_read()
    if read is None:
        limitations.append(
            "No opponent belief is available; opponent responses cannot be "
            "bounded by elixir or cycle and are not predicted."
        )
        return OpponentResponseResult(
            responses=(),
            best_response=None,
            evaluated_count=0,
            assumptions=tuple(assumptions),
            limitations=tuple(limitations),
        )
    if not settings.enabled:
        limitations.append(
            "Opponent-response prediction is disabled "
            "(opponent_response.enabled is false)."
        )
        return OpponentResponseResult(
            responses=(),
            best_response=None,
            evaluated_count=0,
            assumptions=tuple(assumptions),
            limitations=tuple(limitations),
        )
    if read.confidence + 1e-9 < settings.min_confidence:
        limitations.append(
            f"Opponent belief confidence {read.confidence:.2f} is below "
            f"opponent_response.min_confidence {settings.min_confidence:g}; "
            "responses are not predicted."
        )
        return OpponentResponseResult(
            responses=(),
            best_response=None,
            evaluated_count=0,
            assumptions=tuple(assumptions),
            limitations=tuple(limitations),
        )
    if read.elapsed is None or read.elixir_high is None:
        limitations.append(
            "Opponent elixir upper bound is unavailable (battle timer "
            "unread); responses cannot be bounded by affordability."
        )
        return OpponentResponseResult(
            responses=(),
            best_response=None,
            evaluated_count=0,
            assumptions=tuple(assumptions),
            limitations=tuple(limitations),
        )

    assumptions.append(
        "Opponent responses are a bounded prediction: only cards the "
        "opponent's elixir upper bound could afford are considered, with a "
        f"bounded {settings.max_placements_per_card} placement tiles each, "
        f"over a {settings.horizon:.1f}s horizon. The opponent's actual hand "
        "and timing are unknown."
    )
    assumptions.append(
        f"Opponent elixir {read.elixir_low:.1f}-{read.elixir_high:.1f} at "
        f"confidence {read.confidence:.2f}; affordability uses the upper "
        "bound, so responses marked affordable are a worst case, not a plan."
    )
    if read.deck_complete:
        assumptions.append(
            "Opponent deck is completely known; response card choice is "
            "bounded to the eight known cards."
        )
    else:
        limitations.append(
            f"Opponent deck is incomplete ({len(read.deck)} of 8 cards "
            "known); unseen cards and spells cannot be predicted as "
            "responses."
        )

    base = _base_scenario_from_state(
        state,
        catalog,
        own_level=11,
        opponent_level=11,
    )
    our_play_alone = _add_our_play(base, our_play, level=11)
    our_play_alone = Scenario(
        allies=our_play_alone.allies,
        enemies=our_play_alone.enemies,
        towers=our_play_alone.towers,
        spells=our_play_alone.spells,
        duration=settings.horizon,
        dt=base.dt,
    )
    alone_result = run_simulation(our_play_alone, catalog=catalog)
    alone_outcome = _outcome(alone_result)
    for reason in alone_result.incomplete_reasons:
        if reason not in limitations:
            limitations.append(reason)

    model = ElixirModel.from_game_data()
    responses: list[OpponentResponse] = []
    evaluated = 0
    seen_cards: set[str] = set()

    for card_key in read.deck:
        if card_key in seen_cards:
            continue
        seen_cards.add(card_key)
        try:
            info = catalog.card(card_key)
        except CatalogError:
            continue
        cost = float(info.cost)
        is_spell = _card_is_spell(info)
        if not settings.consider_spells and is_spell:
            continue

        # Affordability: can the opponent's elixir upper bound pay for this
        # card now, or within the horizon as elixir regenerates?
        affordable_now = cost + 1e-9 <= read.elixir_high
        time_to_afford: float | None = None
        if not affordable_now:
            time_to_afford = model.time_until(
                read.elixir_high,
                cost,
                read.elapsed,
                horizon=settings.horizon,
            )
        affordable = affordable_now or time_to_afford is not None
        if not affordable:
            continue

        delay = settings.reaction_delay
        if time_to_afford is not None:
            delay = max(delay, time_to_afford)
        if delay >= settings.horizon - 1e-9:
            continue

        elixir_required = cost
        in_hand = card_key in read.in_hand
        in_hand_probability = None
        if not in_hand:
            in_hand_probability = _opponent_hand_probability(read, card_key)
        if (
            not in_hand
            and in_hand_probability is not None
            and in_hand_probability <= 0
        ):
            continue

        placements = _response_placements(
            point=our_play.point,
            settings=settings,
            is_spell=is_spell,
        )
        if not placements:
            continue

        best_for_card: OpponentResponse | None = None
        for placement in placements:
            evaluated += 1
            response_scenario = _add_opponent_response(
                our_play_alone,
                card_key=card_key,
                unit_key=info.primary_unit,
                point=placement.point,
                level=11,
                delay=delay,
                is_spell=is_spell,
                count=1,
            )
            response_result = run_simulation(
                response_scenario, catalog=catalog
            )
            response_outcome = _outcome(response_result)
            for reason in response_result.incomplete_reasons:
                if reason not in limitations:
                    limitations.append(reason)
            tower_damage_inflicted = max(
                0.0,
                response_outcome["ally_tower_damage"]
                - alone_outcome["ally_tower_damage"],
            )
            our_unit_damage_taken = max(
                0.0,
                response_outcome["ally_unit_damage"]
                - alone_outcome["ally_unit_damage"],
            )
            our_units_killed = int(
                max(
                    0,
                    round(
                        response_outcome["ally_units_killed"]
                        - alone_outcome["ally_units_killed"]
                    ),
                )
            )
            threat_score = (
                settings.ally_tower_damage_weight * tower_damage_inflicted
                + settings.our_unit_damage_weight * our_unit_damage_taken
                + settings.our_units_killed_weight * our_units_killed
            )
            confidence = min(1.0, read.confidence)
            if not affordable_now:
                confidence *= 0.8
            if not in_hand:
                confidence *= 0.75
            response = OpponentResponse(
                card_key=card_key,
                unit_key=info.primary_unit,
                placement=placement,
                cost=cost,
                delay=delay,
                elixir_required=elixir_required,
                affordable=affordable_now,
                in_hand=in_hand,
                in_hand_probability=in_hand_probability,
                ally_tower_damage_inflicted=tower_damage_inflicted,
                our_unit_damage_taken=our_unit_damage_taken,
                our_units_killed=our_units_killed,
                towers_threatened=(),
                threat_score=threat_score,
                confidence=confidence,
                assumptions=tuple(assumptions),
                limitations=tuple(limitations),
            )
            if (
                best_for_card is None
                or threat_score > best_for_card.threat_score
            ):
                best_for_card = response
        if best_for_card is not None:
            responses.append(best_for_card)

    responses.sort(
        key=lambda item: (-item.threat_score, item.card_key, item.delay)
    )
    responses = responses[: settings.max_responses]
    best_response = responses[0] if responses else None
    return OpponentResponseResult(
        responses=tuple(responses),
        best_response=best_response,
        evaluated_count=evaluated,
        assumptions=tuple(assumptions),
        limitations=tuple(limitations),
    )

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
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from clashroyale_noob_bot.bot import plays
from clashroyale_noob_bot.game import game_data
from clashroyale_noob_bot.game.towers import UNKNOWN_HP, UNKNOWN_LEVEL
from clashroyale_noob_bot.intelligence import mechanics
from clashroyale_noob_bot.intelligence.arena import (
    HEIGHT,
    TOWER_CENTRES,
    TOWER_SIDES,
    WIDTH,
    PlacementCandidate,
    Point,
    candidate_placements,
    default_arena,
    tile_centre,
)
from clashroyale_noob_bot.intelligence.catalog import (
    CardInfo,
    Catalog,
    CatalogError,
    default_catalog,
)
from clashroyale_noob_bot.intelligence.economy import ElixirModel, OpponentRead
from clashroyale_noob_bot.intelligence.opponent_response import (
    OpponentResponseSettings,
    OurPlay,
    predict_opponent_responses,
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
    EnemyThreat,
    TacticalAssessment,
    TacticalSettings,
    assess_tactics,
    defensive_placements_for_card,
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
    # Same-horizon comparison: a macro/build-up plan must beat the best
    # single/two-card play by this fraction of that play's score to take over.
    override_margin: float = 0.15
    # Cap on opening plays tried for macro plans (including build-up tiles).
    max_first_candidates: int = 6
    # A tank build-up plan waits until the tank has walked at least this many
    # tiles before placing its support; the support tile is projected that far
    # behind the tank along its path.
    support_min_advance: float = 1.5
    # Longest a macro follow-up commitment is held before being dropped.
    commitment_timeout: float = 8.0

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
        if not math.isfinite(self.override_margin) or self.override_margin < 0:
            raise ValueError("macro.override_margin must be >= 0")
        if self.max_first_candidates < 1:
            raise ValueError("macro.max_first_candidates must be >= 1")
        if (
            not math.isfinite(self.support_min_advance)
            or self.support_min_advance < 0
        ):
            raise ValueError("macro.support_min_advance must be >= 0")
        if (
            not math.isfinite(self.commitment_timeout)
            or self.commitment_timeout <= 0
        ):
            raise ValueError("macro.commitment_timeout must be positive")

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
            override_margin=number("override_margin", 0.15),
            max_first_candidates=integer("max_first_candidates", 6),
            support_min_advance=number("support_min_advance", 1.5),
            commitment_timeout=number("commitment_timeout", 8.0),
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
            "override_margin": self.override_margin,
            "max_first_candidates": self.max_first_candidates,
            "support_min_advance": self.support_min_advance,
            "commitment_timeout": self.commitment_timeout,
        }


@dataclass(frozen=True)
class DefenseSettings:
    """Explicit, tunable thresholds for the defense-first gate.

    These are common-sense heuristics, not game data: tower-destroying
    damage, critical tower health, tanks and pushes are always defended;
    other chip damage is only answered when prevented tower HP per elixir
    meets ``min_damage_per_elixir`` (reduced in overtime or when an allied
    tower is already low). Elixir is valued at ``elixir_value_hp`` tower HP
    for judging whether a trade is worth it.
    """

    enabled: bool = True
    horizon: float = 12.0
    min_damage_per_elixir: float = 30.0
    elixir_value_hp: float = 30.0
    critical_tower_fraction: float = 0.25
    low_tower_fraction: float = 0.5
    urgent_threshold_factor: float = 0.5
    max_candidates_per_card: int = 6

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("defense.enabled must be true or false")
        if not math.isfinite(self.horizon) or self.horizon <= 0:
            raise ValueError("defense.horizon must be positive")
        if (
            not math.isfinite(self.min_damage_per_elixir)
            or self.min_damage_per_elixir < 0
        ):
            raise ValueError("defense.min_damage_per_elixir must be >= 0")
        if not math.isfinite(self.elixir_value_hp) or (
            self.elixir_value_hp <= 0
        ):
            raise ValueError("defense.elixir_value_hp must be positive")
        if not math.isfinite(self.critical_tower_fraction) or not (
            0 <= self.critical_tower_fraction <= 1
        ):
            raise ValueError(
                "defense.critical_tower_fraction must be between 0 and 1"
            )
        if not math.isfinite(self.low_tower_fraction) or not (
            0 <= self.low_tower_fraction <= 1
        ):
            raise ValueError(
                "defense.low_tower_fraction must be between 0 and 1"
            )
        if self.critical_tower_fraction > self.low_tower_fraction:
            raise ValueError(
                "defense.critical_tower_fraction must not exceed "
                "defense.low_tower_fraction"
            )
        if not math.isfinite(self.urgent_threshold_factor) or not (
            0 <= self.urgent_threshold_factor <= 1
        ):
            raise ValueError(
                "defense.urgent_threshold_factor must be between 0 and 1"
            )
        if self.max_candidates_per_card < 1:
            raise ValueError("defense.max_candidates_per_card must be >= 1")

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> DefenseSettings:
        def number(name: str, default: float) -> float:
            raw = values.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Defense setting {name} must be a number")
            return float(raw)

        def integer(name: str, default: int) -> int:
            raw = values.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Defense setting {name} must be a number")
            if int(raw) != raw:
                raise ValueError(f"Defense setting {name} must be an integer")
            return int(raw)

        return cls(
            enabled=values.get("enabled", True),
            horizon=number("horizon", 12.0),
            min_damage_per_elixir=number("min_damage_per_elixir", 30.0),
            elixir_value_hp=number("elixir_value_hp", 30.0),
            critical_tower_fraction=number("critical_tower_fraction", 0.25),
            low_tower_fraction=number("low_tower_fraction", 0.5),
            urgent_threshold_factor=number("urgent_threshold_factor", 0.5),
            max_candidates_per_card=integer("max_candidates_per_card", 6),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "horizon": self.horizon,
            "min_damage_per_elixir": self.min_damage_per_elixir,
            "elixir_value_hp": self.elixir_value_hp,
            "critical_tower_fraction": self.critical_tower_fraction,
            "low_tower_fraction": self.low_tower_fraction,
            "urgent_threshold_factor": self.urgent_threshold_factor,
            "max_candidates_per_card": self.max_candidates_per_card,
        }


@dataclass(frozen=True)
class OpponentSettings:
    """Explicit, tunable use of the opponent elixir and card-cycle belief.

    All values are heuristics, not game data. The belief only changes a
    decision when it is available and its confidence meets
    ``min_confidence``:

    * Threat urgency: a present threat becomes urgent when the opponent's
      elixir upper bound can still afford ``support_elixir``, because the
      opponent may support the push.
    * Offensive commitment: an extended macro plan's positive score is
      discounted by up to ``commitment_risk`` (scaled linearly by the elixir
      upper bound up to ``threat_elixir`` and by confidence), because the
      opponent may have elixir to defend or counter-push.
    """

    enabled: bool = True
    min_confidence: float = 0.25
    support_elixir: float = 4.0
    threat_elixir: float = 7.0
    commitment_risk: float = 0.25

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("opponent.enabled must be true or false")
        if not math.isfinite(self.min_confidence) or not (
            0 <= self.min_confidence <= 1
        ):
            raise ValueError("opponent.min_confidence must be between 0 and 1")
        if not math.isfinite(self.support_elixir) or self.support_elixir < 0:
            raise ValueError("opponent.support_elixir must be >= 0")
        if not math.isfinite(self.threat_elixir) or self.threat_elixir <= 0:
            raise ValueError("opponent.threat_elixir must be positive")
        if not math.isfinite(self.commitment_risk) or not (
            0 <= self.commitment_risk <= 1
        ):
            raise ValueError(
                "opponent.commitment_risk must be between 0 and 1"
            )

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> OpponentSettings:
        def number(name: str, default: float) -> float:
            raw = values.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Opponent setting {name} must be a number")
            return float(raw)

        return cls(
            enabled=values.get("enabled", True),
            min_confidence=number("min_confidence", 0.25),
            support_elixir=number("support_elixir", 4.0),
            threat_elixir=number("threat_elixir", 7.0),
            commitment_risk=number("commitment_risk", 0.25),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "min_confidence": self.min_confidence,
            "support_elixir": self.support_elixir,
            "threat_elixir": self.threat_elixir,
            "commitment_risk": self.commitment_risk,
        }


@dataclass(frozen=True)
class EndGameSettings:
    """Explicit, tunable thresholds for endgame and tower-sacrifice logic.

    Endgame begins when the battle timer shows ``endgame_start_seconds`` or
    less left, or whenever the battle is in overtime. In endgame, tower
    damage on both sides is valued more (there is little time to recover),
    and the defense threshold is eased when we are behind on tower HP and
    tightened when we are ahead.

    Tower sacrifice: letting a princess tower die is only evaluated once
    ``sacrifice_min_elapsed_seconds`` has passed (never in the opening). It is
    accepted only when the counter-play, bought with the elixir not spent on
    defense, either secures a king-tower trade or saves more total ally tower
    HP elsewhere than the sacrificed tower is worth. All values are
    heuristics, not game data, and are reported with every decision.
    """

    enabled: bool = True
    # Seconds left on the battle timer that count as endgame. Overtime always
    # counts as endgame regardless of time left.
    endgame_start_seconds: float = 60.0
    # In endgame or overtime, multiply both enemy-tower-damage and
    # saving-our-tower terms by this factor.
    endgame_damage_multiplier: float = 1.5
    # Tower-HP lead (ours minus enemy's) as a fraction of max princess HP
    # below which we play more aggressively (lower defense threshold).
    behind_threshold_fraction: float = 0.0
    # Above this fraction of max princess HP we play more conservatively
    # (raise the defense threshold).
    ahead_threshold_fraction: float = 0.25
    # Scale the non-urgent defense threshold when behind / ahead on tower HP.
    behind_defense_factor: float = 0.75
    ahead_defense_factor: float = 1.25
    # Never evaluate sacrificing a princess tower before this many seconds
    # have elapsed in the battle.
    sacrifice_min_elapsed_seconds: float = 60.0
    # Allow sacrificing a princess to trade for an enemy king tower.
    sacrifice_king_trade: bool = True
    # Allow sacrificing a princess when the counter-play saves more total
    # ally tower HP elsewhere on our side.
    sacrifice_save_elsewhere: bool = True
    # Minimum net tower HP gained (saved elsewhere minus sacrificed) required
    # to accept a sacrifice.
    sacrifice_min_net_hp: float = 1000.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("endgame.enabled must be true or false")
        if not math.isfinite(self.endgame_start_seconds) or (
            self.endgame_start_seconds < 0
        ):
            raise ValueError("endgame.endgame_start_seconds must be >= 0")
        if not math.isfinite(self.endgame_damage_multiplier) or (
            self.endgame_damage_multiplier <= 0
        ):
            raise ValueError(
                "endgame.endgame_damage_multiplier must be positive"
            )
        for name in (
            "behind_threshold_fraction",
            "ahead_threshold_fraction",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not (0 <= value <= 1):
                raise ValueError(f"endgame.{name} must be between 0 and 1")
        if self.ahead_threshold_fraction < self.behind_threshold_fraction:
            raise ValueError(
                "endgame.ahead_threshold_fraction must not be below "
                "endgame.behind_threshold_fraction"
            )
        if not math.isfinite(self.behind_defense_factor) or (
            self.behind_defense_factor <= 0
        ):
            raise ValueError("endgame.behind_defense_factor must be positive")
        if not math.isfinite(self.ahead_defense_factor) or (
            self.ahead_defense_factor <= 0
        ):
            raise ValueError("endgame.ahead_defense_factor must be positive")
        if not math.isfinite(self.sacrifice_min_elapsed_seconds) or (
            self.sacrifice_min_elapsed_seconds < 0
        ):
            raise ValueError(
                "endgame.sacrifice_min_elapsed_seconds must be >= 0"
            )
        if not isinstance(self.sacrifice_king_trade, bool) or not isinstance(
            self.sacrifice_save_elsewhere, bool
        ):
            raise ValueError(
                "endgame.sacrifice_king_trade and sacrifice_save_elsewhere "
                "must be true or false"
            )
        if not math.isfinite(self.sacrifice_min_net_hp) or (
            self.sacrifice_min_net_hp < 0
        ):
            raise ValueError("endgame.sacrifice_min_net_hp must be >= 0")

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> EndGameSettings:
        def number(name: str, default: float) -> float:
            raw = values.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"EndGame setting {name} must be a number")
            return float(raw)

        def flag(name: str, default: bool) -> bool:
            raw = values.get(name, default)
            if not isinstance(raw, bool):
                raise ValueError(
                    f"EndGame setting {name} must be true or false"
                )
            return bool(raw)

        return cls(
            enabled=flag("enabled", True),
            endgame_start_seconds=number("endgame_start_seconds", 60.0),
            endgame_damage_multiplier=number("endgame_damage_multiplier", 1.5),
            behind_threshold_fraction=number("behind_threshold_fraction", 0.0),
            ahead_threshold_fraction=number("ahead_threshold_fraction", 0.25),
            behind_defense_factor=number("behind_defense_factor", 0.75),
            ahead_defense_factor=number("ahead_defense_factor", 1.25),
            sacrifice_min_elapsed_seconds=number(
                "sacrifice_min_elapsed_seconds", 60.0
            ),
            sacrifice_king_trade=flag("sacrifice_king_trade", True),
            sacrifice_save_elsewhere=flag("sacrifice_save_elsewhere", True),
            sacrifice_min_net_hp=number("sacrifice_min_net_hp", 1000.0),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "endgame_start_seconds": self.endgame_start_seconds,
            "endgame_damage_multiplier": self.endgame_damage_multiplier,
            "behind_threshold_fraction": self.behind_threshold_fraction,
            "ahead_threshold_fraction": self.ahead_threshold_fraction,
            "behind_defense_factor": self.behind_defense_factor,
            "ahead_defense_factor": self.ahead_defense_factor,
            "sacrifice_min_elapsed_seconds": self.sacrifice_min_elapsed_seconds,
            "sacrifice_king_trade": self.sacrifice_king_trade,
            "sacrifice_save_elsewhere": self.sacrifice_save_elsewhere,
            "sacrifice_min_net_hp": self.sacrifice_min_net_hp,
        }


@dataclass(frozen=True)
class EndGameAssessment:
    """The endgame state used to adjust scoring, defense and sacrifice."""

    time_left: float | None
    elapsed: float | None
    in_overtime: bool
    in_endgame: bool
    elixir_phase: str | None
    seconds_per_elixir: float | None
    ally_total_hp: float
    enemy_total_hp: float
    tower_hp_lead: float
    tower_hp_lead_fraction: float
    behind: bool
    ahead: bool
    damage_multiplier: float
    defense_factor: float
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class ElixirSettings:
    """Tunable thresholds for elixir conservation and play eligibility.

    The engine compares every candidate against doing nothing (score 0.0).
    Without a floor, any tiny positive score triggers a play, so the bot
    spends elixir on cheap chip cards instead of saving for better ones.
    ``min_score_threshold`` is the minimum calculated improvement required
    before an offensive play is made. When elixir is low, the threshold is
    multiplied by ``elixir_conservation_multiplier`` so the bot holds elixir
    for higher-value cards. Defense is never affected by these thresholds:
    the defense-first gate runs independently and always takes priority.
    """

    enabled: bool = True
    # Minimum calculated score improvement required to play an offensive card.
    # Doing nothing scores 0.0, so this is how much better a play must be.
    min_score_threshold: float = 5.0
    # Conserve elixir when below this amount: only play if the score clears
    # min_score_threshold * elixir_conservation_multiplier.
    min_elixir_for_offense: float = 4.0
    # Multiplier applied to min_score_threshold when conserving elixir.
    elixir_conservation_multiplier: float = 2.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("elixir.enabled must be true or false")
        if not math.isfinite(self.min_score_threshold) or (
            self.min_score_threshold < 0
        ):
            raise ValueError("elixir.min_score_threshold must be >= 0")
        if not math.isfinite(self.min_elixir_for_offense) or (
            self.min_elixir_for_offense < 0
        ):
            raise ValueError("elixir.min_elixir_for_offense must be >= 0")
        if not math.isfinite(self.elixir_conservation_multiplier) or (
            self.elixir_conservation_multiplier <= 0
        ):
            raise ValueError(
                "elixir.elixir_conservation_multiplier must be positive"
            )

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> ElixirSettings:
        def number(name: str, default: float) -> float:
            raw = values.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Elixir setting {name} must be a number")
            return float(raw)

        def flag(name: str, default: bool) -> bool:
            raw = values.get(name, default)
            if not isinstance(raw, bool):
                raise ValueError(
                    f"Elixir setting {name} must be true or false"
                )
            return bool(raw)

        return cls(
            enabled=flag("enabled", True),
            min_score_threshold=number("min_score_threshold", 5.0),
            min_elixir_for_offense=number("min_elixir_for_offense", 4.0),
            elixir_conservation_multiplier=number(
                "elixir_conservation_multiplier", 2.0
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "min_score_threshold": self.min_score_threshold,
            "min_elixir_for_offense": self.min_elixir_for_offense,
            "elixir_conservation_multiplier": self.elixir_conservation_multiplier,
        }


def _live_response_settings() -> OpponentResponseSettings:
    """Bounded defaults used inside live scoring.

    The standalone predictor defaults cover a thorough offline report (20 s
    horizon, four placements per card). Live scoring runs once per decision
    frame, so the live default is narrower: one placement per known card,
    three responses and an 8 s horizon.
    """
    return OpponentResponseSettings(
        horizon=8.0,
        max_responses=3,
        max_placements_per_card=1,
    )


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
    defense: DefenseSettings = field(default_factory=DefenseSettings)
    opponent: OpponentSettings = field(default_factory=OpponentSettings)
    opponent_response: OpponentResponseSettings = field(
        default_factory=_live_response_settings
    )
    # Fraction of the worst predicted opponent reply's threat subtracted
    # from a candidate's calculated score (0..1). Bounded worst case, not a
    # prediction of what the opponent will actually do.
    response_risk_weight: float = 0.25
    # How many top raw-scoring candidates are priced against responses per
    # decision frame. Bounds latency; 0 disables live pricing.
    response_max_candidates: int = 2
    endgame: EndGameSettings = field(default_factory=EndGameSettings)
    elixir: ElixirSettings = field(default_factory=ElixirSettings)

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
        if not math.isfinite(self.response_risk_weight) or not (
            0.0 <= self.response_risk_weight <= 1.0
        ):
            raise ValueError(
                "Strategy setting response_risk_weight must be between 0 and 1"
            )
        if self.response_max_candidates < 0:
            raise ValueError(
                "Strategy setting response_max_candidates must be >= 0"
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
        raw_defense = values.get("defense", {})
        if not isinstance(raw_defense, Mapping):
            raise ValueError("Strategy setting defense must be a mapping")
        raw_opponent = values.get("opponent", {})
        if not isinstance(raw_opponent, Mapping):
            raise ValueError("Strategy setting opponent must be a mapping")
        raw_endgame = values.get("endgame", {})
        if not isinstance(raw_endgame, Mapping):
            raise ValueError("Strategy setting endgame must be a mapping")
        raw_elixir = values.get("elixir", {})
        if not isinstance(raw_elixir, Mapping):
            raise ValueError("Strategy setting elixir must be a mapping")
        raw_response = values.get("opponent_response")
        if raw_response is None:
            response_settings = _live_response_settings()
        elif isinstance(raw_response, Mapping):
            merged = _live_response_settings().to_dict()
            merged.update(raw_response)
            response_settings = OpponentResponseSettings.from_dict(merged)
        else:
            raise ValueError(
                "Strategy setting opponent_response must be a mapping"
            )
        response_risk_weight = _number(values, "response_risk_weight", 0.25)
        if not (0.0 <= response_risk_weight <= 1.0):
            raise ValueError(
                "Strategy setting response_risk_weight must be between 0 and 1"
            )
        response_max_candidates = int(
            _number(
                values,
                "response_max_candidates",
                2,
                integer=True,
            )
        )
        if response_max_candidates < 0:
            raise ValueError(
                "Strategy setting response_max_candidates must be >= 0"
            )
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
            defense=DefenseSettings.from_dict(raw_defense),
            opponent=OpponentSettings.from_dict(raw_opponent),
            opponent_response=response_settings,
            response_risk_weight=response_risk_weight,
            response_max_candidates=response_max_candidates,
            endgame=EndGameSettings.from_dict(raw_endgame),
            elixir=ElixirSettings.from_dict(raw_elixir),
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
            "defense": self.defense.to_dict(),
            "opponent": self.opponent.to_dict(),
            "opponent_response": self.opponent_response.to_dict(),
            "response_risk_weight": self.response_risk_weight,
            "response_max_candidates": self.response_max_candidates,
            "endgame": self.endgame.to_dict(),
            "elixir": self.elixir.to_dict(),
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
    is_evolution: bool = False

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
            "is_evolution": self.is_evolution,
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
    macro_competitor: dict[str, object] = field(default_factory=dict)
    defense: dict[str, object] = field(default_factory=dict)
    opponent: dict[str, object] = field(default_factory=dict)
    endgame: dict[str, object] = field(default_factory=dict)
    sacrifice: dict[str, object] = field(default_factory=dict)
    elixir_record: dict[str, object] = field(default_factory=dict)
    opponent_responses: dict[str, object] = field(default_factory=dict)

    @property
    def chosen_card(self) -> str | None:
        return None if self.chosen is None else self.chosen.card_key

    @property
    def chosen_score(self) -> float:
        # The chosen play can be the first step of a two-card plan or macro
        # plan. Its own single-card score may be negative even when the
        # plan's score is positive, so report the score that actually drove
        # the choice.
        if self.chosen_macro_plan is not None:
            return self.chosen_macro_plan.score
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
            "macro_competitor": self.macro_competitor,
            "tactics": self.tactics,
            "defense": self.defense,
            "opponent": self.opponent,
            "endgame": self.endgame,
            "sacrifice": self.sacrifice,
            "elixir_record": self.elixir_record,
            "opponent_responses": self.opponent_responses,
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


@dataclass(frozen=True)
class _DefenseCandidate:
    hand_index: int
    card: Card
    info: CardInfo
    placement: PlacementCandidate
    cost: float
    prevented_damage: float
    prevented_towers_destroyed: float
    prevented_hp_value: float
    prevented_per_elixir: float
    net_hp_value: float
    incomplete_reasons: tuple[str, ...] = ()


def _opponent_context(
    read: OpponentRead | None, settings: StrategySettings
) -> dict[str, object]:
    """Summarise how the opponent belief is used in this decision.

    The context is JSON-friendly and travels in the DecisionRecord. It makes
    explicit whether the belief was available, whether its confidence met the
    threshold, and the two derived effects: threat-support urgency and the
    offensive commitment risk factor.
    """
    opponent = settings.opponent
    context: dict[str, object] = {
        "enabled": opponent.enabled,
        "available": False,
        "min_confidence": opponent.min_confidence,
        "support_elixir": opponent.support_elixir,
        "threat_elixir": opponent.threat_elixir,
        "commitment_risk": opponent.commitment_risk,
        "confidence_meets_threshold": False,
        "risk_factor": 0.0,
        "support_urgency": False,
        "applied": False,
        "reason": "",
    }
    if read is None:
        context["reason"] = (
            "No opponent belief is available (no live battle tracker or no "
            "opponent cards observed yet); opponent commitment risk and "
            "support urgency were not applied."
        )
        return context
    context.update(read.to_dict())
    context["available"] = True
    meets = read.confidence + 1e-9 >= opponent.min_confidence
    context["confidence_meets_threshold"] = meets
    if not opponent.enabled:
        context["reason"] = (
            "Opponent belief use is disabled (opponent.enabled is false)."
        )
        return context
    if not meets:
        context["reason"] = (
            f"Opponent belief confidence {read.confidence:.2f} is below "
            f"opponent.min_confidence {opponent.min_confidence:g}; it did "
            "not change urgency or commitment risk."
        )
        return context
    if read.elapsed is None or read.elixir_high is None:
        context["reason"] = (
            "Opponent elixir upper bound is not available (battle timer "
            "unread); opponent commitment risk and support urgency were not "
            "applied."
        )
        return context
    risk_factor = (
        max(
            0.0,
            min(1.0, read.elixir_high / max(opponent.threat_elixir, 1e-9)),
        )
        * read.confidence
    )
    support_urgency = bool(read.elixir_high + 1e-9 >= opponent.support_elixir)
    low_text = "?" if read.elixir_low is None else f"{read.elixir_low:.1f}"
    context.update(
        risk_factor=round(risk_factor, 4),
        support_urgency=support_urgency,
        applied=True,
        reason=(
            f"Opponent estimated elixir {low_text}-"
            f"{read.elixir_high:.1f} at confidence {read.confidence:.2f}; "
            f"elixir upper bound >= {opponent.support_elixir:g} makes present "
            f"threats urgent ({'yes' if support_urgency else 'no'}), and the "
            f"commitment risk factor is {risk_factor:.2f} (up to "
            f"{opponent.commitment_risk:.0%} discount on positive macro-plan "
            "scores)."
        ),
    )
    return context


def _tower_hp_fraction(
    state: State, tower_name: str, settings: StrategySettings
) -> tuple[float | None, str | None]:
    """Tower HP fraction and an optional limitation when HP is unread."""
    tower = getattr(state.towers, tower_name, None)
    if tower is None:
        return None, f"Tower {tower_name} is not present in the tower state."
    if tower.hp == 0:
        return 0.0, None
    kind = _tower_kind(tower_name)
    level = (
        tower.level
        if tower.level != UNKNOWN_LEVEL and tower.level > 0
        else settings.tower_level
    )
    max_hp = game_data.tower_hitpoints(kind, level)
    if max_hp is None or max_hp <= 0:
        return None, (
            f"Tower {tower_name} full HP at level {level} is unknown; "
            "its HP fraction could not be evaluated."
        )
    if math.isinf(tower.hp):
        return 1.0, (
            f"Tower HP not read for {tower_name}; defense urgency assumes "
            "full HP at the assumed tower level."
        )
    return max(0.0, min(1.0, float(tower.hp) / float(max_hp))), None


def _defense_urgency(
    state: State,
    assessment: TacticalAssessment,
    settings: StrategySettings,
    opponent_context: Mapping[str, object] | None = None,
) -> tuple[list[str], list[str], bool]:
    defense = settings.defense
    reasons: list[str] = []
    limitations: list[str] = []
    low_tower = False
    tower_level = settings.tower_level
    max_ally_hp = float(
        game_data.tower_hitpoints("princess", tower_level) or 0
    )
    for threat in assessment.threats:
        if threat.is_tank:
            reasons.append(f"tank:{threat.card_key}")
        tower_name = threat.target_tower
        fraction, note = _tower_hp_fraction(state, tower_name, settings)
        if note is not None and note not in limitations:
            limitations.append(note)
        if fraction is not None:
            if fraction <= defense.critical_tower_fraction + 1e-9:
                reasons.append(f"critical_tower:{tower_name}@{fraction:.0%}")
            if fraction <= defense.low_tower_fraction + 1e-9:
                low_tower = True
        tower = getattr(state.towers, tower_name, None)
        tower_hp = (
            float(tower.hp)
            if tower is not None and math.isfinite(tower.hp)
            else max_ally_hp
        )
        projected: float | None = None
        if (
            threat.eta_to_tower is not None
            and threat.eta_to_tower <= defense.horizon + 1e-9
        ):
            if threat.one_shot:
                # A one-shot unit attacks once and is removed; its projected
                # pressure is that single hit, not dps * remaining time.
                projected = threat.single_hit_damage
                if projected is None:
                    projected = threat.estimated_tower_damage
            elif threat.dps is not None:
                projected = threat.dps * max(
                    0.0, defense.horizon - threat.eta_to_tower
                )
            if threat.estimated_tower_damage is not None:
                if threat.one_shot:
                    projected = threat.estimated_tower_damage
                else:
                    projected = max(
                        projected or 0.0, threat.estimated_tower_damage
                    )
        if (
            projected is not None
            and tower_hp > 0
            and projected >= tower_hp - 1e-9
        ):
            reasons.append(f"lethal_damage:{tower_name}")
        elif threat.dps is None and threat.eta_to_tower is not None:
            limitations.append(
                f"{threat.card_key}: damage is unknown, so whether it is "
                "lethal within the defense horizon could not be evaluated."
            )
    reasons.extend(
        f"push:{push.anchor_card_key or 'unknown'}"
        for push in assessment.pushes
    )
    if opponent_context is not None and opponent_context.get(
        "support_urgency"
    ):
        # The opponent can still afford a support card such as a spell or
        # second troop, so a threat that would otherwise be chip is urgent.
        reasons.append("opponent_support_elixir")
    if state.timer.overtime:
        low_tower = True
    return reasons, limitations, low_tower


def _defense_record(
    candidate: _DefenseCandidate,
    *,
    base_scenario: Scenario,
    baseline_outcome: dict[str, float],
    catalog: Catalog,
    settings: StrategySettings,
    weights: StrategyWeights,
    assumptions: tuple[str, ...],
) -> CandidateRecord:
    scenario = _add_card_to_scenario(
        base_scenario,
        candidate.card,
        candidate.info,
        candidate.placement.point,
        settings.own_level,
    )
    result = run_simulation(scenario, catalog=catalog)
    outcome = outcome_vector(result, elixir_spent=candidate.cost)
    delta = {
        key: outcome.get(key, 0.0) - baseline_outcome.get(key, 0.0)
        for key in outcome
    }
    terms = score_terms(delta, cost=candidate.cost, weights=weights)
    score = sum(terms.values())
    card_limitations = _card_limitations(candidate.card, candidate.info)
    candidate_limitations = tuple(
        dict.fromkeys((*card_limitations, *result.incomplete_reasons))
    )
    label = (
        f"{candidate.card.name} at "
        f"({candidate.placement.tile_x}, {candidate.placement.tile_y})"
    )
    info = candidate.info
    record = CandidateRecord(
        label=label,
        kind=(
            "spell"
            if info.spell is not None
            else ("building" if info.card_type == "building" else "troop")
        ),
        hand_index=candidate.hand_index,
        card_key=candidate.card.name,
        tile_x=candidate.placement.tile_x,
        tile_y=candidate.placement.tile_y,
        cost=candidate.cost,
        score=score,
        outcome=outcome,
        delta=delta,
        simulation=SimulationSummary.of(result),
        terms=terms,
        assumptions=assumptions,
        limitations=candidate_limitations,
        explanation=(),
        placement_reason=candidate.placement.reason,
    )
    return replace(
        record,
        explanation=_candidate_explanation(record, baseline_outcome),
    )


def _assess_endgame(
    state: State,
    economy: BattleEconomy | None,
    settings: StrategySettings,
) -> EndGameAssessment:
    """Assess the endgame state: time left, elixir phase, tower-HP lead.

    Endgame begins when the battle timer shows ``endgame_start_seconds`` or
    less left, or whenever the battle is in overtime. The tower-HP lead
    (ours minus the enemy's) drives whether we play ahead (conservative) or
    behind (aggressive).
    """
    endgame = settings.endgame
    assumptions: list[str] = []
    limitations: list[str] = []
    time_left = state.timer.time_left
    time_left_known = not math.isinf(time_left)
    in_overtime = bool(state.timer.overtime)
    if economy is not None and economy.in_battle:
        elapsed = economy.model_elapsed
    else:
        elapsed = game_data.seconds_since_start(state.timer)
    if elapsed is None:
        elapsed = 0.0
    in_endgame = in_overtime or (
        time_left_known and time_left <= endgame.endgame_start_seconds + 1e-9
    )
    model = (
        economy.model
        if (economy is not None and economy.in_battle)
        else ElixirModel.from_game_data()
    )
    phase = model.phase_at(elapsed)
    elixir_phase = f"{phase.start:g}-{phase.end:g}s"
    seconds_per_elixir = phase.seconds_per_elixir
    princess_max_hp = float(
        game_data.tower_hitpoints("princess", settings.tower_level) or 0.0
    )
    ally_total = 0.0
    enemy_total = 0.0
    unknown_towers: list[str] = []
    for name, tower in state.towers.items():
        kind = _tower_kind(name)
        side = TOWER_SIDES.get(name, "?")
        max_hp = float(
            game_data.tower_hitpoints(kind, settings.tower_level) or 0.0
        )
        if math.isinf(tower.hp) or tower.hp <= 0:
            hp = max_hp
            if math.isinf(tower.hp):
                unknown_towers.append(name)
        else:
            hp = float(tower.hp)
        if side == "ally":
            ally_total += hp
        elif side == "enemy":
            enemy_total += hp
    lead = ally_total - enemy_total
    lead_fraction = lead / princess_max_hp if princess_max_hp > 0 else 0.0
    behind = lead_fraction < endgame.behind_threshold_fraction
    ahead = lead_fraction > endgame.ahead_threshold_fraction
    damage_multiplier = (
        endgame.endgame_damage_multiplier if in_endgame else 1.0
    )
    if behind:
        defense_factor = endgame.behind_defense_factor
    elif ahead:
        defense_factor = endgame.ahead_defense_factor
    else:
        defense_factor = 1.0
    if time_left_known:
        assumptions.append(
            f"Battle timer reads {time_left:.1f}s left "
            f"{'(overtime)' if in_overtime else ''}; endgame "
            f"{'has started' if in_endgame else 'has not started'} at "
            f"{endgame.endgame_start_seconds:g}s left."
        )
    else:
        limitations.append(
            "Battle timer not yet read; endgame phase and the tower-sacrifice "
            "time guard cannot use time left."
        )
    if unknown_towers:
        limitations.append(
            "Tower HP not read for " + ", ".join(unknown_towers) + "; "
            "assumed full HP at the assumed tower level."
        )
    assumptions.append(
        f"Elixir phase {elixir_phase} ({seconds_per_elixir:.2f}s per elixir); "
        "phase rates are the shipped game-data model."
    )
    return EndGameAssessment(
        time_left=time_left if time_left_known else None,
        elapsed=elapsed,
        in_overtime=in_overtime,
        in_endgame=in_endgame,
        elixir_phase=elixir_phase,
        seconds_per_elixir=seconds_per_elixir,
        ally_total_hp=ally_total,
        enemy_total_hp=enemy_total,
        tower_hp_lead=lead,
        tower_hp_lead_fraction=lead_fraction,
        behind=behind,
        ahead=ahead,
        damage_multiplier=damage_multiplier,
        defense_factor=defense_factor,
        assumptions=tuple(assumptions),
        limitations=tuple(limitations),
    )


def _endgame_weights(
    weights: StrategyWeights, damage_multiplier: float
) -> StrategyWeights:
    """Return weights with tower-damage terms scaled for the endgame.

    In endgame or overtime both finishing an enemy tower and saving one of
    our own are worth more, so both the enemy-tower-damage reward and the
    ally-tower-damage penalty are scaled by ``damage_multiplier``.
    """
    if abs(damage_multiplier - 1.0) < 1e-9:
        return weights
    return replace(
        weights,
        enemy_tower_damage=weights.enemy_tower_damage * damage_multiplier,
        ally_tower_damage=weights.ally_tower_damage * damage_multiplier,
    )


def _tower_would_die(
    state: State,
    threat: EnemyThreat,
    horizon: float,
    settings: StrategySettings,
) -> bool:
    """Whether ``threat``'s projected damage would kill its target tower."""
    tower = getattr(state.towers, threat.target_tower, None)
    if tower is None or math.isinf(tower.hp) or tower.hp <= 0:
        return False
    tower_hp = float(tower.hp)
    projected: float | None = None
    if (
        threat.eta_to_tower is not None
        and threat.eta_to_tower <= horizon + 1e-9
    ):
        if threat.one_shot:
            projected = (
                threat.single_hit_damage or threat.estimated_tower_damage
            )
        elif threat.dps is not None:
            projected = threat.dps * max(0.0, horizon - threat.eta_to_tower)
        if threat.estimated_tower_damage is not None:
            if threat.one_shot:
                projected = threat.estimated_tower_damage
            else:
                projected = max(
                    projected or 0.0, threat.estimated_tower_damage
                )
    return (
        projected is not None and tower_hp > 0 and projected >= tower_hp - 1e-9
    )


def _evaluate_tower_sacrifice(
    state: State,
    assessment: TacticalAssessment,
    endgame: EndGameAssessment,
    settings: StrategySettings,
    ranked: Sequence[CandidateRecord],
    baseline_outcome: dict[str, float],
) -> tuple[dict[str, object], bool, tuple[str, ...], tuple[str, ...]]:
    """Decide whether to sacrifice a threatened princess tower in endgame.

    A sacrifice is only considered once ``sacrifice_min_elapsed_seconds`` has
    elapsed (never in the opening) and we are in endgame. It is accepted only
    when the counter-play, bought with the elixir not spent on defense,
    either secures a king-tower trade or saves more total ally tower HP
    elsewhere than the sacrificed princess is worth.

    Returns (sacrifice_record, accepted, assumptions, limitations).
    """
    sacrifice = settings.endgame
    record: dict[str, object] = {
        "enabled": sacrifice.enabled,
        "considered": False,
        "accepted": False,
        "tower": None,
        "hp_sacrificed": 0.0,
        "elixir_kept": float(state.elixir),
        "counter_play": None,
        "enemy_king_destroyed": False,
        "ally_tower_saved_elsewhere": 0.0,
        "reason": "",
    }
    assumptions: list[str] = []
    limitations: list[str] = []
    if not sacrifice.enabled:
        record["reason"] = "Tower sacrifice is disabled."
        return record, False, tuple(assumptions), tuple(limitations)
    if (
        endgame.elapsed is None
        or endgame.elapsed < sacrifice.sacrifice_min_elapsed_seconds
    ):
        record["reason"] = (
            f"Not evaluating tower sacrifice: battle elapsed "
            f"{endgame.elapsed:.1f}s is below "
            f"{sacrifice.sacrifice_min_elapsed_seconds:g}s (never in the "
            "opening)."
        )
        return record, False, tuple(assumptions), tuple(limitations)
    if not endgame.in_endgame:
        record["reason"] = "Not in endgame; tower sacrifice is not evaluated."
        return record, False, tuple(assumptions), tuple(limitations)

    # Find a threatened ally princess tower that would die if undefended.
    sacrificed_tower: str | None = None
    sacrificed_hp = 0.0
    for threat in assessment.threats:
        tower_name = threat.target_tower
        if _tower_kind(tower_name) != "princess":
            continue
        side = TOWER_SIDES.get(tower_name, "?")
        if side != "ally":
            continue
        tower = getattr(state.towers, tower_name, None)
        if tower is None or math.isinf(tower.hp) or tower.hp <= 0:
            continue
        if _tower_would_die(state, threat, settings.defense.horizon, settings):
            sacrificed_tower = tower_name
            sacrificed_hp = float(tower.hp)
            break
    if sacrificed_tower is None:
        record["reason"] = (
            "No threatened ally princess tower would die within the defense "
            "horizon; no sacrifice to evaluate."
        )
        return record, False, tuple(assumptions), tuple(limitations)

    record["considered"] = True
    record["tower"] = sacrificed_tower
    record["hp_sacrificed"] = sacrificed_hp

    # The counter-play is the best offensive candidate we can afford with the
    # elixir we keep by not defending.
    counter_play = None
    for candidate in ranked:
        if candidate.score <= 1e-9:
            continue
        if candidate.cost > state.elixir + 1e-9:
            continue
        counter_play = candidate
        break
    king_destroyed = False
    ally_saved_elsewhere = 0.0
    if counter_play is not None:
        record["counter_play"] = {
            "label": counter_play.label,
            "card_key": counter_play.card_key,
            "cost": counter_play.cost,
        }
        enemy_king = float(
            counter_play.outcome.get("enemy_towers_destroyed", 0.0)
        )
        # enemy_towers_destroyed counts both enemy princesses and the king;
        # treat any destruction beyond what doing nothing already achieved as
        # a potential king trade when an enemy princess is already dead.
        baseline_king = float(
            baseline_outcome.get("enemy_towers_destroyed", 0.0)
        )
        king_destroyed = enemy_king > baseline_king + 1e-9
        ally_saved_elsewhere = max(
            0.0,
            float(baseline_outcome.get("ally_tower_damage", 0.0))
            - float(counter_play.outcome.get("ally_tower_damage", 0.0)),
        )
        record["enemy_king_destroyed"] = king_destroyed
        record["ally_tower_saved_elsewhere"] = ally_saved_elsewhere

    accepted = False
    reasons: list[str] = []
    if (
        sacrifice.sacrifice_king_trade
        and king_destroyed
        and endgame.enemy_total_hp > 0
    ):
        accepted = True
        reasons.append("secures a king-tower trade")
    elif (
        sacrifice.sacrifice_save_elsewhere
        and ally_saved_elsewhere
        > sacrificed_hp + sacrifice.sacrifice_min_net_hp
    ):
        accepted = True
        reasons.append(
            f"saves {ally_saved_elsewhere:.0f} ally tower HP elsewhere "
            f"versus {sacrificed_hp:.0f} HP sacrificed"
        )
    record["accepted"] = accepted
    if accepted:
        record["reason"] = (
            f"Sacrificing {sacrificed_tower} ({sacrificed_hp:.0f} HP) is "
            "worth it: " + "; ".join(reasons) + "."
        )
    else:
        record["reason"] = (
            f"Not sacrificing {sacrificed_tower} ({sacrificed_hp:.0f} HP): "
            "the counter-play neither secures a king trade nor saves more "
            "ally tower HP elsewhere; defending if the trade is worthwhile."
        )
    assumptions.append(
        "Tower sacrifice is a heuristic endgame consideration, not game "
        "data: a princess may be surrendered only after "
        f"{sacrifice.sacrifice_min_elapsed_seconds:g}s and only when the "
        "counter-play secures a king trade or saves more ally tower HP "
        "elsewhere than the sacrificed tower is worth."
    )
    return (
        record,
        accepted,
        tuple(assumptions),
        tuple(limitations),
    )


def _evaluate_defense(
    state: State,
    assessment: TacticalAssessment,
    base_scenario: Scenario,
    baseline_outcome: dict[str, float],
    catalog: Catalog,
    settings: StrategySettings,
    weights: StrategyWeights,
    opponent_context: Mapping[str, object] | None = None,
    defense_factor: float = 1.0,
) -> tuple[
    dict[str, object],
    _DefenseCandidate | None,
    CandidateRecord | None,
    list[str],
    list[str],
]:
    """Defense-first gate: value prevented tower damage against elixir.

    Returns the JSON-friendly defense record, the chosen defensive candidate
    when a defensive play should take priority, its standard-horizon record,
    and assumptions/limitations to merge into the decision.

    ``defense_factor`` scales the non-urgent damage-per-elixir threshold:
    below 1 eases defense (we are behind on tower HP), above 1 tightens it
    (we are ahead).
    """
    defense = settings.defense
    assumptions: list[str] = []
    limitations: list[str] = []
    result: dict[str, object] = {
        "enabled": defense.enabled,
        "threatened": bool(assessment.threats),
        "horizon": defense.horizon,
        "urgent": False,
        "urgent_reasons": [],
        "action": "disabled",
        "reason": "Defense gate is disabled.",
        "chosen": False,
        "accepted_damage": 0.0,
        "prevented_damage": 0.0,
        "cost": 0.0,
        "evaluated_candidates": 0,
        "best": None,
        "assumptions": assumptions,
        "limitations": limitations,
    }
    if not defense.enabled:
        return result, None, None, assumptions, limitations
    if not assessment.threats:
        result.update(
            action="no_threat",
            reason=(
                "No enemy threat recognised; the board is safe for offense."
            ),
        )
        return result, None, None, assumptions, limitations

    urgent_reasons, urgency_limitations, low_tower = _defense_urgency(
        state, assessment, settings, opponent_context
    )
    for note in urgency_limitations:
        if note not in limitations:
            limitations.append(note)
    urgent = bool(urgent_reasons)
    effective_threshold = defense.min_damage_per_elixir * defense_factor
    if low_tower or state.timer.overtime:
        effective_threshold *= defense.urgent_threshold_factor
    assumptions.extend(
        [
            (
                f"Defense gate simulates {defense.horizon:.1f}s ahead before "
                "offense; prevented tower HP is the do-nothing ally tower "
                "damage minus the play's ally tower damage over that horizon."
            ),
            (
                "Defense thresholds are heuristics, not game data: lethal "
                "tower damage, a threatened tower at or below "
                f"{defense.critical_tower_fraction:.0%} HP, tanks and pushes "
                "are urgent; other chip is answered only when prevented HP "
                f"per elixir >= {effective_threshold:g} and prevented HP "
                f"exceeds elixir cost valued at {defense.elixir_value_hp:g} "
                "HP per elixir."
            ),
        ]
    )
    if low_tower or state.timer.overtime:
        assumptions.append(
            "Low tower HP or overtime applies defense.urgent_threshold_factor "
            f"({defense.urgent_threshold_factor:g}), lowering the non-urgent "
            f"threshold to {effective_threshold:g} HP per elixir."
        )
    if settings.opponent.enabled:
        assumptions.append(
            "Opponent belief (heuristic, not game data): present threats are "
            "also urgent when the opponent's elixir upper bound >= "
            f"opponent.support_elixir {settings.opponent.support_elixir:g} at "
            f"confidence >= {settings.opponent.min_confidence:g}, because the "
            "opponent may still afford a support card."
        )

    defense_scenario = replace(base_scenario, duration=defense.horizon)
    baseline_result = run_simulation(defense_scenario, catalog=catalog)
    baseline_outcome = outcome_vector(baseline_result, elixir_spent=0.0)
    baseline_damage = float(baseline_outcome["ally_tower_damage"])
    baseline_destroyed = float(baseline_outcome["ally_towers_destroyed"])
    for reason in baseline_result.incomplete_reasons:
        if reason not in limitations:
            limitations.append(reason)
    princess_max_hp = float(
        game_data.tower_hitpoints("princess", settings.tower_level) or 0.0
    )

    candidates: list[_DefenseCandidate] = []
    evaluated_count = 0
    for hand_index, card in plays.affordable_hand(state):
        cost = float(_card_min_cost(card))
        try:
            info = catalog.card(card.name)
        except CatalogError:
            continue
        legal = {(int(x), int(y)) for x, y in plays.tiles_for(card, state)}
        spell = None
        if info.spell is not None:
            try:
                spell = catalog.spell_stats(card.name, settings.own_level)
            except CatalogError:
                spell = None
        placements = defensive_placements_for_card(
            assessment,
            card_info=info,
            catalog=catalog,
            level=settings.own_level,
            legal_tiles=sorted(legal),
            settings=settings.tactics,
            spell=spell,
            include_tactical=settings.tactical,
            max_placements=defense.max_candidates_per_card,
        )
        for placement in placements:
            if (placement.tile_x, placement.tile_y) not in legal:
                continue
            scenario = _add_card_to_scenario(
                defense_scenario,
                card,
                info,
                placement.point,
                settings.own_level,
            )
            simulation = run_simulation(scenario, catalog=catalog)
            outcome = outcome_vector(simulation, elixir_spent=cost)
            evaluated_count += 1
            prevented_damage = max(
                0.0,
                baseline_damage - float(outcome["ally_tower_damage"]),
            )
            prevented_destroyed = max(
                0.0,
                baseline_destroyed - float(outcome["ally_towers_destroyed"]),
            )
            prevented_hp = (
                prevented_damage + prevented_destroyed * princess_max_hp
            )
            per_elixir = prevented_hp / max(cost, 1e-9)
            candidates.append(
                _DefenseCandidate(
                    hand_index=hand_index,
                    card=card,
                    info=info,
                    placement=placement,
                    cost=cost,
                    prevented_damage=prevented_damage,
                    prevented_towers_destroyed=prevented_destroyed,
                    prevented_hp_value=prevented_hp,
                    prevented_per_elixir=per_elixir,
                    net_hp_value=prevented_hp - cost * defense.elixir_value_hp,
                    incomplete_reasons=tuple(simulation.incomplete_reasons),
                )
            )
            for reason in simulation.incomplete_reasons:
                if reason not in limitations:
                    limitations.append(reason)
    candidates.sort(
        key=lambda item: (
            -item.prevented_hp_value,
            item.cost,
            item.placement.tile_x,
            item.placement.tile_y,
            item.hand_index,
        )
    )
    best = (
        candidates[0]
        if candidates and candidates[0].prevented_hp_value > 1e-9
        else None
    )
    best_dict: dict[str, object] | None = None
    if best is not None:
        best_dict = {
            "card_key": best.card.name,
            "hand_index": best.hand_index,
            "tile_x": best.placement.tile_x,
            "tile_y": best.placement.tile_y,
            "placement_reason": best.placement.reason,
            "cost": best.cost,
            "prevented_damage": round(best.prevented_damage, 4),
            "prevented_towers_destroyed": best.prevented_towers_destroyed,
            "prevented_hp_value": round(best.prevented_hp_value, 4),
            "prevented_per_elixir": round(best.prevented_per_elixir, 4),
            "net_hp_value": round(best.net_hp_value, 4),
        }
    result.update(
        urgent=urgent,
        urgent_reasons=sorted(set(urgent_reasons)),
        effective_threshold_damage_per_elixir=effective_threshold,
        min_damage_per_elixir=defense.min_damage_per_elixir,
        elixir_value_hp=defense.elixir_value_hp,
        baseline_ally_tower_damage=round(baseline_damage, 4),
        baseline_ally_towers_destroyed=baseline_destroyed,
        evaluated_candidates=evaluated_count,
        opponent_support_urgency=bool(
            opponent_context is not None
            and opponent_context.get("support_urgency")
        ),
        best=best_dict,
    )
    chosen: _DefenseCandidate | None = None
    chosen_record: CandidateRecord | None = None
    if best is None:
        if baseline_damage <= 1e-9:
            result.update(
                action="accept_chip",
                reason=(
                    "Threat(s) are present but the simulation projects no "
                    f"ally tower damage within {defense.horizon:.1f}s; no "
                    "elixir spent on defense."
                ),
            )
        else:
            result.update(
                action="no_effective_defense",
                reason=(
                    "A threat is present and doing nothing takes "
                    f"{baseline_damage:.1f} tower damage within "
                    f"{defense.horizon:.1f}s, but no affordable defensive "
                    "placement prevented any of it; no elixir spent."
                ),
            )
    elif urgent:
        chosen = best
        result.update(
            action="defend",
            reason=(
                "Urgent defense ("
                + ", ".join(sorted(set(urgent_reasons)))
                + f"): {best.card.name} at ({best.placement.tile_x}, "
                f"{best.placement.tile_y}) prevents "
                f"{best.prevented_hp_value:.1f} tower HP for "
                f"{best.cost:g} elixir "
                f"({best.prevented_per_elixir:.1f} HP/elixir)."
            ),
        )
    elif (
        best.prevented_per_elixir >= effective_threshold - 1e-9
        and best.net_hp_value >= -1e-9
    ):
        chosen = best
        result.update(
            action="defend",
            reason=(
                f"Worthwhile trade: {best.card.name} at "
                f"({best.placement.tile_x}, {best.placement.tile_y}) "
                f"prevents {best.prevented_hp_value:.1f} tower HP for "
                f"{best.cost:g} elixir ({best.prevented_per_elixir:.1f} "
                f"HP/elixir >= {effective_threshold:g}; net HP value "
                f"{best.net_hp_value:+.1f})."
            ),
        )
    else:
        result.update(
            action="accept_chip",
            reason=(
                f"Bad trade to defend: best play {best.card.name} prevents "
                f"{best.prevented_hp_value:.1f} tower HP for "
                f"{best.cost:g} elixir ({best.prevented_per_elixir:.1f} "
                f"HP/elixir vs threshold {effective_threshold:g}; net HP "
                f"value {best.net_hp_value:+.1f}); accepting "
                f"{baseline_damage:.1f} chip damage and keeping elixir."
            ),
        )
    if chosen is not None:
        result.update(
            chosen=True,
            prevented_damage=round(chosen.prevented_damage, 4),
            cost=chosen.cost,
            accepted_damage=round(
                max(0.0, baseline_damage - chosen.prevented_damage), 4
            ),
        )
        chosen_record = _defense_record(
            chosen,
            base_scenario=base_scenario,
            baseline_outcome=baseline_outcome,
            catalog=catalog,
            settings=settings,
            weights=weights,
            assumptions=tuple(assumptions),
        )
    else:
        result.update(accepted_damage=round(baseline_damage, 4))
    return result, chosen, chosen_record, assumptions, limitations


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


def _project_macro_elixir(
    economy: BattleEconomy | None,
    current_elixir: float,
    current_elapsed: float,
    next_elapsed: float,
) -> float:
    """Project elixir at ``next_elapsed`` using the economy or phase rates."""
    model = (
        economy.model
        if economy is not None and economy.in_battle
        else ElixirModel.from_game_data()
    )
    projected = model.advance(current_elixir, current_elapsed, next_elapsed)
    return float(min(projected[0], model.max_elixir))


def _tank_build_up_speed(
    first: _EvaluatedCandidate,
    catalog: Catalog,
    settings: StrategySettings,
) -> tuple[float, float] | None:
    """Tank walking speed (tiles/s) and deploy time for a build-up opener."""
    if not first.placement.reason.startswith("tactical_tank_behind_king"):
        return None
    unit_key = first.info.primary_unit
    if unit_key is None:
        return None
    try:
        stats = catalog.unit_stats(
            first.card.name, unit_key, settings.own_level
        )
    except CatalogError:
        return None
    speed_tps = mechanics.speed_tiles_per_second(stats.speed)
    if speed_tps is None or speed_tps <= 0:
        return None
    return speed_tps, float(stats.deploy_time or 0.0)


def _support_behind_tank_placement(
    state: State,
    *,
    support_card: Card,
    tank_card_name: str,
    tank_start: Point,
    tank_speed: float,
    tank_deploy: float,
    relative_delay: float,
    settings: StrategySettings,
) -> PlacementCandidate | None:
    """Derive a support tile behind the tank's projected walking position."""
    tactics = settings.tactics
    left_hp = state.towers.left_enemy_princess.hp
    right_hp = state.towers.right_enemy_princess.hp
    if tank_start[0] < WIDTH / 2:
        target_name = "left_enemy_princess" if left_hp != 0 else "enemy_king"
    else:
        target_name = "right_enemy_princess" if right_hp != 0 else "enemy_king"
    target = TOWER_CENTRES.get(target_name)
    if target is None:
        return None
    arena = default_arena()
    path = arena.path(tank_start, target)
    walked = max(0.0, relative_delay - tank_deploy) * tank_speed
    tank_point = arena.advance_along_path(tank_start, path, walked)
    offset = tactics.support_behind_tank_offset
    behind = max(1.0, abs(float(offset[0])))
    lateral = float(offset[1])
    support_distance = max(0.0, walked - behind)
    base = arena.advance_along_path(tank_start, path, support_distance)
    support_point = (base[0] + lateral, base[1])
    legal = sorted(
        {(int(x), int(y)) for x, y in plays.tiles_for(support_card, state)}
    )
    if not legal:
        return None
    max_distance = tactics.support_behind_tank_max_distance
    ranked: list[tuple[float, float, int, int]] = []
    for tile_x, tile_y in legal:
        point = tile_centre(tile_x, tile_y)
        gap = mechanics.distance_between(point, support_point)
        tank_gap = mechanics.distance_between(point, tank_point)
        if max_distance > 0 and tank_gap > max_distance + 1e-9:
            continue
        ranked.append((gap, tank_gap, tile_x, tile_y))
    if not ranked:
        return None
    ranked.sort()
    _, _, tile_x, tile_y = ranked[0]
    return PlacementCandidate(
        tile_x,
        tile_y,
        tile_centre(tile_x, tile_y),
        (
            f"macro_support_behind_tank: {support_card.name} behind "
            f"{tank_card_name} projected at "
            f"({tank_point[0]:.1f}, {tank_point[1]:.1f})"
        ),
    )


def _scenario_score(
    scenario: Scenario,
    *,
    baseline_outcome: dict[str, float],
    cost: float,
    catalog: Catalog,
    weights: StrategyWeights,
) -> tuple[
    SimulationResult,
    dict[str, float],
    dict[str, float],
    dict[str, float],
    float,
]:
    result = run_simulation(scenario, catalog=catalog)
    outcome = outcome_vector(result, elixir_spent=cost)
    delta = {
        key: outcome.get(key, 0.0) - baseline_outcome.get(key, 0.0)
        for key in outcome
    }
    terms = score_terms(delta, cost=cost, weights=weights)
    return result, outcome, delta, terms, float(sum(terms.values()))


def _macro_extra_terms(
    *,
    delta: Mapping[str, float],
    cost: float,
    remaining_elixir: float,
    current_elapsed: float,
    end_elapsed: float,
    model: ElixirModel,
    macro_settings: MacroSettings,
) -> tuple[dict[str, float], float]:
    """Score terms shared by macro plans and their same-horizon competitors.

    ``resource_efficiency`` values dealt damage (enemy tower plus enemy unit
    damage) per elixir spent. ``projected_waste`` is elixir that would
    overflow the capacity cap between the last planned play and the end of
    the macro horizon.
    """
    total_damage = delta.get("enemy_tower_damage", 0.0) + delta.get(
        "enemy_unit_damage", 0.0
    )
    resource_efficiency = total_damage / max(1.0, cost)
    _, projected_waste = model.advance(
        remaining_elixir, current_elapsed, end_elapsed
    )
    extra = {
        "resource_efficiency": (
            resource_efficiency * macro_settings.weight_resource_efficiency
        ),
        "projected_waste": (
            -projected_waste * macro_settings.weight_projected_waste
        ),
    }
    return extra, projected_waste


def _evaluate_macro_competitor(
    *,
    macro_base_scenario: Scenario,
    macro_baseline_outcome: dict[str, float],
    evaluated: Sequence[_EvaluatedCandidate],
    plans: Sequence[TacticalPlan],
    catalog: Catalog,
    settings: StrategySettings,
    weights: StrategyWeights,
    model: ElixirModel,
    current_elixir: float,
    elapsed: float,
) -> dict[str, object]:
    """Best single/two-card play re-simulated over the macro horizon.

    A macro plan has to beat this same-horizon competitor by
    ``macro.override_margin`` (a fraction of the competitor's score) before
    it is allowed to drive the choice. Without it, a 20s macro plan could
    trivially outscore a 6s single-card evaluation and hijack obvious plays
    such as an Ice Spirit at the bridge.
    """
    macro_settings = settings.macro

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
    singles = list(best_per_hand.values())
    for item in ordered:
        if len(singles) >= macro_settings.max_first_candidates:
            break
        if item not in singles:
            singles.append(item)
    singles = singles[: macro_settings.max_first_candidates]

    best_single_score: float | None = None
    best_single_label: str | None = None
    for item in singles:
        scenario = _add_card_to_scenario(
            macro_base_scenario,
            item.card,
            item.info,
            item.placement.point,
            settings.own_level,
            delay=0.0,
            duration=macro_settings.horizon,
        )
        _, _, delta, terms, _ = _scenario_score(
            scenario,
            baseline_outcome=macro_baseline_outcome,
            cost=item.cost,
            catalog=catalog,
            weights=weights,
        )
        extra, _ = _macro_extra_terms(
            delta=delta,
            cost=item.cost,
            remaining_elixir=max(0.0, current_elixir - item.cost),
            current_elapsed=elapsed,
            end_elapsed=elapsed + macro_settings.horizon,
            model=model,
            macro_settings=macro_settings,
        )
        terms.update(extra)
        score = float(sum(terms.values()))
        if best_single_score is None or score > best_single_score:
            best_single_score = score
            best_single_label = item.record.label

    best_two_card_score: float | None = None
    best_two_card_label: str | None = None
    by_step: dict[
        tuple[int | None, int | None, int | None], _EvaluatedCandidate
    ] = {}
    for item in evaluated:
        record = item.record
        by_step.setdefault(
            (record.hand_index, record.tile_x, record.tile_y), item
        )
    pair_limit = max(0, min(len(plans), macro_settings.max_plan_pairs))
    for plan in plans[:pair_limit]:
        first = by_step.get(
            (
                plan.first_hand_index,
                plan.first_tile_x,
                plan.first_tile_y,
            )
        )
        second = by_step.get(
            (
                plan.follow_up_hand_index,
                plan.follow_up_tile_x,
                plan.follow_up_tile_y,
            )
        )
        if first is None or second is None:
            continue
        scenario = _add_card_to_scenario(
            macro_base_scenario,
            first.card,
            first.info,
            first.placement.point,
            settings.own_level,
            delay=0.0,
            duration=macro_settings.horizon,
        )
        scenario = _add_card_to_scenario(
            scenario,
            second.card,
            second.info,
            second.placement.point,
            settings.own_level,
            delay=plan.follow_up_delay,
            duration=macro_settings.horizon,
        )
        _, _, delta, terms, _ = _scenario_score(
            scenario,
            baseline_outcome=macro_baseline_outcome,
            cost=plan.total_cost,
            catalog=catalog,
            weights=weights,
        )
        after_first = max(0.0, current_elixir - first.cost)
        before_second, _ = model.advance(
            after_first,
            elapsed,
            elapsed + max(0.0, plan.follow_up_delay),
        )
        extra, _ = _macro_extra_terms(
            delta=delta,
            cost=plan.total_cost,
            remaining_elixir=max(0.0, before_second - second.cost),
            current_elapsed=elapsed + max(0.0, plan.follow_up_delay),
            end_elapsed=elapsed + macro_settings.horizon,
            model=model,
            macro_settings=macro_settings,
        )
        terms.update(extra)
        score = float(sum(terms.values()))
        if best_two_card_score is None or score > best_two_card_score:
            best_two_card_score = score
            best_two_card_label = plan.label

    candidates = [
        score
        for score in (best_single_score, best_two_card_score)
        if score is not None
    ]
    competitor_best = max(candidates) if candidates else 0.0
    required = (
        competitor_best * (1.0 + macro_settings.override_margin)
        if competitor_best > 0
        else 0.0
    )
    return {
        "horizon": macro_settings.horizon,
        "override_margin": macro_settings.override_margin,
        "baseline_ally_tower_damage": round(
            macro_baseline_outcome["ally_tower_damage"], 4
        ),
        "baseline_enemy_tower_damage": round(
            macro_baseline_outcome["enemy_tower_damage"], 4
        ),
        "best_single_score": (
            None if best_single_score is None else round(best_single_score, 4)
        ),
        "best_single_label": best_single_label,
        "best_two_card_score": (
            None
            if best_two_card_score is None
            else round(best_two_card_score, 4)
        ),
        "best_two_card_label": best_two_card_label,
        "best_competitor_score": round(competitor_best, 4),
        "required_score": round(required, 4),
        "chosen": False,
    }


def _evaluate_macro_plans(
    *,
    state: State,
    base_scenario: Scenario,
    baseline_outcome: dict[str, float],
    evaluated: Sequence[_EvaluatedCandidate],
    plans: Sequence[TacticalPlan],
    catalog: Catalog,
    settings: StrategySettings,
    weights: StrategyWeights,
    economy: BattleEconomy | None,
    opponent_context: Mapping[str, object] | None = None,
) -> tuple[list[MacroPlan], dict[str, object]]:
    """Simulate extended multi-play sequences with elixir regeneration.

    Every plan is scored against a same-horizon do-nothing baseline and must
    beat the best single/two-card play, re-simulated over the same horizon,
    by ``macro.override_margin`` before it can drive the choice. Build-up
    openers (a tank behind the king) wait until the tank has walked
    ``macro.support_min_advance`` tiles and place their support behind the
    tank's projected position along its path. Follow-up timing is searched
    until the planned card is affordable under the reserve rule (unless the
    emergency override is active).
    """
    macro_settings = settings.macro
    if (
        not macro_settings.enabled
        or macro_settings.max_plan_pairs < 1
        or len(evaluated) < 2
    ):
        return [], {}

    # Get current elixir from economy tracker or fall back to screen reading.
    if economy is not None and economy.in_battle:
        current_elixir = float(economy.elixir_lower_bound)
        elapsed = economy.model_elapsed
        timer_known = economy.timer_known
        model = economy.model
    else:
        current_elixir = float(state.elixir)
        elapsed = game_data.seconds_since_start(state.timer)
        timer_known = elapsed is not None
        model = ElixirModel.from_game_data()

    if elapsed is None:
        elapsed = 0.0
        timer_known = False

    limitations: list[str] = []
    assumptions = [
        (
            "Macro planning projects elixir from the economy tracker's model "
            "and compares every plan against a same-horizon do-nothing "
            "baseline."
        ),
        (
            "A macro plan drives the choice only when its same-horizon score "
            "beats the best re-simulated single/two-card play by "
            f"macro.override_margin {macro_settings.override_margin:g} "
            "(fraction of that competitor's score)."
        ),
        (
            "Build-up support is projected behind the tank along its path and "
            "is scheduled only after the tank has walked at least "
            f"{macro_settings.support_min_advance:g} tiles; the projection "
            "assumes the tank is not blocked, slowed or killed."
        ),
    ]

    if not timer_known:
        limitations.append(
            "Battle timer not readable; macro elixir regeneration uses "
            "starting phase rates from the current elapsed estimate."
        )
    if economy is None or not economy.in_battle:
        limitations.append(
            "No economy tracker available; macro planning uses screen elixir "
            "only and cannot project observed regeneration."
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

    # Same-horizon do-nothing baseline: a 20s plan must not be compared with
    # a 6s (or 0.5s) base-horizon outcome.
    macro_base_scenario = replace(
        base_scenario, duration=macro_settings.horizon
    )
    macro_baseline_result = run_simulation(
        macro_base_scenario, catalog=catalog
    )
    macro_baseline_outcome = outcome_vector(
        macro_baseline_result, elixir_spent=0.0
    )
    for reason in macro_baseline_result.incomplete_reasons:
        if reason not in limitations:
            limitations.append(reason)

    competitor_context = _evaluate_macro_competitor(
        macro_base_scenario=macro_base_scenario,
        macro_baseline_outcome=macro_baseline_outcome,
        evaluated=evaluated,
        plans=plans,
        catalog=catalog,
        settings=settings,
        weights=weights,
        model=model,
        current_elixir=current_elixir,
        elapsed=elapsed,
    )
    required_score = float(competitor_context["required_score"])
    risk_factor = (
        float(opponent_context.get("risk_factor", 0.0))
        if opponent_context is not None
        else 0.0
    )
    commitment_risk = settings.opponent.commitment_risk
    competitor_context["opponent_risk_factor"] = risk_factor
    competitor_context["opponent_commitment_risk"] = commitment_risk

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

    firsts: list[_EvaluatedCandidate] = []
    seen_firsts: set[tuple[int | None, int | None, int | None]] = set()

    def add_first(item: _EvaluatedCandidate) -> None:
        record = item.record
        key = (record.hand_index, record.tile_x, record.tile_y)
        if key in seen_firsts:
            return
        seen_firsts.add(key)
        firsts.append(item)

    for hand_index in sorted(best_per_hand):
        add_first(best_per_hand[hand_index])
    # Keep one build-up opener per hand even when another placement of the
    # same hand/card has a better base-horizon score; the simulation over
    # the macro horizon decides build-up versus bridge.
    build_up_hands: set[int | None] = set()
    for item in ordered:
        hand_index = item.record.hand_index
        if hand_index in build_up_hands:
            continue
        if item.placement.reason.startswith("tactical_tank_behind_king"):
            build_up_hands.add(hand_index)
            add_first(item)
    firsts.sort(key=order)
    firsts = firsts[: macro_settings.max_first_candidates]

    macro_plans: list[MacroPlan] = []
    for first in firsts:
        if len(macro_plans) >= macro_settings.max_plan_pairs:
            break
        first_cost = first.cost
        if current_elixir + 1e-9 < first_cost:
            continue

        scenario = _add_card_to_scenario(
            macro_base_scenario,
            first.card,
            first.info,
            first.placement.point,
            settings.own_level,
            delay=0.0,
            duration=macro_settings.horizon,
        )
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
        remaining_elixir = current_elixir - first_cost
        current_elapsed = elapsed
        used_hand_indices: set[int] = set()
        if first.record.hand_index is not None:
            used_hand_indices.add(first.record.hand_index)
        build_up = (
            _tank_build_up_speed(first, catalog, settings)
            if first.placement.reason.startswith("tactical_tank_behind_king")
            else None
        )

        for _depth in range(1, macro_settings.max_plan_depth):
            remaining_horizon = macro_settings.horizon - (
                current_elapsed - elapsed
            )
            if remaining_horizon <= 1e-9:
                break
            base_delay = settings.follow_up_delay
            if build_up is not None and len(steps) == 1:
                tank_speed, tank_deploy = build_up
                base_delay = max(
                    base_delay,
                    tank_deploy
                    + macro_settings.support_min_advance
                    / max(tank_speed, 1e-9),
                )

            chosen: _EvaluatedCandidate | None = None
            chosen_delay = 0.0
            chosen_projected_elixir = remaining_elixir
            for candidate in ordered:
                hand_index = candidate.record.hand_index
                if hand_index in used_hand_indices:
                    continue
                reserve = 0.0 if emergency else macro_settings.reserve_elixir
                target = candidate.cost + reserve
                wait = model.time_until(
                    remaining_elixir,
                    target,
                    current_elapsed,
                    horizon=remaining_horizon,
                )
                if wait is None:
                    continue
                delay = max(base_delay, wait)
                if delay >= remaining_horizon - 1e-9:
                    continue
                next_elapsed = current_elapsed + delay
                projected_elixir, _ = model.advance(
                    remaining_elixir, current_elapsed, next_elapsed
                )
                if projected_elixir + 1e-9 < target:
                    continue
                chosen = candidate
                chosen_delay = delay
                chosen_projected_elixir = projected_elixir
                break
            if chosen is None:
                break

            placement = chosen.placement
            if (
                build_up is not None
                and len(steps) == 1
                and chosen.info.spell is None
            ):
                tank_speed, tank_deploy = build_up
                support = _support_behind_tank_placement(
                    state,
                    support_card=chosen.card,
                    tank_card_name=first.card.name,
                    tank_start=first.placement.point,
                    tank_speed=tank_speed,
                    tank_deploy=tank_deploy,
                    relative_delay=chosen_delay,
                    settings=settings,
                )
                if support is not None:
                    placement = support

            next_elapsed = current_elapsed + chosen_delay
            scenario = _add_card_to_scenario(
                scenario,
                chosen.card,
                chosen.info,
                placement.point,
                settings.own_level,
                delay=chosen_delay,
                duration=macro_settings.horizon,
            )
            steps.append(
                {
                    "hand_index": chosen.record.hand_index,
                    "card_key": chosen.card.name,
                    "tile_x": placement.tile_x,
                    "tile_y": placement.tile_y,
                    "cost": chosen.cost,
                    "delay": next_elapsed - elapsed,
                    "placement_reason": placement.reason,
                }
            )
            total_cost += chosen.cost
            if chosen.record.hand_index is not None:
                used_hand_indices.add(chosen.record.hand_index)
            remaining_elixir = chosen_projected_elixir - chosen.cost
            current_elapsed = next_elapsed
            if len(steps) >= macro_settings.max_plan_depth:
                break

        if len(steps) < 2:
            continue

        result, outcome, delta, terms, score = _scenario_score(
            scenario,
            baseline_outcome=macro_baseline_outcome,
            cost=total_cost,
            catalog=catalog,
            weights=weights,
        )
        extra, projected_waste = _macro_extra_terms(
            delta=delta,
            cost=total_cost,
            remaining_elixir=remaining_elixir,
            current_elapsed=current_elapsed,
            end_elapsed=elapsed + macro_settings.horizon,
            model=model,
            macro_settings=macro_settings,
        )
        terms.update(extra)
        total_damage = delta.get("enemy_tower_damage", 0.0) + delta.get(
            "enemy_unit_damage", 0.0
        )
        resource_efficiency = total_damage / max(1.0, total_cost)
        score = float(sum(terms.values()))
        risk_penalty = (
            max(0.0, score) * commitment_risk * risk_factor
            if settings.opponent.enabled
            else 0.0
        )
        if risk_penalty > 1e-12:
            terms["opponent_commitment_risk"] = -risk_penalty
            score = float(sum(terms.values()))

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

        plan_limitations = list(limitations)
        for item_reason in result.incomplete_reasons:
            if item_reason not in plan_limitations:
                plan_limitations.append(item_reason)

        label_parts = [
            f"{step['card_key']} at ({step['tile_x']}, {step['tile_y']})"
            for step in steps
        ]
        label = " + ".join(label_parts)

        explanation = [
            (
                f"Macro plan with {len(steps)} plays over "
                f"{steps[-1]['delay']:.1f}s (macro horizon "
                f"{macro_settings.horizon:.1f}s, kind {kind})."
            ),
            (
                "Same-horizon competitor: best single/two-card play "
                f"{float(competitor_context['best_competitor_score']):+.2f}; "
                f"required with margin "
                f"{macro_settings.override_margin:g} is "
                f"{required_score:+.2f}; this plan scored {score:+.2f}."
            ),
        ]
        if build_up is not None and len(steps) >= 2:
            explanation.append(
                "Build-up: tank opener "
                f"{first.card.name} at "
                f"({first.placement.tile_x}, {first.placement.tile_y}); "
                "support placed behind the tank's projected position after "
                "it has walked at least "
                f"{macro_settings.support_min_advance:g} tiles."
            )
        if emergency:
            explanation.append(
                "Emergency override: reserve elixir rule suspended."
            )
        if risk_penalty > 1e-12:
            explanation.append(
                "Opponent commitment risk: opponent elixir upper bound "
                f"{opponent_context.get('elixir_high') if opponent_context else '?'} "
                f"at confidence "
                f"{opponent_context.get('confidence') if opponent_context else '?'} "
                f"(risk factor {risk_factor:.2f}, max discount "
                f"{commitment_risk:.0%}) reduces the positive score by "
                f"{risk_penalty:.2f}."
            )
        if macro_settings.weight_resource_efficiency > 0:
            explanation.append(
                f"Resource efficiency: {resource_efficiency:.1f} damage/elixir."
            )
        if macro_settings.weight_projected_waste > 0 and projected_waste > 0:
            explanation.append(
                f"Projected capacity waste: {projected_waste:.1f} elixir."
            )

        macro_plans.append(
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
                limitations=tuple(plan_limitations),
                explanation=tuple(explanation),
                reserve_elixir=(
                    macro_settings.reserve_elixir if not emergency else 0.0
                ),
                emergency_override=emergency,
            )
        )

    macro_plans.sort(key=lambda plan: (-plan.score, plan.label))
    competitor_context["plan_count"] = len(macro_plans)
    competitor_context["best_macro_score"] = (
        round(macro_plans[0].score, 4) if macro_plans else None
    )
    competitor_context["macro_qualifies"] = bool(
        macro_plans and macro_plans[0].score > required_score + 1e-9
    )
    return macro_plans, competitor_context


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
        opponent_read = (
            economy.opponent_read() if economy is not None else None
        )
        opponent_context = _opponent_context(opponent_read, settings)
        if opponent_read is not None:
            for line in opponent_read.assumptions:
                if line not in assumptions:
                    assumptions.append(line)
            for line in opponent_read.limitations:
                if line not in limitations_list:
                    limitations_list.append(line)
        elif settings.opponent.enabled:
            limitations_list.append(
                "No opponent belief is available (no live battle tracker or "
                "no opponent cards observed yet); opponent commitment risk "
                "and support urgency were not applied."
            )
        if settings.opponent.enabled:
            assumptions.append(
                "Opponent belief use (heuristics, not game data): present "
                "threats become urgent when the opponent elixir upper bound >= "
                f"{settings.opponent.support_elixir:g} at confidence >= "
                f"{settings.opponent.min_confidence:g}; a macro plan's positive "
                "score is discounted by up to "
                f"{settings.opponent.commitment_risk:.0%}, scaled by elixir "
                f"upper bound / {settings.opponent.threat_elixir:g} and "
                "confidence."
            )
        if settings.tactical or settings.defense.enabled:
            assessment = assess_tactics(
                state,
                catalog=catalog,
                settings=settings.tactics,
                opponent_level=settings.opponent_level,
            )
            if settings.tactical:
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
        endgame = _assess_endgame(state, economy, settings)
        assumptions.extend(endgame.assumptions)
        for reason in endgame.limitations:
            if reason not in limitations_list:
                limitations_list.append(reason)
        endgame_weights = _endgame_weights(weights, endgame.damage_multiplier)
        endgame_record = {
            "enabled": settings.endgame.enabled,
            "time_left": (
                None
                if endgame.time_left is None
                else round(endgame.time_left, 3)
            ),
            "elapsed": (
                None if endgame.elapsed is None else round(endgame.elapsed, 3)
            ),
            "in_overtime": endgame.in_overtime,
            "in_endgame": endgame.in_endgame,
            "elixir_phase": endgame.elixir_phase,
            "seconds_per_elixir": endgame.seconds_per_elixir,
            "ally_total_hp": round(endgame.ally_total_hp, 1),
            "enemy_total_hp": round(endgame.enemy_total_hp, 1),
            "tower_hp_lead": round(endgame.tower_hp_lead, 1),
            "tower_hp_lead_fraction": round(endgame.tower_hp_lead_fraction, 3),
            "behind": endgame.behind,
            "ahead": endgame.ahead,
            "damage_multiplier": endgame.damage_multiplier,
            "defense_factor": endgame.defense_factor,
            "reason": "",
        }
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
        (
            defense_result,
            defense_choice,
            defense_record,
            defense_assumptions,
            defense_limitations,
        ) = _evaluate_defense(
            state,
            assessment,
            base_scenario,
            baseline_outcome,
            catalog,
            settings,
            endgame_weights,
            opponent_context,
            defense_factor=endgame.defense_factor,
        )
        for reason in defense_assumptions:
            if reason not in assumptions:
                assumptions.append(reason)
        for reason in defense_limitations:
            if reason not in limitations_list:
                limitations_list.append(reason)
        if defense_record is not None:
            assert defense_choice is not None
            defense_record = replace(
                defense_record,
                assumptions=tuple(
                    dict.fromkeys((*defense_record.assumptions, *assumptions))
                ),
                limitations=tuple(
                    dict.fromkeys(
                        (*defense_record.limitations, *limitations_list)
                    )
                ),
            )
            defense_explanation = [
                f"Defense-first: {defense_result['reason']}",
                (
                    f"Chose defensive play {defense_record.label} "
                    f"(standard-horizon score {defense_record.score:+.2f}; "
                    "defense prevented "
                    f"{defense_result['prevented_damage']:.1f} tower HP "
                    f"over {defense_result['horizon']:.1f}s for "
                    f"{defense_result['cost']:g} elixir)."
                ),
                *defense_record.explanation,
            ]
            if limitations_list:
                defense_explanation.append(
                    "Calculation limitations: "
                    + "; ".join(limitations_list[:5])
                    + (" ..." if len(limitations_list) > 5 else "")
                )
        else:
            defense_explanation = []
        defense_fires = defense_record is not None
        evaluated: list[_EvaluatedCandidate] = []
        points = _candidate_points(state)
        left_dead = state.towers.left_enemy_princess.hp == 0
        right_dead = state.towers.right_enemy_princess.hp == 0
        affordable = plays.affordable_hand(state)
        for hand_index, card in affordable:
            cost = float(_card_min_cost(card))
            # Determine if this card is in evolved form on this frame.
            is_evo = (
                state.evo_active is not None
                and hand_index < len(state.evo_active)
                and state.evo_active[hand_index]
            )
            # Resolve card info: try evolved form first, then base card.
            info = None
            evo_info = None
            if is_evo:
                try:
                    evo_info = catalog.card(f"{card.name}_ev1")
                except CatalogError:
                    evo_info = None
            if evo_info is not None:
                info = evo_info
            else:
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
            # If the card is evolved but we don't have dedicated evolved stats,
            # apply a small elixir discount to reflect the evolved card's power.
            evo_bonus = 0.0
            if is_evo and info.card_type != "spell":
                evo_bonus = 0.15  # ~15% score bonus for evolved cards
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
                terms = score_terms(delta, cost=cost, weights=endgame_weights)
                score = sum(terms.values()) + evo_bonus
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
                    is_evolution=is_evo,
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
        # Bounded opponent-response pricing: for the top raw-scoring
        # single-card candidates, predict the worst reply the opponent could
        # afford from their believed deck/elixir and subtract a weighted
        # fraction of its threat from the candidate's score. Only the top few
        # candidates are priced to bound decision latency, and only when the
        # opponent belief can bound a reply and defense is not already taking
        # priority.
        response_summary: dict[str, object] = {}
        if (
            not defense_fires
            and settings.opponent_response.enabled
            and settings.response_risk_weight > 0
            and settings.response_max_candidates > 0
            and opponent_read is not None
            and opponent_read.elapsed is not None
            and opponent_read.elixir_high is not None
            and opponent_read.confidence + 1e-9
            >= settings.opponent_response.min_confidence
            and evaluated
        ):
            raw_order = sorted(
                range(len(evaluated)),
                key=lambda index: (
                    -evaluated[index].record.score,
                    evaluated[index].record.label,
                    evaluated[index].record.hand_index
                    if evaluated[index].record.hand_index is not None
                    else -1,
                ),
            )
            adjusted_evaluated = list(evaluated)
            for index in raw_order[: settings.response_max_candidates]:
                item = evaluated[index]
                if item.record.score <= 0.0:
                    continue
                our_play = OurPlay(
                    card=item.card,
                    info=item.info,
                    point=item.placement.point,
                    cost=item.cost,
                    unit_key=item.info.primary_unit,
                    is_spell=item.info.spell is not None,
                )
                prediction = predict_opponent_responses(
                    state=state,
                    assessment=assessment,
                    our_play=our_play,
                    catalog=catalog,
                    settings=settings.opponent_response,
                    economy=economy,
                )
                for reason in prediction.assumptions:
                    if reason not in assumptions:
                        assumptions.append(reason)
                for reason in prediction.limitations:
                    if reason not in limitations_list:
                        limitations_list.append(reason)
                best_reply = prediction.best_response
                if best_reply is None or best_reply.threat_score <= 0.0:
                    continue
                penalty = (
                    settings.response_risk_weight
                    * best_reply.threat_score
                    * max(0.0, min(1.0, best_reply.confidence))
                )
                if penalty <= 0.0:
                    continue
                risk_terms = dict(item.record.terms)
                risk_terms["opponent_response_risk"] = -penalty
                new_score = item.record.score - penalty
                reply_placement = best_reply.placement
                reply_text = (
                    f"{best_reply.card_key} at "
                    f"({reply_placement.tile_x}, {reply_placement.tile_y})"
                    if reply_placement is not None
                    else best_reply.card_key
                )
                response_explanation = (
                    f"Opponent response risk: worst predicted reply "
                    f"{reply_text} after {best_reply.delay:.1f}s has threat "
                    f"{best_reply.threat_score:.2f} at confidence "
                    f"{best_reply.confidence:.2f}; weighted at "
                    f"{settings.response_risk_weight:g} subtracts "
                    f"{penalty:.2f} from the raw score "
                    f"{item.record.score:+.2f} -> {new_score:+.2f}."
                )
                updated_record = replace(
                    item.record,
                    terms=risk_terms,
                    score=new_score,
                    explanation=(
                        *item.record.explanation,
                        response_explanation,
                    ),
                )
                adjusted_evaluated[index] = _EvaluatedCandidate(
                    record=updated_record,
                    card=item.card,
                    info=item.info,
                    placement=item.placement,
                    cost=item.cost,
                )
                response_summary[item.record.label] = {
                    "raw_score": round(item.record.score, 4),
                    "adjusted_score": round(new_score, 4),
                    "risk_penalty": round(penalty, 4),
                    "best_response": best_reply.to_dict(),
                    "evaluated_count": prediction.evaluated_count,
                    "responses_considered": len(prediction.responses),
                }
            evaluated = adjusted_evaluated
            ranked = sorted(
                (item.record for item in evaluated),
                key=lambda item: (
                    -item.score,
                    item.label,
                    item.hand_index if item.hand_index is not None else -1,
                ),
            )
            if response_summary:
                response_summary["risk_weight"] = settings.response_risk_weight
                response_summary["max_candidates_priced"] = (
                    settings.response_max_candidates
                )
                response_summary["note"] = (
                    "Opponent-response pricing applies to the top "
                    "single-card candidates only; two-card and macro plans "
                    "reuse the adjusted first-card records without being "
                    "re-priced as sequences."
                )
        # Elixir conservation: only play an offensive card when its score
        # clears the threshold. When elixir is low, the threshold is raised
        # so the bot holds elixir for higher-value cards. Defense is never
        # affected by this -- the defense-first gate runs independently.
        elixir = settings.elixir
        base_threshold = elixir.min_score_threshold
        effective_threshold = base_threshold
        conserving = False
        if elixir.enabled and state.elixir < elixir.min_elixir_for_offense:
            effective_threshold = base_threshold * (
                elixir.elixir_conservation_multiplier
            )
            conserving = True
        best_single = (
            ranked[0]
            if ranked and ranked[0].score > effective_threshold
            else None
        )
        plans = _evaluate_plans(
            state=state,
            base_scenario=base_scenario,
            baseline_outcome=baseline_outcome,
            evaluated=evaluated,
            catalog=catalog,
            settings=settings,
            weights=endgame_weights,
        )
        best_plan = (
            plans[0]
            if plans and plans[0].score > effective_threshold
            else None
        )

        # Tower-sacrifice evaluation (endgame only, never in the opening).
        # Decides whether to let a threatened princess tower die and keep the
        # elixir for a counter-play instead of defending it.
        (
            sacrifice_record,
            sacrifice_accepted,
            sacrifice_assumptions,
            sacrifice_limitations,
        ) = _evaluate_tower_sacrifice(
            state,
            assessment,
            endgame,
            settings,
            ranked,
            baseline_outcome,
        )
        for reason in sacrifice_assumptions:
            if reason not in assumptions:
                assumptions.append(reason)
        for reason in sacrifice_limitations:
            if reason not in limitations_list:
                limitations_list.append(reason)

        # Macro planning (extended multi-play sequences with elixir regeneration).
        macro_plans, macro_context = _evaluate_macro_plans(
            state=state,
            base_scenario=base_scenario,
            baseline_outcome=baseline_outcome,
            evaluated=evaluated,
            plans=plans,
            catalog=catalog,
            settings=settings,
            weights=endgame_weights,
            economy=economy,
            opponent_context=opponent_context,
        )
        macro_qualifies = bool(macro_context.get("macro_qualifies"))
        best_macro_plan = (
            macro_plans[0]
            if macro_qualifies
            and macro_plans
            and macro_plans[0].score > effective_threshold
            else None
        )
        for reason in best_macro_plan.limitations if best_macro_plan else ():
            if reason not in limitations_list:
                limitations_list.append(reason)

        chosen: CandidateRecord | None = None
        chosen_plan: TacticalPlan | None = None
        chosen_macro_plan: MacroPlan | None = None
        decision_basis: str = "none"
        # A macro plan drives the choice only when it beats the same-horizon
        # best single/two-card play by macro.override_margin. Otherwise a
        # positive single card wins, and two-card planning is used when no
        # single card pays for itself.
        if sacrifice_accepted:
            # Tower sacrifice: do not defend, keep the elixir, and let the
            # counter-play below drive the choice. The defense gate's
            # preference is overridden only in endgame and only when the
            # counter-play secures a king trade or saves more tower HP
            # elsewhere than the sacrificed princess is worth.
            defense_result = dict(defense_result)
            defense_result["action"] = "sacrifice_tower"
            defense_result["chosen"] = False
            defense_result["accepted_damage"] = round(
                max(
                    0.0,
                    float(baseline_outcome["ally_tower_damage"]),
                ),
                4,
            )
        if defense_fires:
            chosen = defense_record
            decision_basis = "defense"
        else:
            # A macro plan drives the choice only when it beats the same-horizon
            # best single/two-card play by macro.override_margin. Otherwise a
            # positive single card wins, and two-card planning is used when no
            # single card pays for itself.
            if best_macro_plan is not None:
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
                    macro_context["chosen"] = True
                    decision_basis = "macro_plan"
            elif best_single is not None:
                chosen = best_single
                decision_basis = "candidate"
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
                    decision_basis = "plan"

        explanation: list[str] = [
            f"Compared {len(ranked)} candidate placements against doing nothing over {settings.horizon:.1f}s ({baseline_result.duration:.1f}s simulated, {baseline_result.ticks} ticks)."
        ]
        if macro_context:
            best_macro_score = macro_context.get("best_macro_score")
            macro_score_text = (
                "none"
                if best_macro_score is None
                else f"{float(best_macro_score):+.2f}"
            )
            best_single_part = (
                "none"
                if macro_context.get("best_single_score") is None
                else f"{float(macro_context['best_single_score']):+.2f} "
                f"({macro_context.get('best_single_label')})"
            )
            best_two_part = (
                "none"
                if macro_context.get("best_two_card_score") is None
                else f"{float(macro_context['best_two_card_score']):+.2f} "
                f"({macro_context.get('best_two_card_label')})"
            )
            explanation.append(
                f"Same-horizon macro check over "
                f"{float(macro_context['horizon']):.1f}s: best single "
                f"{best_single_part}, best two-card {best_two_part}; best "
                f"macro plan {macro_score_text} must beat "
                f"{float(macro_context['required_score']):+.2f} "
                f"(competitor "
                f"{float(macro_context['best_competitor_score']):+.2f} plus "
                f"{float(macro_context['override_margin']):g} margin) to "
                f"drive the choice"
                + (
                    " -> qualifies."
                    if macro_qualifies
                    else " -> not selected."
                )
            )
        if endgame.in_endgame:
            phase_text = (
                f"overtime ({endgame.elixir_phase})"
                if endgame.in_overtime
                else f"{endgame.time_left:.1f}s left ({endgame.elixir_phase})"
            )
            lead_text = (
                f"{endgame.tower_hp_lead:+.0f} HP "
                f"({endgame.tower_hp_lead_fraction:+.0%} of a princess tower)"
            )
            explanation.append(
                f"Endgame: {phase_text}; our tower HP {lead_text}; "
                f"{'behind' if endgame.behind else 'ahead' if endgame.ahead else 'level'}; "
                f"tower-damage terms scaled by {endgame.damage_multiplier:g}, "
                f"defense threshold scaled by {endgame.defense_factor:g}."
            )
        if elixir.enabled:
            conserve_text = (
                f"; conserving elixir (threshold {effective_threshold:g})"
                if conserving
                else ""
            )
            explanation.append(
                f"Elixir: {state.elixir}; play threshold {base_threshold:g}"
                f"{conserve_text}."
            )
        if response_summary:
            priced_parts = [
                (
                    f"{label}: worst reply "
                    f"{data['best_response']['card_key']} threat "
                    f"{float(data['best_response']['threat_score']):.1f} at "
                    f"confidence "
                    f"{float(data['best_response']['confidence']):.2f}, "
                    f"risk -{float(data['risk_penalty']):.2f}"
                )
                for label, data in response_summary.items()
                if isinstance(data, dict)
                and isinstance(data.get("best_response"), dict)
            ]
            if priced_parts:
                explanation.append(
                    "Opponent-response check (bounded worst case): "
                    + "; ".join(priced_parts)
                    + "."
                )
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
        if defense_result.get("action") == "sacrifice_tower":
            explanation.append(
                "Tower sacrifice: letting "
                f"{sacrifice_record.get('tower')} die ({sacrifice_record.get('hp_sacrificed'):.0f} HP) to keep "
                f"{sacrifice_record.get('elixir_kept'):g} elixir for the counter-play."
            )
            cp = sacrifice_record.get("counter_play") or {}
            if cp:
                explanation.append(
                    f"Counter-play {cp.get('label')}: enemy tower damage "
                    f"{cp.get('enemy_tower_damage', 0.0):+.1f}, enemy towers "
                    f"destroyed {cp.get('enemy_towers_destroyed', 0.0):.0f}; "
                    f"king trade {sacrifice_record.get('enemy_king_destroyed')}, "
                    f"ally tower HP saved elsewhere "
                    f"{sacrifice_record.get('ally_tower_saved_elsewhere', 0.0):+.1f}."
                )
            explanation.append(
                f"Sacrifice {'accepted' if sacrifice_accepted else 'rejected'}: "
                f"{sacrifice_record.get('reason', '')}"
            )
        elif defense_result.get("action") in (
            "accept_chip",
            "no_effective_defense",
        ):
            explanation.append(
                f"Defense check: {defense_result.get('reason')}"
            )
        elif defense_fires:
            best_rejected = (
                f"{ranked[0].label} ({ranked[0].score:+.2f})"
                if ranked
                else "none"
            )
            explanation.append(
                "Defense took priority over "
                f"{len(ranked)} offensive candidate(s); best rejected: "
                f"{best_rejected}."
            )
        if limitations_list:
            explanation.append(
                "Calculation limitations: "
                + "; ".join(limitations_list[:5])
                + (" ..." if len(limitations_list) > 5 else "")
            )
        if decision_basis == "none":
            decision_basis = (
                "macro_plan"
                if chosen_macro_plan is not None
                else (
                    "plan"
                    if chosen_plan is not None
                    else ("candidate" if chosen is not None else "none")
                )
            )
        elixir_record = {
            "enabled": elixir.enabled,
            "min_score_threshold": base_threshold,
            "effective_threshold": effective_threshold,
            "conserving": conserving,
            "min_elixir_for_offense": elixir.min_elixir_for_offense,
            "elixir_conservation_multiplier": elixir.elixir_conservation_multiplier,
            "current_elixir": state.elixir,
        }
        return DecisionRecord(
            chosen=chosen,
            no_op=no_op,
            candidates=tuple(ranked),
            horizon=settings.horizon,
            dt=settings.dt,
            elixir=state.elixir,
            weights=endgame_weights.as_dict(),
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
            macro_competitor=macro_context,
            defense=defense_result,
            opponent=opponent_context,
            endgame=endgame_record,
            sacrifice=sacrifice_record,
            elixir_record=elixir_record,
            opponent_responses=response_summary,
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

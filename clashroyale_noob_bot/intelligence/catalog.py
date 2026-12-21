"""Typed, provenance-aware game knowledge used by the intelligence engine.

The catalog resolves statistics by card, unit and level. It never looks a
unit up by name across unrelated cards, and it keeps fallback data visibly
unverified instead of presenting it as current game truth.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import cast

from clashroyale_noob_bot.constants.paths import SRC_DIR
from clashroyale_noob_bot.game import game_data

DATA_DIR = Path(SRC_DIR) / "data"
REFERENCE_PATH = DATA_DIR / "card_level_reference_2026-12-03.json"
BALANCE_PATH = DATA_DIR / "balance_history" / "2026-12.json"

LEGACY_SOURCE = "game_data.json (research export)"
REFERENCE_SOURCE = "crtool_game_data_2026_12_03"
BALANCE_SOURCE = "supercell_december_2026_balance_notes"
TOWER_SOURCE = "game_data.json + TOWER_HITPOINTS"

SCALED_FIELDS = frozenset(
    {"hitpoints", "shield_hitpoints", "damage", "death_damage"}
)

# Labels in the level reference that map to engine statistics. Other labels,
# such as Charge Damage or Crown Tower Damage/Sec, are mechanics that need a
# dedicated model and are deliberately not folded into normal damage.
_DAMAGE_LABELS = (
    "Damage",
    "Area Damage",
    "Ranged Damage",
    "Melee Damage",
    "Damage: 1 Target",
)
_REFERENCE_LABEL_MAP = {
    "Hitpoints": "hitpoints",
    "Shield Hitpoints": "shield_hitpoints",
    "Death Damage": "death_damage",
}
_BALANCE_FIELDS = {
    "damage": "damage",
    "hitpoints": "hitpoints",
    "hit_speed": "hit_speed",
    "sight_range": "sight_range",
}

# Exact mappings for cards whose reference sections do not match a unit's
# display name mechanically. Keys are (card key, unit key).
_SECTION_OVERRIDES: dict[tuple[str, str], str] = {
    ("battle_ram", "barbarian"): "Barbarian",
    ("goblin_hut", "spear_goblin"): "Spear Goblin",
    ("goblin_gang", "spear_goblin"): "Spear Goblin",
    ("goblin_gang", "goblin"): "Goblin",
    ("goblin_drill", "goblin"): "Goblin",
    ("goblin_giant", "spear_goblin"): "Spear Goblin",
}

# Spell effects described in the reference text but not represented by its
# structured numeric fields. The simulator lists these as limitations when
# a spell is cast instead of pretending the effect happened.
#
# Mechanics that do have structured values (stun/freeze/slow durations,
# charge/jump/dash/spawn damage, chain target counts, pierce width/range)
# are exposed by ``Catalog.mechanics_profile`` and calculated by the
# status-returning calculators in ``intelligence.mechanics``. The posts below
# describe only what the entity simulator still does not apply per tick.
UNMODELLED_SPELL_EFFECTS: dict[str, tuple[str, ...]] = {
    "barbarian_barrel": (
        (
            "rolling path and width (reference text: Range 4.5, Width 2.6; "
            "the simulator applies one area hit at the cast point)"
        ),
    ),
    "clone": ("clone duplicates friendly troops",),
    "earthquake": (
        "earthquake damage-over-time, building bonus and slowdown",
    ),
    "freeze": ("freeze duration prevents movement and attacks",),
    "giant_snowball": (
        "knockback and slowdown (reference text states 3s duration)",
    ),
    "goblin_curse": ("curse summoned-goblin effect and tick damage",),
    "graveyard": ("graveyard spawn cadence over its duration",),
    "heal_spirit": ("healing radius and heal effect",),
    "mirror": ("mirror copies the previous card",),
    "poison": ("poison damage-over-time and slowdown",),
    "rage": ("rage speed and attack-rate boost",),
    "royal_delivery": (
        "Royal Recruit delivery after impact (legacy summon count is empty)",
    ),
    "the_log": ("log rolling path and knockback",),
    "tornado": ("tornado pulls troops to its centre",),
    "vines": ("vines root and damage-over-time effect",),
    "void": ("void multi-target damage scaling and lingering zone effect",),
    "zap": ("zap stun duration",),
}

# Card mechanics that the structured data or the simulator does not model,
# beyond the spell effects above. These are modelling gaps, not statistics:
# the reference text describes them but no structured field exists for them.
UNMODELLED_CARD_EFFECTS: dict[str, tuple[str, ...]] = {
    "elixir_collector": (
        (
            "elixir production over its lifetime (reference text: 8 elixir, "
            "15s production speed)"
        ),
    ),
    "skeleton_barrel": (
        (
            "skeleton release on death (reference text: Skeleton Count 7; "
            "the legacy death spawn names no unit)"
        ),
    ),
    "spirit_empress": (
        (
            "dual-mode deployable unit (ground form and mounted form): "
            "legacy card type is spell with two units and no summon count, "
            "so no form is deployed automatically"
        ),
    ),
    "suspicious_bush": (
        (
            "bush goblin release on reaching a target or on destruction "
            "(reference text: Bush Goblin Count 2; legacy card has no "
            "summon count for the goblin)"
        ),
    ),
}

# Required unit statistics in report order. Attack fields do not apply to
# non-attacking buildings, death-only units and spell projectiles; that is
# reported separately from genuinely unknown values.
REQUIRED_UNIT_FIELDS = (
    "hitpoints",
    "damage",
    "hit_speed",
    "first_hit",
    "range",
    "speed",
)
ATTACK_FIELDS = ("damage", "hit_speed", "first_hit", "range")
REQUIRED_SPELL_FIELDS = ("damage", "crown_tower_damage", "radius")

# Reference mechanics that appear as static labels in the "raw_stats_text"
# block of the base form (before the first evolution/alternate section).
_MECHANIC_STATIC_LABELS: dict[str, str] = {
    "stun_duration": "Stun Duration",
    "freeze_duration": "Freeze Duration",
    "slowdown_duration": "Slowdown Duration",
    "slowdown_fraction": "Slowdown Enemies",
    "projectile_range": "Projectile Range",
    "jump_range": "Jump Range",
    "dash_range": "Dash Range",
    "knockback_range": "Knockback Range",
    "chain_targets": "Chained Attacks",
    "width": "Width",
    "radius": "Radius",
    "duration": "Duration",
    "range": "Range",
    "spawn_interval": "Spawn Speed",
    "lifetime": "Lifetime",
    "deploy_time": "Deploy Time",
}

# Reference mechanics stored as per-level columns in the base section table.
_MECHANIC_LEVEL_LABELS: dict[str, str] = {
    "spawn_damage": "Spawn Damage",
    "charge_damage": "Charge Damage",
    "jump_damage": "Jump Damage",
    "dash_damage": "Dash Damage",
}

# Every field carried by MechanicsProfile (for coverage reports and tests).
MECHANIC_FIELDS = (
    "stun_duration",
    "freeze_duration",
    "slowdown_duration",
    "slowdown_fraction",
    "spawn_damage",
    "charge_damage",
    "jump_damage",
    "dash_damage",
    "projectile_range",
    "jump_range",
    "dash_range",
    "knockback_range",
    "chain_targets",
    "width",
    "radius",
    "duration",
    "range",
    "spawn_interval",
    "lifetime",
    "deploy_time",
)

_RANGE_FIELDS = frozenset({"jump_range", "dash_range"})
_SECOND_FIELDS = frozenset(
    {
        "stun_duration",
        "freeze_duration",
        "slowdown_duration",
        "duration",
        "spawn_interval",
        "lifetime",
        "deploy_time",
    }
)
# Spells whose structured fields cannot be read as a flat area-damage hit.
# Values are the reason category used by SpellStats.gap_for.
SPELL_KINDS: dict[str, str] = {
    "clone": "utility",
    "mirror": "utility",
    "graveyard": "spawner",
    "goblin_barrel": "spawner",
    "earthquake": "damage_over_time",
    "goblin_curse": "damage_over_time",
    "poison": "damage_over_time",
    "vines": "damage_over_time",
    "heal_spirit": "deployable_unit",
    "spirit_empress": "deployable_unit",
}


class CatalogError(LookupError):
    """A card, unit or level is not present in the catalog."""


@dataclass(frozen=True)
class Provenance:
    source: str
    status: str
    game_version: str | None = None
    verified_on: str | None = None
    derivation: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        return {
            "source": self.source,
            "status": self.status,
            "game_version": self.game_version,
            "verified_on": self.verified_on,
            "derivation": self.derivation,
        }


LEGACY_PROVENANCE = Provenance(
    source=LEGACY_SOURCE,
    status="unverified_legacy",
    derivation="legacy export scaled with the project's common level table",
)
REFERENCE_PROVENANCE = Provenance(
    source=REFERENCE_SOURCE,
    status="secondary_unverified",
    game_version="17.456.261204",
    verified_on="2026-12-03",
)
BALANCE_PROVENANCE = Provenance(
    source=BALANCE_SOURCE,
    status="verified",
    game_version="December 2026 balance notes",
    verified_on="2026-12-18",
    derivation="official Level 11 value override",
)
TOWER_PROVENANCE = Provenance(
    source=TOWER_SOURCE,
    status="derived_unverified",
    derivation="HP from observed tower table; damage scaled from legacy level 1",
)
ONE_SHOT_PROVENANCE = Provenance(
    source="explicit game mechanics assumption",
    status="assumption",
    derivation="single-use spirit units are removed after their first attack",
)
UNKNOWN_PROVENANCE = Provenance(
    source="no data",
    status="unknown",
    derivation="no value in the legacy export or reference level table",
)
NOT_APPLICABLE_PROVENANCE = Provenance(
    source="not applicable",
    status="not_applicable",
    derivation="the statistic does not apply to this unit's category",
)

# Single-use spirit troops attack once (an explosion) and are then gone.
# Their data rows have no flag for this, so the set is explicit here and the
# simulator reports it as an assumption. Freeze/slow/chain/heal side effects
# are separate mechanics and remain unmodelled.
ONE_SHOT_UNITS = frozenset(
    {"ice_spirit", "fire_spirit", "electro_spirit", "heal_spirit"}
)


class UnknownValueError(ValueError):
    """A calculation asked for a statistic the catalog does not supply.

    Unknown and not-applicable values must not be silently treated as zero.
    """


@dataclass(frozen=True)
class FieldGap:
    """A required statistic that is unknown or does not apply."""

    field: str
    status: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "field": self.field,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SpawnSchedule:
    """A legacy periodic spawn entry (count every interval seconds)."""

    unit_key: str
    count: int
    interval: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "unit_key": self.unit_key,
            "count": self.count,
            "interval": self.interval,
        }


@dataclass(frozen=True)
class UnitStats:
    """One unit's statistics at one level, with per-field provenance."""

    card_key: str
    unit_key: str
    name: str
    level: int
    count: int
    hitpoints: float | None
    shield_hitpoints: float | None
    damage: float | None
    death_damage: float | None
    hit_speed: float | None
    first_hit: float | None
    range: float | None
    sight_range: float | None
    speed: float | None
    collision_radius: float | None
    deploy_time: float | None
    lifetime: float | None
    area_damage_radius: float | None
    mass: float | None
    attacks_air: bool | None
    attacks_ground: bool | None
    targets_only_buildings: bool | None
    building: bool | None
    flying: bool | None
    projectile: bool | None
    one_shot: bool = False
    death_spawns: tuple[tuple[str, int], ...] = ()
    card_type: str = "troop"
    spawns: tuple[SpawnSchedule, ...] = ()
    effect_entity: bool = False
    provenance: dict[str, Provenance] = field(default_factory=dict)

    @property
    def dps(self) -> float | None:
        if self.damage is None or self.hit_speed in (None, 0):
            return None
        return self.damage / self.hit_speed

    @property
    def is_spell_payload(self) -> bool:
        """True for a spell's listed projectile unit (it has no hitpoints)."""
        return self.card_type == "spell" and self.hitpoints is None

    @property
    def category(self) -> str:
        """Explicit statistic category used to separate gaps from N/A fields.

        Non-attacking buildings, spell projectiles and auxiliary death-effect
        placeholders legitimately lack attack statistics. They must not be
        reported as unknown data.
        """
        if self.is_spell_payload:
            return "spell_projectile"
        if self.effect_entity:
            return "auxiliary_effect"
        if self.building:
            return (
                "attacking_building"
                if self.attacks
                else "non_attacking_building"
            )
        if self.attacks:
            return "attacking_unit"
        if self.damage == 0:
            return "non_attacking_unit"
        if self.death_damage is not None:
            return "death_effect_unit"
        return "spawn_effect_unit"

    @property
    def attacks(self) -> bool:
        return self.damage is not None and self.damage > 0

    def _non_attack_reason(self) -> str | None:
        """Why attack statistics do not apply to a unit with no damage."""
        if self.building:
            if self.spawns and self.death_spawns:
                return (
                    "non-attacking building: spawns units on a cadence and "
                    "on death; damage comes from spawned units"
                )
            if self.spawns:
                return (
                    "non-attacking building: spawns units on a cadence; "
                    "damage comes from spawned units"
                )
            if self.death_spawns:
                return (
                    "non-attacking building: spawns a unit on death; "
                    "damage comes from the spawned unit"
                )
            if self.lifetime is not None:
                return (
                    "support building: no attack; time-limited effect "
                    "(lifetime set)"
                )
            return (
                "non-attacking building: no attack or spawn data; attack "
                "fields do not apply"
            )
        if self.death_damage is not None:
            return (
                "no direct attack; damage is dealt on death or by "
                "spawned units"
            )
        if self.death_spawns:
            return (
                "no direct attack; damage is dealt by units spawned on death"
            )
        if self.spawns:
            return "no direct attack; damage is dealt by spawned units"
        return None

    @property
    def field_gaps(self) -> tuple[FieldGap, ...]:
        """Required statistics that are unknown or not applicable."""
        if self.is_spell_payload:
            why = (
                "spell projectile: this card unit is the spell itself, not "
                "a deployed troop; damage and radius come from spell "
                "statistics"
            )
            return tuple(
                FieldGap(name, "not_applicable", why)
                for name in REQUIRED_UNIT_FIELDS
            )
        if self.effect_entity:
            why = (
                "auxiliary effect entity: listed in the card's units as a "
                "death-effect placeholder, not an independently deployable "
                "unit; damage lives in the parent card's death mechanics"
            )
            return tuple(
                FieldGap(name, "not_applicable", why)
                for name in REQUIRED_UNIT_FIELDS
            )
        gaps: list[FieldGap] = []
        if self.hitpoints is None:
            gaps.append(
                FieldGap(
                    "hitpoints",
                    "unknown",
                    "hitpoints absent from the legacy export and reference "
                    "level table",
                )
            )
        if self.attacks:
            for name, reason in (
                ("hit_speed", "attack interval absent from the data"),
                (
                    "first_hit",
                    (
                        "first-hit delay absent from the legacy export and "
                        "reference level table"
                    ),
                ),
                ("range", "attack range absent from the data"),
            ):
                if getattr(self, name) is None:
                    gaps.append(FieldGap(name, "unknown", reason))
        elif self.damage == 0:
            reason = (
                "no direct attack (damage is zero); attack fields do not apply"
            )
            gaps.extend(
                FieldGap(name, "not_applicable", reason)
                for name in ATTACK_FIELDS
            )
        else:
            reason = self._non_attack_reason()
            if reason is not None:
                gaps.extend(
                    FieldGap(name, "not_applicable", reason)
                    for name in ATTACK_FIELDS
                )
            else:
                gaps.append(
                    FieldGap(
                        "damage",
                        "unknown",
                        "damage absent from the data and no spawn or death "
                        "mechanism was found",
                    )
                )
                gaps.extend(
                    FieldGap(
                        name,
                        "unknown",
                        f"{name} absent from the data",
                    )
                    for name in ("hit_speed", "first_hit", "range")
                    if getattr(self, name) is None
                )
        if self.building:
            if self.speed is None:
                gaps.append(
                    FieldGap(
                        "speed",
                        "not_applicable",
                        "static building: movement speed does not apply",
                    )
                )
        elif self.speed is None:
            gaps.append(
                FieldGap(
                    "speed",
                    "unknown",
                    "movement speed absent from the data",
                )
            )
        return tuple(gaps)

    @property
    def missing_fields(self) -> tuple[str, ...]:
        """Required statistics that are unknown (not merely not applicable)."""
        return tuple(
            gap.field for gap in self.field_gaps if gap.status == "unknown"
        )

    @property
    def not_applicable_fields(self) -> tuple[str, ...]:
        """Required statistics that do not apply to this unit's mechanics."""
        return tuple(
            gap.field
            for gap in self.field_gaps
            if gap.status == "not_applicable"
        )

    def gap_for(self, field_name: str) -> FieldGap | None:
        for gap in self.field_gaps:
            if gap.field == field_name:
                return gap
        return None

    def require_number(self, field_name: str) -> float:
        """Return a numeric statistic, or raise if it is unknown/not applicable.

        This is the unknown-value guard: calculations that depend on a
        statistic must not silently substitute zero.
        """
        gap = self.gap_for(field_name)
        if gap is not None:
            raise UnknownValueError(
                f"{self.card_key}/{self.unit_key} level {self.level}: "
                f"{field_name} is {gap.status.replace('_', ' ')} "
                f"({gap.reason})"
            )
        value = getattr(self, field_name, None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise UnknownValueError(
                f"{self.card_key}/{self.unit_key} level {self.level}: "
                f"{field_name} is not a known number"
            )
        return float(value)

    @property
    def can_attack_units(self) -> bool:
        return bool(self.damage) and not bool(self.targets_only_buildings)

    def provenance_of(self, field_name: str) -> Provenance | None:
        return self.provenance.get(field_name)


@dataclass(frozen=True)
class SpellStats:
    card_key: str
    level: int
    damage: float | None
    crown_tower_damage: float | None
    crown_tower_damage_percent: float | None
    radius: float | None
    waves: int
    kind: str = "direct_damage"
    provenance: dict[str, Provenance] = field(default_factory=dict)

    def gap_for(self, field_name: str) -> FieldGap | None:
        """Why a spell statistic is unknown or not applicable, if it is."""
        if field_name not in REQUIRED_SPELL_FIELDS:
            return None
        if getattr(self, field_name) is not None:
            return None
        if self.kind == "utility":
            if field_name == "radius":
                reason = (
                    "utility spell (mirror): copies the previous card; no "
                    "fixed cast radius"
                )
            else:
                reason = "utility spell: no direct damage"
            return FieldGap(field_name, "not_applicable", reason)
        if self.kind == "spawner":
            return FieldGap(
                field_name,
                "not_applicable",
                "spawner spell: no direct spell damage; damage comes from "
                "the spawned units",
            )
        if self.kind == "damage_over_time":
            return FieldGap(
                field_name,
                "not_applicable",
                "damage-over-time spell: a flat value does not apply; tick "
                "damage is an unmodelled effect (see unmodelled spells)",
            )
        if self.kind == "deployable_unit":
            reason = (
                "card lists deployable units, not an area spell; use unit "
                "statistics for this value"
            )
            return FieldGap(field_name, "not_applicable", reason)
        reasons = {
            "damage": (
                "direct-damage spell: damage absent from the legacy export "
                "and reference level table"
            ),
            "crown_tower_damage": (
                "direct-damage spell: crown-tower damage absent from the "
                "legacy export and reference level table"
            ),
            "radius": (
                "cast radius absent from the legacy export and reference "
                "level table"
            ),
        }
        return FieldGap(field_name, "unknown", reasons[field_name])

    @property
    def field_gaps(self) -> tuple[FieldGap, ...]:
        gaps: list[FieldGap] = []
        for name in REQUIRED_SPELL_FIELDS:
            gap = self.gap_for(name)
            if gap is not None:
                gaps.append(gap)
        return tuple(gaps)

    @property
    def missing_fields(self) -> tuple[str, ...]:
        return tuple(
            gap.field for gap in self.field_gaps if gap.status == "unknown"
        )

    def require_number(self, field_name: str) -> float:
        """Return a numeric spell statistic, or raise if it is unavailable."""
        gap = self.gap_for(field_name)
        if gap is not None:
            raise UnknownValueError(
                f"spell {self.card_key} level {self.level}: "
                f"{field_name} is {gap.status.replace('_', ' ')} "
                f"({gap.reason})"
            )
        value = getattr(self, field_name, None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise UnknownValueError(
                f"spell {self.card_key} level {self.level}: "
                f"{field_name} is unknown"
            )
        return float(value)


@dataclass(frozen=True)
class MechanicsProfile:
    """Structured special mechanics for one card (or unit) at one level.

    Values come from the reference level table ("Spawn Damage",
    "Charge Damage", ...) or the base reference text ("Stun Duration",
    "Width", ...). Each known field records its provenance. Anything absent
    stays ``None`` so a calculator returns an explicit unknown instead of
    substituting zero.
    """

    card_key: str
    unit_key: str | None
    level: int
    stun_duration: float | None = None
    freeze_duration: float | None = None
    slowdown_duration: float | None = None
    # Positive magnitude of the speed reduction: -15% is stored as 0.15.
    slowdown_fraction: float | None = None
    spawn_damage: float | None = None
    charge_damage: float | None = None
    jump_damage: float | None = None
    dash_damage: float | None = None
    projectile_range: float | None = None
    jump_range: tuple[float, float] | None = None
    dash_range: tuple[float, float] | None = None
    knockback_range: float | None = None
    chain_targets: int | None = None
    chain_unlimited: bool = False
    width: float | None = None
    radius: float | None = None
    duration: float | None = None
    range: float | None = None
    spawn_interval: float | None = None
    lifetime: float | None = None
    deploy_time: float | None = None
    raw_values: dict[str, str] = field(default_factory=dict)
    provenance: dict[str, Provenance] = field(default_factory=dict)
    conflicts: tuple[str, ...] = ()

    @property
    def known_fields(self) -> tuple[str, ...]:
        known: list[str] = []
        for name in MECHANIC_FIELDS:
            if name == "chain_targets":
                if self.chain_targets is not None or self.chain_unlimited:
                    known.append(name)
            elif getattr(self, name) is not None:
                known.append(name)
        return tuple(known)

    def require_number(self, field_name: str) -> float:
        if field_name in _RANGE_FIELDS:
            raise UnknownValueError(
                f"{self.card_key} level {self.level}: {field_name} is a "
                "range; use require_range"
            )
        value = getattr(self, field_name, None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise UnknownValueError(
                f"{self.card_key} level {self.level}: mechanic "
                f"{field_name} is unknown"
            )
        return float(value)

    def require_range(self, field_name: str) -> tuple[float, float]:
        value = getattr(self, field_name, None)
        if not (isinstance(value, tuple) and len(value) == 2):
            raise UnknownValueError(
                f"{self.card_key} level {self.level}: mechanic "
                f"{field_name} is unknown"
            )
        return (float(value[0]), float(value[1]))


@dataclass(frozen=True)
class Summon:
    unit_key: str
    count: int


@dataclass(frozen=True)
class CardInfo:
    key: str
    name: str
    card_id: int | None
    cost: int
    rarity: str
    card_type: str
    target_anywhere: bool
    summons: tuple[Summon, ...]
    units: tuple[str, ...]
    spell: dict[str, object] | None
    provenance: Provenance

    @property
    def primary_unit(self) -> str | None:
        if self.summons:
            return self.summons[0].unit_key
        return self.units[0] if self.units else None

    def summon_count(self, unit_key: str) -> int:
        for summon in self.summons:
            if summon.unit_key == unit_key:
                return summon.count
        return 1 if unit_key in self.units else 0

    def note_unmodelled_spell_effects(self) -> tuple[str, ...]:
        """Known spell mechanics the simulator does not model yet.

        These are modelling gaps, not statistics: the reference export
        stores numeric fields (damage, radius) but not the status effect.
        """
        return UNMODELLED_SPELL_EFFECTS.get(self.key, ())

    def note_unmodelled_card_effects(self) -> tuple[str, ...]:
        """Known card mechanics that are neither modelled nor statistics."""
        return UNMODELLED_CARD_EFFECTS.get(self.key, ())


@dataclass(frozen=True)
class TowerStats:
    kind: str
    level: int
    hitpoints: float | None
    damage: float | None
    hit_speed: float
    range: float
    provenance: Provenance

    def require_number(self, field_name: str) -> float:
        """Return a numeric tower statistic, or raise if it is unknown."""
        value = getattr(self, field_name, None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise UnknownValueError(
                f"tower {self.kind} level {self.level}: "
                f"{field_name} is unknown"
            )
        return float(value)


def _normalise(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


class Catalog:
    """Loaded card, unit, spell and tower knowledge."""

    def __init__(
        self,
        *,
        game: dict[str, object] | None = None,
        reference: dict[str, object] | None = None,
        balance: list[dict[str, object]] | None = None,
    ) -> None:
        self._game = (
            game
            if game is not None
            else _read_json(Path(game_data.GAME_DATA_PATH))
        )
        self._reference = (
            reference if reference is not None else _read_json(REFERENCE_PATH)
        )
        self._balance = (
            balance if balance is not None else _read_balance(BALANCE_PATH)
        )
        self._cards = self._build_cards()
        self._reference_sections = self._build_reference_sections()
        self._reference_static = self._build_reference_static()

    def _build_cards(self) -> dict[str, CardInfo]:
        raw_cards = cast("dict[str, dict[str, object]]", self._game["cards"])
        result: dict[str, CardInfo] = {}
        for key, raw in raw_cards.items():
            summons = tuple(
                Summon(
                    unit_key=str(item["unit"]),
                    count=int(cast("int", item.get("count", 1))),
                )
                for item in cast(
                    "list[dict[str, object]]", raw.get("summons", [])
                )
                if isinstance(item.get("unit"), str)
            )
            units = tuple(
                str(name) for name in cast("list[str]", raw.get("units", []))
            )
            spell = raw.get("spell")
            result[key] = CardInfo(
                key=key,
                name=str(raw.get("game_name", key)),
                card_id=_optional_int(raw.get("id")),
                cost=int(cast("int", raw["cost"])),
                rarity=str(raw.get("rarity", "unknown")),
                card_type=str(raw.get("type", "unknown")),
                target_anywhere=bool(raw.get("target_anywhere", False)),
                summons=summons,
                units=units,
                spell=cast("dict[str, object] | None", spell),
                provenance=LEGACY_PROVENANCE,
            )
        return result

    def _build_reference_sections(
        self,
    ) -> dict[str, dict[str, dict[str, dict[str, object]]]]:
        """card key -> normalised section name -> levels -> raw row."""
        result: dict[str, dict[str, dict[str, dict[str, object]]]] = {}
        raw_cards = cast(
            "dict[str, dict[str, object]]", self._reference["cards"]
        )
        for card_key, record in raw_cards.items():
            sections: dict[str, dict[str, dict[str, object]]] = {}
            tables = cast(
                "list[dict[str, object]]", record.get("level_tables", [])
            )
            for table in tables:
                section = str(table.get("section", ""))
                levels = cast(
                    "dict[str, dict[str, object]]", table.get("levels", {})
                )
                sections[_normalise(section)] = levels
            result[card_key] = sections
        return result

    def _build_reference_static(
        self,
    ) -> dict[str, dict[str, tuple[str, str]]]:
        """card key -> engine mechanic field -> (label, raw value)."""
        wanted = {
            _normalise(label): field_name
            for field_name, label in _MECHANIC_STATIC_LABELS.items()
        }
        raw_cards = cast(
            "dict[str, dict[str, object]]", self._reference["cards"]
        )
        result: dict[str, dict[str, tuple[str, str]]] = {}
        for card_key in raw_cards:
            base = self.reference_base_text(card_key)
            lines = base.splitlines()
            found: dict[str, tuple[str, str]] = {}
            for index, line in enumerate(lines[:-1]):
                if not line or line[0].isspace():
                    continue
                label = line.strip()
                field_name = wanted.get(_normalise(label))
                if field_name is None:
                    continue
                next_line = lines[index + 1]
                if not next_line.startswith((" ", "\t")):
                    continue
                value = next_line.strip()
                if value:
                    found[field_name] = (label, value)
            result[card_key] = found
        return result

    def reference_base_text(self, card_key: str) -> str:
        """Base-form reference text before evolutions/alternate sections."""
        raw_cards = cast(
            "dict[str, dict[str, object]]", self._reference["cards"]
        )
        record = raw_cards.get(card_key)
        if not isinstance(record, dict):
            return ""
        text = record.get("raw_stats_text")
        if not isinstance(text, str):
            return ""
        lines: list[str] = []
        for line in text.splitlines():
            if line.startswith(("【33†", "## ")):
                break
            lines.append(line)
        return "\n".join(lines)

    @cached_property
    def game_units(self) -> dict[str, dict[str, object]]:
        return cast("dict[str, dict[str, object]]", self._game["units"])

    @cached_property
    def card_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._cards))

    @cached_property
    def unit_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self.game_units))

    def balance_override_examples(
        self,
    ) -> list[tuple[str, str, object, object]]:
        """Official base-form Level 11 overrides that touch a primary unit."""
        examples: list[tuple[str, str, object, object]] = []
        for change in self._balance:
            card_key = str(change.get("card", ""))
            if card_key not in self._cards or change.get("form") != "base":
                continue
            target = _BALANCE_FIELDS.get(str(change.get("stat", "")))
            card = self._cards[card_key]
            if target is None or card.primary_unit is None:
                continue
            if not isinstance(change.get("new_value"), (int, float)):
                continue
            examples.append(
                (
                    card_key,
                    target,
                    change.get("old_value"),
                    change["new_value"],
                )
            )
        return examples

    def inventory_report(self) -> dict[str, object]:
        """A transparent summary of what the loaded catalog knows."""
        reference = cast("dict[str, object]", self._reference)
        reference_cards = cast("dict[str, object]", reference["cards"])
        reference_only = sorted(
            key for key in reference_cards if key not in self._cards
        )
        knowledge_keys: list[str] = []
        knowledge_status: Counter[str] = Counter()
        knowledge_coverage: dict[str, object] = {}
        knowledge_sources: list[dict[str, object]] = []
        knowledge_path = DATA_DIR / "card_knowledge.json"
        if knowledge_path.exists():
            knowledge = cast(
                "dict[str, object]",
                json.loads(knowledge_path.read_text(encoding="utf-8")),
            )
            for group in ("cards", "tower_troops", "forms"):
                records = cast(
                    "list[dict[str, object]]", knowledge.get(group, [])
                )
                knowledge_keys.extend(
                    str(record.get("key")) for record in records
                )
                for record in records:
                    _collect_statuses(record, knowledge_status)
            coverage = knowledge.get("coverage")
            if isinstance(coverage, dict):
                knowledge_coverage = cast("dict[str, object]", coverage)
            raw_sources = knowledge.get("sources", [])
            if isinstance(raw_sources, list):
                for source in cast("list[object]", raw_sources):
                    if not isinstance(source, dict):
                        continue
                    knowledge_sources.append(
                        {
                            "id": source.get("id"),
                            "title": source.get("title"),
                            "source_type": source.get("source_type"),
                            "game_version": source.get("game_version"),
                            "url": source.get("url"),
                        }
                    )
        primary_gaps = self.primary_field_gaps()
        missing_primary = {
            key: [gap.field for gap in gaps if gap.status == "unknown"]
            for key, gaps in primary_gaps.items()
        }
        missing_primary = {
            key: fields for key, fields in missing_primary.items() if fields
        }
        not_applicable_primary = {
            key: [gap.field for gap in gaps if gap.status == "not_applicable"]
            for key, gaps in primary_gaps.items()
        }
        not_applicable_primary = {
            key: fields
            for key, fields in not_applicable_primary.items()
            if fields
        }
        provenance_sources = [
            {
                "name": provenance.source,
                "status": provenance.status,
                **provenance.as_dict(),
            }
            for provenance in (
                LEGACY_PROVENANCE,
                REFERENCE_PROVENANCE,
                BALANCE_PROVENANCE,
                TOWER_PROVENANCE,
                UNKNOWN_PROVENANCE,
                NOT_APPLICABLE_PROVENANCE,
            )
        ]
        balance_examples = [
            {
                "card": card_key,
                "field": field_name,
                "old": old,
                "new": new,
            }
            for card_key, field_name, old, new in (
                self.balance_override_examples()
            )
        ]
        return {
            "cards": len(self._cards),
            "units": len(self.game_units),
            "reference_cards": len(reference_cards),
            "reference_only_cards": reference_only,
            "knowledge_records": len(knowledge_keys),
            "knowledge_status": dict(sorted(knowledge_status.items())),
            "knowledge_coverage": knowledge_coverage,
            "knowledge_sources": knowledge_sources,
            "provenance_sources": provenance_sources,
            "balance_override_count": len(balance_examples),
            "balance_override_examples": balance_examples,
            "unmodelled_spell_effects": {
                key: list(effects)
                for key, effects in sorted(UNMODELLED_SPELL_EFFECTS.items())
            },
            "unmodelled_card_effects": {
                key: list(effects)
                for key, effects in sorted(UNMODELLED_CARD_EFFECTS.items())
            },
            "missing_primary_fields": missing_primary,
            "not_applicable_primary_fields": not_applicable_primary,
            "primary_field_gaps": {
                key: [gap.to_dict() for gap in gaps]
                for key, gaps in primary_gaps.items()
            },
            "field_coverage": self.field_coverage(11),
            "mechanics_coverage": self.mechanics_coverage(11),
            "unknown_value_guard": {
                "exception": "UnknownValueError",
                "methods": [
                    "UnitStats.require_number",
                    "SpellStats.require_number",
                    "TowerStats.require_number",
                ],
                "rule": (
                    "A calculation that needs an unknown or not-applicable "
                    "statistic raises instead of treating it as zero; the "
                    "simulator records an incomplete reason before any "
                    "documented fallback."
                ),
            },
            "field_gap_policy": {
                "known": "value present; provenance names its source",
                "unknown": (
                    "value absent and required for this unit's category; "
                    "require_number raises UnknownValueError"
                ),
                "not_applicable": (
                    "statistic does not apply to the unit's category "
                    "(non-attacking building, static building, spell "
                    "projectile, auxiliary death-effect entity, zero-damage "
                    "unit); require_number still raises"
                ),
            },
        }

    def primary_field_gaps(
        self, level: int = 11
    ) -> dict[str, tuple[FieldGap, ...]]:
        """Primary-unit field gaps for every card that has any."""
        self._check_level(level)
        result: dict[str, tuple[FieldGap, ...]] = {}
        for key in self._cards:
            card = self.card(key)
            if card.primary_unit is None:
                continue
            stats = self.unit_stats(key, card.primary_unit, level)
            if stats.field_gaps:
                result[key] = stats.field_gaps
        return result

    def field_coverage(self, level: int = 11) -> dict[str, object]:
        """Per-field coverage over every card-unit pair and every spell.

        Each required field is counted as known (with the provenance status
        that supplied it), unknown, or not applicable to the unit's
        mechanics. Unknown gaps are listed with their reasons.
        """
        self._check_level(level)
        tally: dict[str, dict[str, object]] = {
            name: {
                "known": 0,
                "unknown": 0,
                "not_applicable": 0,
                "by_provenance": Counter(),
            }
            for name in REQUIRED_UNIT_FIELDS
        }
        unknown_gaps: dict[str, list[dict[str, str]]] = {}
        not_applicable: dict[str, list[dict[str, str]]] = {}
        categories: Counter[str] = Counter()
        category_units: dict[str, list[str]] = {}
        pairs = 0
        for card_key in self.card_keys:
            card = self.card(card_key)
            for unit_key in card.units:
                pairs += 1
                stats = self.unit_stats(card_key, unit_key, level)
                categories[stats.category] += 1
                category_units.setdefault(stats.category, []).append(
                    f"{card_key}/{unit_key}"
                )
                gaps = {gap.field: gap for gap in stats.field_gaps}
                key = f"{card_key}/{unit_key}"
                for name in REQUIRED_UNIT_FIELDS:
                    entry = tally[name]
                    gap = gaps.get(name)
                    if gap is None:
                        entry["known"] = int(entry["known"]) + 1
                        provenance = stats.provenance_of(name)
                        status = (
                            provenance.status
                            if provenance is not None
                            else "unattributed"
                        )
                        cast("Counter[str]", entry["by_provenance"])[
                            status
                        ] += 1
                    elif gap.status == "unknown":
                        entry["unknown"] = int(entry["unknown"]) + 1
                        unknown_gaps.setdefault(key, []).append(gap.to_dict())
                    else:
                        entry["not_applicable"] = (
                            int(entry["not_applicable"]) + 1
                        )
                        not_applicable.setdefault(key, []).append(
                            gap.to_dict()
                        )
        spell_tally: dict[str, dict[str, object]] = {
            name: {
                "known": 0,
                "unknown": 0,
                "not_applicable": 0,
                "by_provenance": Counter(),
            }
            for name in REQUIRED_SPELL_FIELDS
        }
        unknown_spells: dict[str, list[str]] = {}
        not_applicable_spells: dict[str, list[dict[str, str]]] = {}
        spell_gap_details: dict[str, list[dict[str, str]]] = {}
        spell_kinds: Counter[str] = Counter()
        for card_key in self.card_keys:
            card = self.card(card_key)
            if card.spell is None:
                continue
            spell = self.spell_stats(card_key, level)
            spell_kinds[spell.kind] += 1
            gaps = {gap.field: gap for gap in spell.field_gaps}
            if gaps:
                spell_gap_details[card_key] = [
                    gap.to_dict() for gap in spell.field_gaps
                ]
            for name in REQUIRED_SPELL_FIELDS:
                entry = spell_tally[name]
                gap = gaps.get(name)
                if gap is None:
                    entry["known"] = int(entry["known"]) + 1
                    provenance = spell.provenance.get(name)
                    status = (
                        provenance.status
                        if provenance is not None
                        else "unattributed"
                    )
                    cast("Counter[str]", entry["by_provenance"])[status] += 1
                elif gap.status == "unknown":
                    entry["unknown"] = int(entry["unknown"]) + 1
                    unknown_spells.setdefault(card_key, []).append(name)
                else:
                    entry["not_applicable"] = int(entry["not_applicable"]) + 1
                    not_applicable_spells.setdefault(card_key, []).append(
                        gap.to_dict()
                    )
        return {
            "level": level,
            "card_units": pairs,
            "unit_fields": {
                name: {
                    "known": entry["known"],
                    "unknown": entry["unknown"],
                    "not_applicable": entry["not_applicable"],
                    "by_provenance": dict(
                        sorted(
                            cast(
                                "Counter[str]", entry["by_provenance"]
                            ).items()
                        )
                    ),
                }
                for name, entry in tally.items()
            },
            "spell_fields": {
                name: {
                    "known": entry["known"],
                    "unknown": entry["unknown"],
                    "not_applicable": entry["not_applicable"],
                    "by_provenance": dict(
                        sorted(
                            cast(
                                "Counter[str]", entry["by_provenance"]
                            ).items()
                        )
                    ),
                }
                for name, entry in spell_tally.items()
            },
            "spell_kinds": dict(sorted(spell_kinds.items())),
            "unknown_unit_gaps": unknown_gaps,
            "not_applicable_unit_fields": not_applicable,
            "unit_categories": dict(sorted(categories.items())),
            "category_units": {
                name: sorted(units)
                for name, units in sorted(category_units.items())
            },
            "unknown_spell_fields": unknown_spells,
            "not_applicable_spell_fields": not_applicable_spells,
            "spell_gap_details": spell_gap_details,
        }

    @cached_property
    def max_level(self) -> int:
        return len(cast("list[int]", self._game["multipliers"]))

    def card(self, key: str) -> CardInfo:
        try:
            return self._cards[key]
        except KeyError:
            raise CatalogError(f"Unknown card {key!r}") from None

    def card_by_name(self, name: str) -> CardInfo:
        """Look up a card by its player-facing or internal name."""
        normalised = _normalise(name)
        for card in self._cards.values():
            if normalised in (_normalise(card.name), _normalise(card.key)):
                return card
        raise CatalogError(f"Unknown card name {name!r}")

    def card_containing(self, unit_key: str) -> tuple[CardInfo, ...]:
        return tuple(
            card for card in self._cards.values() if unit_key in card.units
        )

    def canonical_card_for_unit(self, unit_key: str) -> CardInfo:
        """The card whose own main unit is ``unit_key``, when one exists.

        Shared units such as skeletons or goblins come from several cards.
        A card that summons the unit as its primary unit is the safest
        canonical source for detection-only lookups.
        """
        cards = self.card_containing(unit_key)
        if not cards:
            raise CatalogError(f"Unit {unit_key!r} belongs to no known card")
        for card in cards:
            if card.primary_unit == unit_key:
                return card
        for card in cards:
            if card.card_type != "spell":
                return card
        return cards[0]

    def detected_unit_stats(
        self,
        unit_key: str,
        level: int = game_data.DEFAULT_LEVEL,
        *,
        preferred_card: str | None = None,
    ) -> UnitStats:
        """Stats for a detected unit when only its unit name is known."""
        if preferred_card is not None:
            try:
                card = self.card(preferred_card)
                if unit_key in card.units:
                    return self.unit_stats(preferred_card, unit_key, level)
            except CatalogError:
                pass
        card = self.canonical_card_for_unit(unit_key)
        return self.unit_stats(card.key, unit_key, level)

    def is_spell_payload(
        self, card_key: str, unit_key: str, level: int = 11
    ) -> bool:
        """True when a spell's listed unit is its projectile, not a troop."""
        card = self.card(card_key)
        if card.card_type != "spell" or unit_key not in card.units:
            return False
        return self.unit_stats(card_key, unit_key, level).is_spell_payload

    def _section_for(self, card: CardInfo, unit_key: str) -> str | None:
        override = _SECTION_OVERRIDES.get((card.key, unit_key))
        if override is not None:
            return _normalise(override)
        raw_unit = self.game_units.get(unit_key, {})
        game_name = raw_unit.get("game_name")
        candidates = {_normalise(unit_key)}
        if isinstance(game_name, str):
            candidates.add(_normalise(game_name))
        sections = self._reference_sections.get(card.key, {})
        # The base section belongs only to the card's primary unit. A
        # spawned unit must never inherit the main card's base statistics.
        if card.primary_unit == unit_key:
            return "base" if "base" in sections else None
        for section in sections:
            if section in candidates:
                return section
        return None

    def _reference_row(
        self, card_key: str, unit_key: str, level: int
    ) -> dict[str, object] | None:
        card = self.card(card_key)
        if unit_key not in card.units:
            raise CatalogError(
                f"Unit {unit_key!r} does not belong to card {card_key!r}"
            )
        section = self._section_for(card, unit_key)
        if section is None:
            return None
        levels = self._reference_sections.get(card_key, {}).get(section)
        if levels is None:
            return None
        return levels.get(str(level))

    def _section_for_spell(self, card: CardInfo) -> dict[str, object] | None:
        sections = self._reference_sections.get(card.key, {})
        return sections.get("base")

    def _spell_row(
        self, card_key: str, level: int
    ) -> dict[str, object] | None:
        card = self.card(card_key)
        levels = self._section_for_spell(card)
        if levels is None:
            return None
        return levels.get(str(level))

    def _scale(self, value: float | int | None, level: int) -> float | None:
        if value is None:
            return None
        multipliers = cast("list[int]", self._game["multipliers"])
        return float(value * multipliers[level - 1] // 100)

    def _check_level(self, level: int) -> None:
        if not 1 <= level <= self.max_level:
            raise CatalogError(
                f"Level must be between 1 and {self.max_level}, got {level}"
            )

    def unit_stats(
        self, card_key: str, unit_key: str, level: int
    ) -> UnitStats:
        """Exact unit statistics for a card, unit slot and level."""
        self._check_level(level)
        card = self.card(card_key)
        if unit_key not in card.units:
            raise CatalogError(
                f"Card {card_key!r} does not deploy unit {unit_key!r}"
            )
        raw = dict(self.game_units.get(unit_key, {}))
        values: dict[str, float | bool | None] = {}
        provenance: dict[str, Provenance] = {}
        for name in (
            "hitpoints",
            "shield_hitpoints",
            "damage",
            "death_damage",
            "hit_speed",
            "first_hit",
            "range",
            "sight_range",
            "speed",
            "collision_radius",
            "deploy_time",
            "lifetime",
            "area_damage_radius",
            "mass",
            "attacks_air",
            "attacks_ground",
            "targets_only_buildings",
            "building",
            "flying",
            "projectile",
        ):
            value = raw.get(name)
            if name in SCALED_FIELDS:
                values[name] = self._scale(
                    cast("float | int | None", value), level
                )
            elif isinstance(value, bool):
                values[name] = value
            elif isinstance(value, (int, float)):
                values[name] = float(value)
            else:
                values[name] = None
            if values[name] is not None:
                provenance[name] = LEGACY_PROVENANCE

        # A shield absent from the legacy unit dict is not the same as a
        # verified zero. Only the reference can explicitly provide one.
        if "shield_hitpoints" not in raw:
            values["shield_hitpoints"] = None
            provenance.pop("shield_hitpoints", None)

        row = self._reference_row(card_key, unit_key, level)
        if row is not None:
            for label, target in _REFERENCE_LABEL_MAP.items():
                number = _reference_number(row.get(label))
                if number is not None:
                    values[target] = number
                    provenance[target] = REFERENCE_PROVENANCE
            for label in _DAMAGE_LABELS:
                number = _reference_number(row.get(label))
                if number is not None:
                    values["damage"] = number
                    provenance["damage"] = REFERENCE_PROVENANCE
                    break

        # Official December notes publish values at card level 11. Apply
        # them only to the card's primary unit for its base form.
        if level == 11 and card.primary_unit == unit_key:
            for change in self._balance:
                if change.get("card") != card_key:
                    continue
                if change.get("form") != "base":
                    continue
                target = _BALANCE_FIELDS.get(str(change.get("stat")))
                new_value = change.get("new_value")
                if target is not None and isinstance(new_value, (int, float)):
                    values[target] = float(new_value)
                    provenance[target] = BALANCE_PROVENANCE

        death_spawns = _spawn_tuple(raw.get("death_spawns"))
        spawns = _spawn_schedules(raw.get("spawns"))
        if death_spawns:
            provenance["death_spawns"] = LEGACY_PROVENANCE
        if spawns:
            provenance["spawns"] = LEGACY_PROVENANCE
        # Any remaining None value starts as unknown; field_gaps refines
        # not-applicable fields below.
        for name, value in values.items():
            if value is None:
                provenance[name] = UNKNOWN_PROVENANCE
        essence_fields = (
            values["hitpoints"],
            values["damage"],
            values["death_damage"],
            values["hit_speed"],
            values["range"],
            values["lifetime"],
        )
        effect_entity = (
            card.primary_unit != unit_key
            and all(summon.unit_key != unit_key for summon in card.summons)
            and all(value is None for value in essence_fields)
            and not spawns
            and not death_spawns
        )
        one_shot = unit_key in ONE_SHOT_UNITS
        if one_shot:
            provenance["one_shot"] = ONE_SHOT_PROVENANCE
        stats = UnitStats(
            card_key=card_key,
            unit_key=unit_key,
            name=str(raw.get("game_name", unit_key)),
            level=level,
            count=card.summon_count(unit_key),
            hitpoints=_as_float(values["hitpoints"]),
            shield_hitpoints=_as_float(values["shield_hitpoints"]),
            damage=_as_float(values["damage"]),
            death_damage=_as_float(values["death_damage"]),
            hit_speed=_as_float(values["hit_speed"]),
            first_hit=_as_float(values["first_hit"]),
            range=_as_float(values["range"]),
            sight_range=_as_float(values["sight_range"]),
            speed=_as_float(values["speed"]),
            collision_radius=_as_float(values["collision_radius"]),
            deploy_time=_as_float(values["deploy_time"]),
            lifetime=_as_float(values["lifetime"]),
            area_damage_radius=_as_float(values["area_damage_radius"]),
            mass=_as_float(values["mass"]),
            attacks_air=_as_bool(values["attacks_air"]),
            attacks_ground=_as_bool(values["attacks_ground"]),
            targets_only_buildings=_as_bool(values["targets_only_buildings"]),
            building=_as_bool(values["building"]),
            flying=_as_bool(values["flying"]),
            projectile=_as_bool(values["projectile"]),
            one_shot=one_shot,
            death_spawns=death_spawns,
            card_type=card.card_type,
            spawns=spawns,
            effect_entity=effect_entity,
            provenance=provenance,
        )
        gap_provenance = dict(provenance)
        for gap in stats.field_gaps:
            if gap.status == "not_applicable":
                gap_provenance[gap.field] = NOT_APPLICABLE_PROVENANCE
            elif gap.status == "unknown":
                gap_provenance[gap.field] = UNKNOWN_PROVENANCE
        return replace(stats, provenance=gap_provenance)

    def reference_row(
        self, card_key: str, unit_key: str, level: int
    ) -> dict[str, object] | None:
        """The raw reference row used for a unit, for inspection only."""
        self._check_level(level)
        return self._reference_row(card_key, unit_key, level)

    def spell_reference_row(
        self, card_key: str, level: int
    ) -> dict[str, object] | None:
        self._check_level(level)
        return self._spell_row(card_key, level)

    def unmodelled_mechanics(
        self, card_key: str, unit_key: str, level: int
    ) -> tuple[str, ...]:
        """Reference labels that represent mechanics this engine does not model."""
        row = self._reference_row(card_key, unit_key, level)
        if row is None:
            return ()
        handled = {
            _normalise(label)
            for label in (
                "Hitpoints",
                "Shield Hitpoints",
                "Death Damage",
                "Damage",
                "Area Damage",
                "Ranged Damage",
                "Melee Damage",
                "Damage: 1 Target",
                "Damage/Sec",
                "Crown Tower Damage",
            )
        }
        return tuple(
            sorted(
                str(label)
                for label in row
                if _normalise(str(label)) not in handled
            )
        )

    def spell_stats(
        self, card_key: str, level: int = game_data.DEFAULT_LEVEL
    ) -> SpellStats:
        self._check_level(level)
        card = self.card(card_key)
        if not card.spell:
            raise CatalogError(f"Card {card_key!r} is not a spell")
        raw = card.spell
        base_damage = cast("float | int | None", raw.get("damage"))
        damage = self._scale(base_damage, level)
        percent = cast(
            "float | int | None", raw.get("crown_tower_damage_percent")
        )
        percent_f = float(percent) if percent is not None else None
        crown = (
            damage * percent_f / 100
            if damage is not None and percent_f is not None
            else None
        )
        provenance = {
            "damage": LEGACY_PROVENANCE,
            "crown_tower_damage": LEGACY_PROVENANCE,
            "radius": LEGACY_PROVENANCE,
        }
        row = self._spell_row(card_key, level)
        if row is not None:
            for label in _DAMAGE_LABELS:
                number = _reference_number(row.get(label))
                if number is not None:
                    damage = number
                    provenance["damage"] = REFERENCE_PROVENANCE
                    break
            crown_number = _reference_number(row.get("Crown Tower Damage"))
            if crown_number is None:
                crown_number = _reference_number(
                    row.get("Crown Tower: 1 Target")
                )
            if crown_number is not None:
                crown = crown_number
                provenance["crown_tower_damage"] = REFERENCE_PROVENANCE
            elif damage is not None and percent_f is not None:
                crown = damage * percent_f / 100
        if level == 11:
            for change in self._balance:
                if change.get("card") != card_key:
                    continue
                if change.get("form") != "base":
                    continue
                if change.get("stat") == "damage" and isinstance(
                    change.get("new_value"), (int, float)
                ):
                    damage = float(cast("float", change["new_value"]))
                    provenance["damage"] = BALANCE_PROVENANCE
        radius = cast("float | int | None", raw.get("radius"))
        waves = int(cast("int", raw.get("waves", 1) or 1))
        return SpellStats(
            card_key=card_key,
            level=level,
            damage=damage,
            crown_tower_damage=crown,
            crown_tower_damage_percent=percent_f,
            radius=float(radius) if radius is not None else None,
            waves=waves,
            kind=SPELL_KINDS.get(card_key, "direct_damage"),
            provenance=provenance,
        )

    def mechanics_profile(
        self, card_key: str, level: int = 11, *, unit_key: str | None = None
    ) -> MechanicsProfile:
        """Special mechanics for a card (or one of its units) at a level.

        Static labels (Stun Duration, Width, ...) come from the base
        reference text; per-level columns (Spawn Damage, Charge Damage,
        ...) come from the reference table row. Missing values stay None.
        """
        self._check_level(level)
        card = self.card(card_key)
        resolved_unit: str | None = None
        stats: UnitStats | None = None
        if card.card_type == "spell":
            if unit_key is not None:
                if unit_key not in card.units:
                    raise CatalogError(
                        f"Card {card_key!r} does not deploy unit {unit_key!r}"
                    )
                resolved_unit = unit_key
                stats = self.unit_stats(card_key, unit_key, level)
            row = self._spell_row(card_key, level)
        else:
            resolved_unit = unit_key or card.primary_unit
            if resolved_unit is None or resolved_unit not in card.units:
                raise CatalogError(
                    f"Card {card_key!r} does not deploy unit {resolved_unit!r}"
                )
            stats = self.unit_stats(card_key, resolved_unit, level)
            row = self._reference_row(card_key, resolved_unit, level)

        values: dict[str, object] = dict.fromkeys(MECHANIC_FIELDS)
        values["chain_unlimited"] = False
        provenance: dict[str, Provenance] = {}
        raw_values: dict[str, str] = {}
        conflicts: list[str] = []
        static = self._reference_static.get(card_key, {})
        for field_name, (_label, raw) in static.items():
            parsed: object | None
            if field_name in _SECOND_FIELDS:
                parsed = _parse_seconds(raw)
            elif field_name in _RANGE_FIELDS:
                parsed = _parse_range(raw)
            elif field_name == "slowdown_fraction":
                parsed = _parse_percent_fraction(raw)
            elif field_name == "chain_targets":
                if raw.strip().lower() == "infinite":
                    values["chain_unlimited"] = True
                    provenance["chain_unlimited"] = REFERENCE_PROVENANCE
                    raw_values["chain_unlimited"] = raw
                    continue
                number = _parse_plain_number(raw)
                parsed = int(number) if number is not None else None
            else:
                parsed = _parse_plain_number(raw)
            if parsed is not None:
                values[field_name] = parsed
                provenance[field_name] = REFERENCE_PROVENANCE
                raw_values[field_name] = raw

        if row is not None:
            for field_name, label in _MECHANIC_LEVEL_LABELS.items():
                entry = row.get(label)
                number = _reference_number(entry)
                if number is None:
                    continue
                values[field_name] = number
                provenance[field_name] = REFERENCE_PROVENANCE
                if isinstance(entry, dict):
                    raw_values[field_name] = str(entry.get("raw", number))
                else:
                    raw_values[field_name] = str(entry)

        spell_raw = card.spell if isinstance(card.spell, dict) else None
        if spell_raw is not None and values["radius"] is None:
            legacy_radius = spell_raw.get("radius")
            if isinstance(legacy_radius, (int, float)) and not isinstance(
                legacy_radius, bool
            ):
                values["radius"] = float(legacy_radius)
                provenance["radius"] = LEGACY_PROVENANCE

        legacy_interval: float | None = None
        if stats is not None:
            if stats.spawns:
                legacy_interval = stats.spawns[0].interval
                if (
                    legacy_interval is not None
                    and values["spawn_interval"] is None
                ):
                    values["spawn_interval"] = float(legacy_interval)
                    provenance["spawn_interval"] = LEGACY_PROVENANCE
            for field_name, legacy_value in (
                ("lifetime", stats.lifetime),
                ("deploy_time", stats.deploy_time),
            ):
                if legacy_value is None:
                    continue
                reference_value = cast("float | None", values[field_name])
                if reference_value is None:
                    values[field_name] = float(legacy_value)
                    provenance[field_name] = LEGACY_PROVENANCE
                elif abs(reference_value - float(legacy_value)) > 1e-6:
                    conflicts.append(
                        f"{field_name}: reference {reference_value:g} vs "
                        f"legacy {float(legacy_value):g}"
                    )
            reference_interval = cast("float | None", values["spawn_interval"])
            if (
                legacy_interval is not None
                and reference_interval is not None
                and provenance.get("spawn_interval") is REFERENCE_PROVENANCE
                and abs(reference_interval - float(legacy_interval)) > 1e-6
            ):
                conflicts.append(
                    f"spawn_interval: reference {reference_interval:g}s vs "
                    f"legacy schedule {float(legacy_interval):g}s"
                )

        return MechanicsProfile(
            card_key=card_key,
            unit_key=resolved_unit,
            level=level,
            stun_duration=_as_float(values["stun_duration"]),
            freeze_duration=_as_float(values["freeze_duration"]),
            slowdown_duration=_as_float(values["slowdown_duration"]),
            slowdown_fraction=_as_float(values["slowdown_fraction"]),
            spawn_damage=_as_float(values["spawn_damage"]),
            charge_damage=_as_float(values["charge_damage"]),
            jump_damage=_as_float(values["jump_damage"]),
            dash_damage=_as_float(values["dash_damage"]),
            projectile_range=_as_float(values["projectile_range"]),
            jump_range=_as_range(values["jump_range"]),
            dash_range=_as_range(values["dash_range"]),
            knockback_range=_as_float(values["knockback_range"]),
            chain_targets=_optional_int(values["chain_targets"]),
            chain_unlimited=bool(values["chain_unlimited"]),
            width=_as_float(values["width"]),
            radius=_as_float(values["radius"]),
            duration=_as_float(values["duration"]),
            range=_as_float(values["range"]),
            spawn_interval=_as_float(values["spawn_interval"]),
            lifetime=_as_float(values["lifetime"]),
            deploy_time=_as_float(values["deploy_time"]),
            raw_values=raw_values,
            provenance=provenance,
            conflicts=tuple(conflicts),
        )

    def mechanic_gaps(
        self, card_key: str, level: int = 11, *, unit_key: str | None = None
    ) -> tuple[FieldGap, ...]:
        """Mechanics that the reference implies but does not quantify.

        These are genuine unknowns, not zeroes: the reference text names
        the effect (slow, knockback, charge, ...) but publishes no value for
        the missing parameter.
        """
        self._check_level(level)
        card = self.card(card_key)
        profile = self.mechanics_profile(card_key, level, unit_key=unit_key)
        gaps: list[FieldGap] = []
        if (
            profile.slowdown_duration is not None
            and profile.slowdown_fraction is None
        ):
            gaps.append(
                FieldGap(
                    "slowdown_fraction",
                    "unknown",
                    "slow effect present in the reference text (Slowdown "
                    "Duration) but the slowdown percentage is not published",
                )
            )
        if profile.spawn_damage is not None:
            gaps.append(
                FieldGap(
                    "spawn_radius",
                    "unknown",
                    "spawn damage is published but the radius of the "
                    "deployment hit is not",
                )
            )
        if profile.charge_damage is not None:
            gaps.append(
                FieldGap(
                    "charge_trigger",
                    "unknown",
                    "charge damage is published but the distance or time "
                    "needed to become charge-ready is not",
                )
            )
        if profile.chain_targets is not None or profile.chain_unlimited:
            gaps.append(
                FieldGap(
                    "chain_hop_range",
                    "unknown",
                    "number of chained targets is published but the hop "
                    "range is not",
                )
            )
        if profile.jump_damage is not None or profile.jump_range is not None:
            gaps.append(
                FieldGap(
                    "jump_travel_time",
                    "unknown",
                    "jump range and damage are published but the jump "
                    "travel time is not",
                )
            )
        if profile.jump_damage is not None:
            gaps.append(
                FieldGap(
                    "jump_radius",
                    "unknown",
                    "jump damage is published but the splash radius of the "
                    "landing hit is not",
                )
            )
        if profile.dash_damage is not None or profile.dash_range is not None:
            gaps.append(
                FieldGap(
                    "dash_travel_time",
                    "unknown",
                    "dash damage and range are published but the dash "
                    "duration/invulnerability window is not",
                )
            )
        base_text = self.reference_base_text(card_key).lower()
        mentions_knockback = re.search(
            r"\bknock(?:ed)?\s+back\b|\bknockback\b", base_text
        )
        if mentions_knockback and profile.knockback_range is None:
            gaps.append(
                FieldGap(
                    "knockback_distance",
                    "unknown",
                    "description states knockback but no knockback "
                    "distance or speed is published",
                )
            )
        stats: UnitStats | None = None
        if unit_key is not None:
            if unit_key in card.units:
                stats = self.unit_stats(card_key, unit_key, level)
        elif card.card_type != "spell" and card.primary_unit is not None:
            stats = self.unit_stats(card_key, card.primary_unit, level)
        legacy_projectile = any(
            bool(self.game_units.get(unit, {}).get("projectile"))
            for unit in card.units
        )
        if (
            profile.projectile_range is not None
            or legacy_projectile
            or (stats is not None and bool(stats.projectile))
        ):
            gaps.append(
                FieldGap(
                    "projectile_speed",
                    "unknown",
                    "projectile travel range is known but projectile speed "
                    "is not published in either data source",
                )
            )
        return tuple(gaps)

    def mechanics_coverage(self, level: int = 11) -> dict[str, object]:
        """Which cards publish each special mechanic, and remaining gaps."""
        self._check_level(level)
        counts: Counter[str] = Counter()
        gap_cards: dict[str, list[dict[str, str]]] = {}
        conflict_cards: dict[str, list[str]] = {}
        for key in self.card_keys:
            profile = self.mechanics_profile(key, level)
            for name in profile.known_fields:
                counts[name] += 1
            gaps = self.mechanic_gaps(key, level)
            if gaps:
                gap_cards[key] = [gap.to_dict() for gap in gaps]
            if profile.conflicts:
                conflict_cards[key] = list(profile.conflicts)
        return {
            "level": level,
            "cards_with_mechanics": dict(sorted(counts.items())),
            "mechanic_gaps": gap_cards,
            "conflicts": conflict_cards,
        }

    def tower_stats(self, kind: str, level: int) -> TowerStats:
        self._check_level(level)
        towers = cast("dict[str, dict[str, object]]", self._game["towers"])
        raw = towers.get(kind)
        if raw is None:
            raise CatalogError(f"Unknown tower kind {kind!r}")
        hp = game_data.tower_hitpoints(kind, level)
        base_damage = cast("float | int | None", raw.get("damage_level_1"))
        return TowerStats(
            kind=kind,
            level=level,
            hitpoints=float(hp) if hp is not None else None,
            damage=self._scale(base_damage, level),
            hit_speed=float(cast("float", raw["hit_speed"])),
            range=float(cast("float", raw["range"])),
            provenance=TOWER_PROVENANCE,
        )


def _read_json(path: Path) -> dict[str, object]:
    return cast(
        "dict[str, object]", json.loads(path.read_text(encoding="utf-8"))
    )


def _read_balance(path: Path) -> list[dict[str, object]]:
    data = _read_json(path)
    return cast("list[dict[str, object]]", data.get("changes", []))


def _collect_statuses(value: object, counts: Counter[str]) -> None:
    if isinstance(value, dict):
        status = value.get("status")
        if isinstance(status, str):
            counts[status] += 1
        for item in value.values():
            _collect_statuses(item, counts)
    elif isinstance(value, list):
        for item in value:
            _collect_statuses(item, counts)


_SECONDS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*sec\b")
_MINUTES_RE = re.compile(r"(\d+)\s*min(?:\s+(\d+(?:\.\d+)?)\s*sec)?")
_RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[\u2013\u2014-]\s*(\d+(?:\.\d+)?)")
_PERCENT_RE = re.compile(r"(-?\+?\d+(?:\.\d+)?)\s*%")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_SINGLE_NUMBER_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*$")


def _parse_seconds(raw: str) -> float | None:
    minutes = _MINUTES_RE.search(raw)
    if minutes is not None:
        seconds = float(minutes.group(2) or 0.0)
        return int(minutes.group(1)) * 60 + seconds
    match = _SECONDS_RE.search(raw)
    if match is not None:
        return float(match.group(1))
    return None


def _parse_range(raw: str) -> tuple[float, float] | None:
    match = _RANGE_RE.search(raw)
    if match is not None:
        low, high = float(match.group(1)), float(match.group(2))
        return (low, high) if low <= high else (high, low)
    single = _SINGLE_NUMBER_RE.match(raw)
    if single is not None:
        return (0.0, float(single.group(1)))
    return None


def _parse_percent_fraction(raw: str) -> float | None:
    match = _PERCENT_RE.search(raw)
    if match is None:
        return None
    fraction = abs(float(match.group(1))) / 100.0
    if not 0.0 < fraction < 1.0:
        return None
    return fraction


def _parse_plain_number(raw: str) -> float | None:
    match = _NUMBER_RE.search(raw)
    if match is None:
        return None
    return float(match.group(0))


def _as_range(value: object) -> tuple[float, float] | None:
    if isinstance(value, tuple) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    return None


def _reference_number(value: object) -> float | None:
    """A numeric reference value; compound values use their per-hit part."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        per_hit = value.get("per_hit")
        if isinstance(per_hit, (int, float)):
            return float(per_hit)
    return None


def _optional_int(value: object) -> int | None:
    return int(value) if isinstance(value, int) else None


def _as_float(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def _as_bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _spawn_tuple(value: object) -> tuple[tuple[str, int], ...]:
    if not isinstance(value, dict):
        return ()
    unit = value.get("unit")
    if not isinstance(unit, str):
        return ()
    count = value.get("count", 1)
    return ((unit, int(count) if isinstance(count, int) else 1),)


def _spawn_schedules(value: object) -> tuple[SpawnSchedule, ...]:
    if not isinstance(value, dict):
        return ()
    unit = value.get("unit")
    if not isinstance(unit, str):
        return ()
    count = value.get("count", 1)
    interval = value.get("interval")
    return (
        SpawnSchedule(
            unit_key=unit,
            count=int(count) if isinstance(count, int) else 1,
            interval=(
                float(interval)
                if isinstance(interval, (int, float))
                and not isinstance(interval, bool)
                else None
            ),
        ),
    )


_DEFAULT_CATALOG: Catalog | None = None


def default_catalog() -> Catalog:
    global _DEFAULT_CATALOG
    if _DEFAULT_CATALOG is None:
        _DEFAULT_CATALOG = Catalog()
    return _DEFAULT_CATALOG


__all__ = [
    "ATTACK_FIELDS",
    "BALANCE_PROVENANCE",
    "LEGACY_PROVENANCE",
    "MECHANIC_FIELDS",
    "NOT_APPLICABLE_PROVENANCE",
    "REFERENCE_PROVENANCE",
    "REQUIRED_UNIT_FIELDS",
    "TOWER_PROVENANCE",
    "UNKNOWN_PROVENANCE",
    "UNMODELLED_CARD_EFFECTS",
    "UNMODELLED_SPELL_EFFECTS",
    "CardInfo",
    "Catalog",
    "CatalogError",
    "FieldGap",
    "MechanicsProfile",
    "Provenance",
    "SpawnSchedule",
    "SpellStats",
    "Summon",
    "TowerStats",
    "UnitStats",
    "UnknownValueError",
    "default_catalog",
]

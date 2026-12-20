"""Typed, provenance-aware game knowledge used by the intelligence engine.

The catalog resolves statistics by card, unit and level. It never looks a
unit up by name across unrelated cards, and it keeps fallback data visibly
unverified instead of presenting it as current game truth.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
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
UNMODELLED_SPELL_EFFECTS: dict[str, tuple[str, ...]] = {
    "clone": ("clone duplicates friendly troops",),
    "earthquake": ("earthquake building bonus and slowdown",),
    "freeze": ("freeze duration prevents movement and attacks",),
    "goblin_curse": ("curse summoned-goblin effect",),
    "graveyard": ("graveyard spawn cadence over its duration",),
    "heal_spirit": ("healing radius and heal effect",),
    "mirror": ("mirror copies the previous card",),
    "poison": ("poison damage-over-time and slowdown",),
    "rage": ("rage speed and attack-rate boost",),
    "the_log": ("log rolling path and knockback",),
    "tornado": ("tornado pulls troops to its centre",),
    "vines": ("vines root and damage-over-time effect",),
    "void": ("void lingering zone effect",),
    "zap": ("zap stun duration",),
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

# Single-use spirit troops attack once (an explosion) and are then gone.
# Their data rows have no flag for this, so the set is explicit here and the
# simulator reports it as an assumption. Freeze/slow/chain/heal side effects
# are separate mechanics and remain unmodelled.
ONE_SHOT_UNITS = frozenset(
    {"ice_spirit", "fire_spirit", "electro_spirit", "heal_spirit"}
)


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
    provenance: dict[str, Provenance] = field(default_factory=dict)

    @property
    def dps(self) -> float | None:
        if self.damage is None or self.hit_speed in (None, 0):
            return None
        return self.damage / self.hit_speed

    @property
    def missing_fields(self) -> tuple[str, ...]:
        required = (
            "hitpoints",
            "damage",
            "hit_speed",
            "first_hit",
            "range",
            "speed",
        )
        return tuple(
            name
            for name in required
            if getattr(self, name) is None
            and not (name == "damage" and self.building)
            and not (name == "speed" and self.building)
        )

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
    provenance: dict[str, Provenance] = field(default_factory=dict)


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


@dataclass(frozen=True)
class TowerStats:
    kind: str
    level: int
    hitpoints: float | None
    damage: float | None
    hit_speed: float
    range: float
    provenance: Provenance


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
            "missing_primary_fields": {
                key: list(
                    self.unit_stats(
                        key, self.card(key).primary_unit or "", 11
                    ).missing_fields
                )
                for key in self._cards
                if self.card(key).primary_unit is not None
                and self.unit_stats(
                    key, self.card(key).primary_unit or "", 11
                ).missing_fields
            },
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

        # A shield absent from the legacy unit dict is not the same as a
        # verified zero. Only the reference can explicitly provide one.
        if "shield_hitpoints" not in raw:
            values["shield_hitpoints"] = None

        for name in values:
            provenance[name] = LEGACY_PROVENANCE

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
        one_shot = unit_key in ONE_SHOT_UNITS
        if one_shot:
            provenance["one_shot"] = ONE_SHOT_PROVENANCE
        return UnitStats(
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
            provenance=provenance,
        )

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
            provenance=provenance,
        )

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


_DEFAULT_CATALOG: Catalog | None = None


def default_catalog() -> Catalog:
    global _DEFAULT_CATALOG
    if _DEFAULT_CATALOG is None:
        _DEFAULT_CATALOG = Catalog()
    return _DEFAULT_CATALOG


__all__ = [
    "BALANCE_PROVENANCE",
    "LEGACY_PROVENANCE",
    "REFERENCE_PROVENANCE",
    "TOWER_PROVENANCE",
    "CardInfo",
    "Catalog",
    "CatalogError",
    "Provenance",
    "SpellStats",
    "Summon",
    "TowerStats",
    "UnitStats",
    "default_catalog",
]

"""Level-specific card stats from the captured December 2026 reference.

The source is an unofficial game-data snapshot from Dec 3, before the Dec 8/16
balance changes. Official Level 11 overrides are applied for listed changes;
other levels retain their source provenance and must not be called post-patch
verified. Missing records fall back to the legacy export with explicit status.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

from clashroyale_noob_bot.constants.paths import SRC_DIR
from clashroyale_noob_bot.game import game_data

REFERENCE_PATH = (
    Path(SRC_DIR) / "data" / "card_level_reference_2026-12-03.json"
)
BALANCE_PATH = Path(SRC_DIR) / "data" / "balance_history" / "2026-12.json"

_FIELD_MAP = {
    "Hitpoints": "hitpoints",
    "Shield Hitpoints": "shield_hitpoints",
    "Damage": "damage",
    "Ranged Damage": "damage",
    "Area Damage": "damage",
    "Death Damage": "death_damage",
    "Hit Speed": "hit_speed",
    "First Hit": "first_hit",
    "First Hit Speed": "first_hit",
    "Range": "range",
    "Sight Range": "sight_range",
    "Projectile Range": "projectile_range",
    "Area Damage Radius": "area_damage_radius",
    "Lifetime": "lifetime",
}


@functools.cache
def reference() -> dict[str, Any]:
    try:
        return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"cards": {}, "capture": {"records": 0}}


@functools.cache
def balance_changes() -> list[dict[str, Any]]:
    try:
        return json.loads(BALANCE_PATH.read_text(encoding="utf-8"))["changes"]
    except (OSError, json.JSONDecodeError, KeyError):
        return []


def _numeric(value: int | float | dict | None) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict) and "per_hit" in value:
        return float(value["per_hit"]) * int(value.get("count", 1))
    return None


def _unit_card_keys(unit: str) -> list[str]:
    return [
        key
        for key, card in game_data.data()["cards"].items()
        if unit in card.get("units", [])
    ]


def unit_stats(name: str, level: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return level-specific unit stats plus per-stat provenance metadata."""
    legacy = game_data.unit_stats(name, min(level, game_data.max_level()))
    stats = dict(legacy)
    provenance: dict[str, Any] = {
        "source": "legacy_project_export",
        "game_version": None,
        "status": "unverified_legacy_fallback",
        "level": level,
    }
    cards = reference().get("cards", {})
    for card_key in _unit_card_keys(name):
        record = cards.get(card_key)
        if not record:
            continue
        for table in record.get("level_tables", []):
            if table.get("section") != "base":
                continue
            row = table.get("levels", {}).get(str(level))
            if row is None:
                continue
            for label, value in row.items():
                field = _FIELD_MAP.get(label)
                numeric = _numeric(value)
                if field and numeric is not None:
                    stats[field] = numeric
                    provenance[field] = {
                        "source": record["source_url"],
                        "game_version": record.get("game_data_version"),
                        "verified_on": record.get("source_updated_on"),
                        "level": level,
                        "status": "secondary_pre_balance_snapshot",
                    }
            break
    # The official Dec 2026 notes give changed card values at Level 11.
    if level == 11:
        for card_key in _unit_card_keys(name):
            for change in balance_changes():
                if (
                    change.get("card") != card_key
                    or change.get("form") != "base"
                ):
                    continue
                target = {
                    "damage": "damage",
                    "hitpoints": "hitpoints",
                    "hit_speed": "hit_speed",
                    "sight_range": "sight_range",
                }.get(change.get("stat"))
                if target and isinstance(
                    change.get("new_value"), (int, float)
                ):
                    stats[target] = change["new_value"]
                    provenance[target] = {
                        "source": "official_december_2026_balance_notes",
                        "game_version": "December 2026",
                        "verified_on": "2026-12-18",
                        "level": 11,
                        "status": "official_patch_value",
                    }
    stats["dps"] = (
        round(stats["damage"] / stats["hit_speed"], 1)
        if stats.get("damage") and stats.get("hit_speed")
        else None
    )
    stats["level"] = level
    stats["source_metadata"] = provenance
    return stats, provenance

"""Build the provenance-aware card catalogue from the project's legacy export.

This deliberately preserves unknowns. It does not claim the legacy export is a
current authoritative stat source; current balance updates belong in history.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "clashroyale_noob_bot" / "data"
legacy = json.loads((DATA / "game_data.json").read_text(encoding="utf-8"))

sources = [
    {
        "id": "legacy_game_data_export",
        "title": legacy.get("source", "Project legacy game data export"),
        "url": None,
        "source_type": "game_data_export",
        "game_version": None,
        "license_or_terms": "Existing project source; export date/version not recorded.",
    },
    {
        "id": "supercell_dec_2026_balance",
        "title": "December 2026 Balance Changes",
        "url": "https://supercell.com/en/games/clashroyale/blog/release-notes/december-2026-balance-changes/",
        "source_type": "official_patch_notes",
        "game_version": "December 2026; values at Level 11",
        "license_or_terms": None,
    },
    {
        "id": "supercell_dec_2026_update",
        "title": "What's New? December 2026",
        "url": "https://support.clashroyale.com/hc/en-us/articles/59470118373147-What-s-New-December-2026",
        "source_type": "official_patch_notes",
        "game_version": "December 2026",
        "license_or_terms": None,
    },
    {
        "id": "royaletools_catalog_dec_2026",
        "title": "All Clash Royale Cards with Stats",
        "url": "https://www.royaletools.com/cards",
        "source_type": "secondary_reference",
        "game_version": "Stats page says December 16, 2026",
        "license_or_terms": "Unofficial reference; cite and recheck before treating values as verified.",
    },
    {
        "id": "crtool_game_data_2026_12_03",
        "title": "All Card Stats (124 cards and 4 Tower Troops)",
        "url": "https://crtool.app/en/units/",
        "source_type": "secondary_reference",
        "game_version": "17.456.261204; updated December 3, 2026",
        "license_or_terms": "Unofficial game-data reference; exposes level tables through Level 16, but predates December 8 and 16 balance changes.",
    },
    {
        "id": "deckmelon_variant_catalog_dec_2026",
        "title": "All Clash Royale Cards & Characters 2026",
        "url": "https://deckmelon.com/cards",
        "source_type": "secondary_reference",
        "game_version": "December 2026",
        "license_or_terms": "Unofficial variant inventory; existence only, not mechanical stats.",
    },
    {
        "id": "tower_troop_ids_secondary",
        "title": "Tower Troop IDs observed in public Clash Royale API-backed profile data",
        "url": "https://zawarriors.win/player?tag=%23VL82229JV",
        "source_type": "secondary_reference",
        "game_version": "Observed December 2026",
        "license_or_terms": "Secondary observation; verify against official API before operational use.",
    },
    {
        "id": "public_api_catalog_observation",
        "title": "Card IDs observed in public API-backed profile data",
        "url": "https://zawarriors.win/player?tag=%23VL82229JV",
        "source_type": "secondary_reference",
        "game_version": "Observed December 2026",
        "license_or_terms": "Secondary API response mirror; verify against official API before operational use.",
    },
    {
        "id": "outofgames_barbarian_king",
        "title": "Barbarian King card listing",
        "url": "https://outof.games/realms/clash-royale/cards/barbarian-king/",
        "source_type": "secondary_reference",
        "game_version": "December 2026",
        "license_or_terms": "Secondary reference.",
    },
]


def fact(
    value: object,
    unit: str | None = None,
    level: int = 1,
    source: str = "legacy_game_data_export",
    status: str = "secondary_unverified",
    version: str | None = None,
    date: str | None = None,
    derivation: str | None = None,
) -> dict[str, object]:
    return {
        "value": value,
        "unit": unit,
        "level": level if value is not None else None,
        "level_invariant": False,
        "source_id": source if value is not None else None,
        "verified_on": date if value is not None else None,
        "game_version": version if value is not None else None,
        "status": status if value is not None else "unknown",
        "derivation": derivation,
    }


def unknown(unit: str | None = None) -> dict[str, object]:
    return fact(None, unit)


def unit_record(unit_key: str, count: int | None = None) -> dict[str, object]:
    u = legacy["units"].get(unit_key)
    c = count if count is not None else 1
    result = {
        "name": (u or {}).get("game_name", unit_key),
        "count": fact(c, "units/card"),
        "facts": {},
    }
    fields = {
        "hitpoints": "hitpoints",
        "shield_hitpoints": "hitpoints",
        "damage": "damage/hit",
        "death_damage": "damage",
        "hit_speed": "seconds/hit",
        "first_hit": "seconds",
        "area_damage_radius": "tiles",
        "range": "tiles",
        "sight_range": "tiles",
        "collision_radius": "tiles",
        "deploy_time": "seconds",
        "lifetime": "seconds",
        "speed": "game-specific movement speed",
        "mass": "game-specific mass",
        "projectile": "boolean",
        "flying": "boolean",
        "attacks_air": "boolean",
        "attacks_ground": "boolean",
        "building": "boolean",
        "targets_only_buildings": "boolean",
    }
    for key, unit_name in fields.items():
        value = u.get(key) if u else None
        # This export's values are level-one rows according to its scaling model;
        # its provenance/version is absent, so all populated facts stay unverified.
        result["facts"][key] = fact(value, unit_name)
    if u:
        if (
            isinstance(u.get("damage"), (int, float))
            and isinstance(u.get("hit_speed"), (int, float))
            and u["hit_speed"] > 0
        ):
            result["facts"]["dps"] = fact(
                round(u["damage"] / u["hit_speed"], 6),
                "damage/second",
                status="derived",
                derivation="single-target damage per hit divided by hit interval; excludes travel, retargeting, overkill, effects, and combat interruption",
            )
        else:
            result["facts"]["dps"] = unknown("damage/second")
        for spawned_key in ("spawns", "death_spawns"):
            spawned = u.get(spawned_key)
            if spawned:
                result["facts"][spawned_key] = fact(
                    spawned, "structured spawn data"
                )
    return result


# Current catalogue metadata, where not present in the legacy export, comes from
# an unofficial current catalogue and remains explicitly unverified.
catalog_meta = {
    "minion_giant": ("Minion Giant", 4, "rare", 26000107),
    "ronin": ("Ronin", 5, "legendary", 26000106),
    "barbarian_king": ("Barbarian King", 7, "champion", 26000108),
}

evolutions = [
    "mirror",
    "ice_spirit",
    "skeletons",
    "bats",
    "bomber",
    "giant_snowball",
    "wall_breakers",
    "zap",
    "archers",
    "cannon",
    "dart_goblin",
    "firecracker",
    "goblin_barrel",
    "knight",
    "princess",
    "royal_ghost",
    "skeleton_army",
    "skeleton_barrel",
    "baby_dragon",
    "battle_ram",
    "furnace",
    "goblin_cage",
    "goblin_drill",
    "hunter",
    "inferno_dragon",
    "lumberjack",
    "mortar",
    "musketeer",
    "tesla",
    "valkyrie",
    "archer_queen",
    "barbarians",
    "electro_dragon",
    "executioner",
    "giant",
    "minion_horde",
    "royal_hogs",
    "witch",
    "wizard",
    "elite_barbarians",
    "goblin_giant",
    "royal_giant",
    "electro_giant",
    "mega_knight",
    "pekka",
    "royal_recruits",
]
hero_forms = [
    "barbarian_barrel",
    "berserker",
    "goblins",
    "ice_golem",
    "ice_wizard",
    "knight",
    "mega_minion",
    "tombstone",
    "dark_prince",
    "electro_wizard",
    "magic_archer",
    "minipekka",
    "musketeer",
    "valkyrie",
    "balloon",
    "bowler",
    "giant",
    "wizard",
]

cards = []
for key, c in legacy["cards"].items():
    card_name = c.get("game_name", key).replace("_", " ")
    # Use explicit human-readable key transformations for awkward game names.
    name_overrides = {
        "minipekka": "Mini P.E.K.K.A",
        "pekka": "P.E.K.K.A",
        "x_bow": "X-Bow",
        "the_log": "The Log",
    }
    card_name = name_overrides.get(key, card_name)
    card = {
        "key": key,
        "name": card_name,
        "id": fact(c.get("id"), "card id"),
        "kind": "base_card",
        "card_type": c.get("type", "unknown")
        if c.get("type") in ("troop", "spell", "building")
        else "unknown",
        "elixir_cost": fact(c.get("cost"), "elixir"),
        "rarity": fact(c.get("rarity"), "rarity"),
        "facts": {},
        "units": [],
        "mechanics": [],
        "form_keys": [],
    }
    for field, unit_name in {
        "deployment_time": "seconds",
        "spawn_effects": "structured mechanics",
        "target_type": "ground/air/both/none",
        "attack_type": "attack category",
        "targets": "target classes",
        "dps": "damage/second",
        "first_hit_delay": "seconds",
        "projectile_travel_time": "seconds",
        "attack_interval": "seconds",
        "area_damage": "damage",
        "crown_tower_damage": "damage",
        "projectile_damage": "damage",
        "death_damage": "damage",
        "spawn_damage": "damage",
        "special_ability_damage": "damage",
        "lifetime": "seconds",
        "damage_over_time": "structured effect",
        "movement_speed": "game-specific movement speed",
        "attack_range": "tiles",
        "melee_range": "tiles",
        "projectile_range": "tiles",
        "acquisition_range": "tiles",
        "collision_radius": "tiles",
        "deployment_area": "tiles",
        "target_acquisition": "mechanic",
        "movement_behavior": "mechanic",
        "target_priority": "mechanic",
        "shield_health": "hitpoints",
        "unit_spawn_interval": "seconds",
        "summoned_units": "structured unit data",
        "special_mechanics": "structured mechanics",
    }.items():
        card["facts"][field] = unknown(unit_name)
    for sm in c.get("summons", []):
        card["units"].append(unit_record(sm.get("unit"), sm.get("count")))
    spell = c.get("spell")
    for field, units in (
        ("damage", "damage per wave/hit"),
        ("crown_tower_damage_percent", "percent"),
        ("radius", "tiles"),
        ("waves", "waves"),
    ):
        if spell and field in spell:
            card["facts"]["spell_" + field] = fact(spell[field], units)
    for special in ("target_anywhere",):
        if special in c:
            card["facts"][special] = fact(c[special], "boolean")
    if c.get("summons"):
        card["mechanics"].append(
            {
                "name": "summons",
                "parameters": {
                    "summary": fact(c["summons"], "structured summon data")
                },
            }
        )
    if key == "barbarian_king":
        official = {
            "source": "supercell_dec_2026_update",
            "status": "verified",
            "date": "2026-12-18",
            "version": "December 2026",
        }
        card["facts"].update(
            {
                "ability_elixir_cost": fact(3, "elixir", **official),
                "enrage_trigger_opponent_cards": fact(
                    4, "cards played while King is on field", **official
                ),
                "ability_name": fact("Gauntlet Grab", "name", **official),
            }
        )
        card["mechanics"].append(
            {
                "name": "Gauntlet Grab",
                "parameters": {
                    "pulls_nearby_enemy_troops": fact(
                        True, "boolean", **official
                    ),
                    "can_damage_air": fact(True, "boolean", **official),
                    "damage": unknown("damage"),
                },
            }
        )
    if key == "archer_queen":
        official = {
            "source": "supercell_dec_2026_update",
            "status": "verified",
            "date": "2026-12-18",
            "version": "December 2026",
        }
        card["mechanics"].append(
            {
                "name": "Evolution spawns Sneaky Archers",
                "parameters": {
                    "sneaky_archers_spawned": fact(2, "units", **official),
                    "evolution_cycles": fact(1, "cycles", **official),
                },
            }
        )
    cards.append(card)

for key, (name, cost, rarity, cid) in catalog_meta.items():
    # cost/rarity are supported by the dated current card catalogue, not a game-file export.
    id_src = (
        "outofgames_barbarian_king"
        if key == "barbarian_king"
        else "public_api_catalog_observation"
    )
    card = {
        "key": key,
        "name": name,
        "id": fact(
            cid,
            "card id",
            source=id_src,
            status="secondary_unverified",
            date="2026-12-18",
            version="December 2026",
        )
        if cid
        else unknown("card id"),
        "kind": "base_card",
        "card_type": "troop",
        "elixir_cost": fact(
            cost,
            "elixir",
            source="royaletools_catalog_dec_2026",
            status="secondary_unverified",
            date="2026-12-18",
            version="December 2026",
        ),
        "rarity": fact(
            rarity,
            "rarity",
            source="royaletools_catalog_dec_2026",
            status="secondary_unverified",
            date="2026-12-18",
            version="December 2026",
        ),
        "facts": {},
        "units": [],
        "mechanics": [],
        "form_keys": [],
    }
    cards.append(card)

tower_meta = [
    ("tower_princess", "Tower Princess", 159000000, "common"),
    ("cannoneer", "Cannoneer", 159000001, "epic"),
    ("dagger_duchess", "Dagger Duchess", 159000002, "legendary"),
    ("royal_chef", "Royal Chef", 159000004, "legendary"),
]
tower_troops = []
for key, name, cid, rarity in tower_meta:
    tower_troops.append(
        {
            "key": key,
            "name": name,
            "id": fact(
                cid,
                "tower troop id",
                source="tower_troop_ids_secondary",
                status="secondary_unverified",
            ),
            "kind": "tower_troop",
            "card_type": "tower_troop",
            "elixir_cost": unknown("elixir (not played as a regular card)"),
            "rarity": fact(
                rarity,
                "rarity",
                source="tower_troop_ids_secondary",
                status="secondary_unverified",
            ),
            "facts": {
                name: unknown(unit)
                for name, unit in {
                    "hitpoints": "hitpoints",
                    "damage_per_hit": "damage/hit",
                    "damage_per_second": "damage/second",
                    "attack_interval": "seconds",
                    "first_hit_delay": "seconds",
                    "attack_range": "tiles",
                    "target_type": "ground/air/both",
                    "target_acquisition": "mechanic",
                    "special_mechanics": "structured mechanics",
                }.items()
            },
            "units": [],
            "mechanics": [],
            "form_keys": [],
        }
    )

forms = []
form_seen = set()
variant_unknowns = {
    name: unknown(unit)
    for name, unit in {
        "hitpoints": "hitpoints",
        "shield_health": "hitpoints",
        "damage_per_hit": "damage/hit",
        "damage_per_second": "damage/second",
        "attack_interval": "seconds",
        "first_hit_delay": "seconds",
        "area_damage": "damage",
        "crown_tower_damage": "damage",
        "death_damage": "damage",
        "spawn_damage": "damage",
        "special_ability_damage": "damage",
        "movement_speed": "game-specific speed",
        "attack_range": "tiles",
        "target_type": "ground/air/both/none",
        "deployment_time": "seconds",
        "lifetime": "seconds",
        "special_mechanics": "structured mechanics",
    }.items()
}
for base_key in evolutions:
    if base_key not in legacy["cards"] or base_key in form_seen:
        continue
    form_seen.add(base_key)
    fk = base_key + "_evolution"
    cycle_fact = (
        fact(
            1,
            "cycles",
            source="supercell_dec_2026_update",
            status="verified",
            date="2026-12-18",
            version="December 2026",
        )
        if base_key == "archer_queen"
        else unknown("cycles")
    )
    forms.append(
        {
            "key": fk,
            "base_card_key": base_key,
            "form_type": "evolution",
            "name": "Evolution",
            "cycles": cycle_fact,
            "facts": {
                "existence": fact(
                    True,
                    "boolean",
                    level=None,
                    source="deckmelon_variant_catalog_dec_2026",
                    status="secondary_unverified",
                    date="2026-12-18",
                    version="December 2026",
                ),
                **variant_unknowns,
            },
            "units": [],
            "mechanics": [],
        }
    )
    next(x for x in cards if x["key"] == base_key)["form_keys"].append(fk)
for base_key in hero_forms:
    if base_key not in legacy["cards"]:
        continue
    fk = base_key + "_hero"
    forms.append(
        {
            "key": fk,
            "base_card_key": base_key,
            "form_type": "hero",
            "name": "Hero",
            "facts": {
                "existence": fact(
                    True,
                    "boolean",
                    level=None,
                    source="deckmelon_variant_catalog_dec_2026",
                    status="secondary_unverified",
                    date="2026-12-18",
                    version="December 2026",
                ),
                **variant_unknowns,
            },
            "units": [],
            "mechanics": [],
        }
    )
    next(x for x in cards if x["key"] == base_key)["form_keys"].append(fk)

out = {
    "schema_version": 1,
    "snapshot": {
        "verified_on": "2026-12-18",
        "game_version": "December 2026 balance snapshot; exact client build not independently verified",
        "level_scale": "Legacy export records Level 1 stats; official Dec 2026 patch deltas are Level 11. Never compare across levels without a verified scaler.",
        "level_data_targets": {
            "required_levels": [11, 16],
            "desired_levels": list(range(1, 17)),
            "maximum_playable_level": 16,
            "reference_source": "crtool_game_data_2026_12_03",
            "reference_state": "available_not_imported",
            "reference_coverage": "level tables through Level 16 for cards and Tower Troops",
            "balance_reconciliation": "Apply Supercell December 8 and 16 changes. Patch notes state changed values at Level 11; Level 16 for changed stats must be sourced or derived only with a documented, validated scaling rule.",
        },
        "notes": "Inventory targets 124 regular cards + 4 Tower Troops. Current data completeness is partial: this catalogue preserves local Level 1 export facts, marks them secondary_unverified because their source build/date is absent, and leaves unsupported fields unknown. Do not use as current gameplay truth until validated.",
    },
    "sources": sources,
    "coverage": {
        "base_cards_expected": 124,
        "base_cards_present": len(cards),
        "tower_troops_expected": 4,
        "tower_troops_present": len(tower_troops),
        "evolution_forms_expected_from_secondary_catalog": 46,
        "evolution_forms_recorded": sum(
            x["form_type"] == "evolution" for x in forms
        ),
        "hero_forms_expected_from_secondary_catalog": 18,
        "hero_forms_recorded": sum(x["form_type"] == "hero" for x in forms),
        "note": "Catalog inventory is populated; card mechanics/stat coverage is partial and unsupported values are explicitly unknown.",
    },
    "cards": cards,
    "forms": forms,
    "tower_troops": tower_troops,
}
(DATA / "card_knowledge.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)

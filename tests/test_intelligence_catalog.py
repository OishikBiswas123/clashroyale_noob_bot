"""The catalog resolves exact card/unit/level statistics with provenance."""

import pytest

from clashroyale_noob_bot.intelligence.catalog import (
    BALANCE_PROVENANCE,
    REFERENCE_PROVENANCE,
    Catalog,
    CatalogError,
    UnknownValueError,
    default_catalog,
)


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return Catalog()


@pytest.mark.parametrize(
    ("card", "unit", "hp", "damage"),
    [
        ("bats", "bat", 81, 81),
        ("goblins", "goblin", 202, 125),
        ("barbarians", "barbarian", 716, 192),
        ("fire_spirit", "fire_spirit", 215, 215),
        ("musketeer", "musketeer", 721, 217),
        ("battle_ram", "battle_ram", 967, 286),
        ("battle_ram", "barbarian", 716, 192),
        ("archers", "archer", 304, 112),
        ("bomber", "bomber", 304, 212),
        ("valkyrie", "valkyrie", 1907, 266),
        ("minions", "minion", 230, 107),
        ("minipekka", "minipekka", 1390, 755),
    ],
)
def test_level_11_card_specific_stats(
    catalog: Catalog, card: str, unit: str, hp: float, damage: float
) -> None:
    stats = catalog.unit_stats(card, unit, 11)
    assert stats.hitpoints == hp
    assert stats.damage == damage
    assert stats.provenance["hitpoints"] == REFERENCE_PROVENANCE
    assert stats.provenance["damage"] == REFERENCE_PROVENANCE


def test_shared_units_do_not_overwrite_each_other(catalog: Catalog) -> None:
    goblins = catalog.unit_stats("goblins", "goblin", 11)
    barrel = catalog.unit_stats("goblin_barrel", "goblin", 11)
    spear = catalog.unit_stats("goblin_hut", "spear_goblin", 11)
    assert goblins.hitpoints == barrel.hitpoints == 202
    assert spear.hitpoints == 133
    assert spear.damage == 81


def test_missing_reference_row_is_marked_unverified_not_guessed(
    catalog: Catalog,
) -> None:
    stats = catalog.unit_stats("skeletons", "skeleton", 11)
    # The reference has no skeleton row here; the legacy export is used and
    # labelled as such rather than presented as current game truth.
    assert (stats.hitpoints, stats.damage) == (81, 81)
    assert stats.provenance["hitpoints"].status == "unverified_legacy"


def test_exact_level_lookup_does_not_borrow_another_level(
    catalog: Catalog,
) -> None:
    # The reference starts Archer Queen at Level 11. A Level 10 lookup must
    # not borrow the Level 11 row; it falls back to the legacy export and
    # labels the fallback as unverified.
    stats = catalog.unit_stats("archer_queen", "archer_queen", 10)
    assert stats.level == 10
    assert stats.provenance["hitpoints"].status == "unverified_legacy"
    assert (
        catalog.unit_stats("archer_queen", "archer_queen", 11)
        .provenance["hitpoints"]
        .status
        == "secondary_unverified"
    )


def test_balance_override_is_applied_and_attributed(catalog: Catalog) -> None:
    # December 2026 notes changed a base-form Level 11 stat where present.
    report = catalog.balance_override_examples()
    assert report
    for card_key, field, old, new in report:
        info = catalog.card(card_key)
        assert info.units
        unit = info.primary_unit
        assert unit is not None
        stats = catalog.unit_stats(card_key, unit, 11)
        value = getattr(stats, field)
        assert value == float(new)
        assert stats.provenance[field] == BALANCE_PROVENANCE
        assert old != new


def test_unknown_card_or_unit_raises(catalog: Catalog) -> None:
    with pytest.raises(CatalogError):
        catalog.card("not_a_card")
    with pytest.raises(CatalogError):
        catalog.unit_stats("archers", "goblin", 11)


def test_spell_stats_use_waves_and_crown_damage(catalog: Catalog) -> None:
    arrows = catalog.spell_stats("arrows", 11)
    assert arrows.damage == 122
    assert arrows.crown_tower_damage == 25
    assert arrows.waves == 3
    assert arrows.provenance["damage"] == REFERENCE_PROVENANCE
    fireball = catalog.spell_stats("fireball", 11)
    assert fireball.damage == 688
    assert fireball.crown_tower_damage == 159


def test_tower_stats_are_level_aware(catalog: Catalog) -> None:
    princess = catalog.tower_stats("princess", 11)
    king = catalog.tower_stats("king", 11)
    assert princess.hitpoints == 3052
    assert king.hitpoints == 4824
    assert princess.range == 7.5
    assert king.range == 7.0


def test_spirit_units_are_marked_one_shot_with_assumption_provenance(
    catalog: Catalog,
) -> None:
    for unit_key in (
        "ice_spirit",
        "fire_spirit",
        "electro_spirit",
        "heal_spirit",
    ):
        card_key = catalog.canonical_card_for_unit(unit_key).key
        stats = catalog.unit_stats(card_key, unit_key, 11)
        assert stats.one_shot is True
        assert stats.provenance["one_shot"].status == "assumption"
    # A regular troop is not single-use.
    assert catalog.unit_stats("knight", "knight", 11).one_shot is False


def test_default_catalog_is_cached() -> None:
    assert default_catalog() is default_catalog()


def test_every_known_unit_resolves_for_its_primary_card(
    catalog: Catalog,
) -> None:
    unresolved = []
    for card_key in catalog.card_keys:
        card = catalog.card(card_key)
        for unit_key in card.units:
            try:
                stats = catalog.unit_stats(card_key, unit_key, 11)
            except CatalogError:
                unresolved.append((card_key, unit_key))
                continue
            assert stats.card_key == card_key
            assert stats.unit_key == unit_key
    assert unresolved == []


@pytest.mark.parametrize(
    ("card_key", "hitpoints"),
    [
        ("barbarian_hut", 1164),
        ("elixir_collector", 1070),
        ("goblin_cage", 780),
        ("goblin_hut", 1180),
        ("tombstone", 529),
    ],
)
def test_non_attacking_buildings_report_attack_fields_as_not_applicable(
    catalog: Catalog, card_key: str, hitpoints: float
) -> None:
    card = catalog.card(card_key)
    assert card.primary_unit is not None
    stats = catalog.unit_stats(card_key, card.primary_unit, 11)
    assert stats.category == "non_attacking_building"
    assert stats.hitpoints == hitpoints
    assert stats.missing_fields == ()
    assert set(stats.not_applicable_fields) == {
        "damage",
        "hit_speed",
        "first_hit",
        "range",
        "speed",
    }
    for field_name in stats.not_applicable_fields:
        gap = stats.gap_for(field_name)
        assert gap is not None
        assert gap.status == "not_applicable"
        assert "building" in gap.reason
        assert stats.provenance[field_name].status == "not_applicable"
    assert stats.require_number("hitpoints") == hitpoints
    with pytest.raises(UnknownValueError, match="not applicable"):
        stats.require_number("damage")


def test_x_bow_first_hit_is_unknown_and_never_guessed(
    catalog: Catalog,
) -> None:
    stats = catalog.unit_stats("x_bow", "x_bow", 11)
    assert stats.category == "attacking_building"
    assert (stats.hitpoints, stats.damage) == (1600, 61)
    assert stats.speed is None
    assert stats.missing_fields == ("first_hit",)
    assert stats.not_applicable_fields == ("speed",)
    assert stats.provenance["speed"].status == "not_applicable"
    assert stats.provenance["first_hit"].status == "unknown"
    assert stats.require_number("damage") == 61
    with pytest.raises(UnknownValueError, match=r"first_hit is unknown"):
        stats.require_number("first_hit")


def test_spell_projectile_unit_is_not_treated_as_a_troop(
    catalog: Catalog,
) -> None:
    stats = catalog.unit_stats("giant_snowball", "giant_snowball", 11)
    assert stats.category == "spell_projectile"
    assert stats.missing_fields == ()
    assert set(stats.not_applicable_fields) == {
        "hitpoints",
        "damage",
        "hit_speed",
        "first_hit",
        "range",
        "speed",
    }
    for name in stats.not_applicable_fields:
        gap = stats.gap_for(name)
        assert gap is not None
        assert "spell projectile" in gap.reason
    assert catalog.is_spell_payload("giant_snowball", "giant_snowball", 11)
    spell = catalog.spell_stats("giant_snowball", 11)
    assert (spell.damage, spell.crown_tower_damage, spell.radius) == (
        179,
        45,
        2.5,
    )
    assert spell.missing_fields == ()
    assert spell.require_number("damage") == 179
    assert any(
        "knockback" in note
        for note in catalog.card(
            "giant_snowball"
        ).note_unmodelled_spell_effects()
    )


def test_auxiliary_death_effect_placeholder_is_not_unknown_data(
    catalog: Catalog,
) -> None:
    for card_key in (
        "balloon",
        "bomb_tower",
        "giant_skeleton",
        "mighty_miner",
    ):
        stats = catalog.unit_stats(card_key, "bomb", 11)
        assert stats.effect_entity is True
        assert stats.category == "auxiliary_effect"
        assert stats.missing_fields == ()
        assert set(stats.not_applicable_fields) == {
            "hitpoints",
            "damage",
            "hit_speed",
            "first_hit",
            "range",
            "speed",
        }
        gap = stats.gap_for("damage")
        assert gap is not None
        assert "auxiliary effect entity" in gap.reason
        with pytest.raises(UnknownValueError, match="not applicable"):
            stats.require_number("damage")
    # The death damage lives on the parent unit from the reference table.
    assert catalog.unit_stats("balloon", "balloon", 11).death_damage == 240
    assert (
        catalog.unit_stats("bomb_tower", "bomb_tower", 11).death_damage == 222
    )
    assert (
        catalog.unit_stats("giant_skeleton", "giant_skeleton", 11).death_damage
        == 688
    )


def test_death_only_and_zero_damage_units_use_their_own_category(
    catalog: Catalog,
) -> None:
    barrel = catalog.unit_stats("skeleton_barrel", "skeleton_barrel", 11)
    assert barrel.category == "death_effect_unit"
    assert barrel.damage is None
    assert barrel.death_damage == 163
    assert barrel.provenance["death_damage"] == REFERENCE_PROVENANCE
    assert barrel.missing_fields == ()
    assert set(barrel.not_applicable_fields) == {
        "damage",
        "hit_speed",
        "first_hit",
        "range",
    }
    notes = catalog.card("skeleton_barrel").note_unmodelled_card_effects()
    assert any("skeleton release" in note for note in notes)

    bush = catalog.unit_stats("suspicious_bush", "suspicious_bush", 11)
    assert bush.category == "non_attacking_unit"
    assert bush.damage == 0
    assert bush.missing_fields == ()
    assert set(bush.not_applicable_fields) == {
        "damage",
        "hit_speed",
        "first_hit",
        "range",
    }
    assert any(
        "bush goblin" in note
        for note in catalog.card(
            "suspicious_bush"
        ).note_unmodelled_card_effects()
    )


def test_spell_and_tower_unknown_value_guards(catalog: Catalog) -> None:
    fireball = catalog.spell_stats("fireball", 11)
    assert fireball.require_number("damage") == 688
    assert fireball.require_number("crown_tower_damage") == 159

    barrel = catalog.spell_stats("barbarian_barrel", 11)
    assert barrel.missing_fields == ("crown_tower_damage",)
    with pytest.raises(
        UnknownValueError, match="crown_tower_damage is unknown"
    ):
        barrel.require_number("crown_tower_damage")

    poison = catalog.spell_stats("poison", 11)
    assert poison.missing_fields == ()
    with pytest.raises(UnknownValueError, match="not applicable"):
        poison.require_number("damage")
    assert poison.require_number("radius") == 3.5

    void = catalog.spell_stats("void", 11)
    assert (void.damage, void.crown_tower_damage) == (696, 97)
    assert void.missing_fields == ()

    princess = catalog.tower_stats("princess", 11)
    assert princess.require_number("hitpoints") == 3052
    assert princess.require_number("damage") > 0


def test_field_coverage_and_inventory_report_are_consistent(
    catalog: Catalog,
) -> None:
    report = catalog.inventory_report()
    coverage = report["field_coverage"]
    assert coverage["level"] == 11
    unit_pairs = coverage["card_units"]
    assert unit_pairs == sum(
        1 for key in catalog.card_keys for _ in catalog.card(key).units
    )
    for name, entry in coverage["unit_fields"].items():
        assert (
            entry["known"] + entry["unknown"] + entry["not_applicable"]
            == unit_pairs
        ), name
        assert "unknown" not in entry["by_provenance"]
    assert sum(coverage["unit_categories"].values()) == unit_pairs
    spell_total = sum(
        1 for key in catalog.card_keys if catalog.card(key).spell is not None
    )
    for name, entry in coverage["spell_fields"].items():
        assert (
            entry["known"] + entry["unknown"] + entry["not_applicable"]
            == spell_total
        ), name
        assert "unknown" not in entry["by_provenance"]
    assert sum(coverage["spell_kinds"].values()) == spell_total

    assert report["missing_primary_fields"] == {"x_bow": ["first_hit"]}
    assert list(coverage["unknown_unit_gaps"]) == ["x_bow/x_bow"]
    assert set(coverage["unknown_spell_fields"]) == {
        "barbarian_barrel",
        "royal_delivery",
    }
    assert report["not_applicable_primary_fields"]["barbarian_hut"] == [
        "damage",
        "hit_speed",
        "first_hit",
        "range",
        "speed",
    ]
    assert report["unmodelled_card_effects"]["elixir_collector"]
    assert report["unmodelled_card_effects"]["skeleton_barrel"]
    assert report["unmodelled_card_effects"]["suspicious_bush"]
    assert report["unmodelled_spell_effects"]["giant_snowball"]
    assert report["field_gap_policy"]["not_applicable"]
    assert report["unknown_value_guard"]["exception"] == "UnknownValueError"
    assert any(
        source["status"] == "not_applicable"
        for source in report["provenance_sources"]
    )

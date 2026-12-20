"""The catalog resolves exact card/unit/level statistics with provenance."""

import pytest

from clashroyale_noob_bot.intelligence.catalog import (
    BALANCE_PROVENANCE,
    REFERENCE_PROVENANCE,
    Catalog,
    CatalogError,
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

"""Spell casts from area effects and their damage signature."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from clashroyale_noob_bot.detectors.spell_detector import (
    ARENA_BOX,
    COLS,
    ROWS,
    SpellDetector,
    spell_catalog,
)
from clashroyale_noob_bot.game.towers import Tower, Towers

if TYPE_CHECKING:
    from clashroyale_noob_bot.game.events import SpellCast


def _base() -> np.ndarray:
    return np.full((652, 368, 3), (60, 120, 80), np.uint8)


def _flash(
    base: np.ndarray, tile_x: float, tile_y: float, radius: float
) -> np.ndarray:
    """A bright ellipse of ``radius`` tiles centred on bot tile coords."""
    image = base.copy()
    left, top, right, bottom = ARENA_BOX
    width, height = right - left, bottom - top
    px = left + tile_x / COLS * width
    py = top + (ROWS - tile_y) / ROWS * height
    rx = radius / COLS * width
    ry = radius / ROWS * height
    cv2.ellipse(
        image,
        (int(px), int(py)),
        (int(rx), int(ry)),
        0,
        0,
        360,
        (255, 255, 200),
        -1,
    )
    return image


def _towers(
    *, left_ally: float = 3052, left_enemy: float = 3052, level: int = 11
) -> Towers:
    return Towers(
        left_ally_princess=Tower(hp=left_ally, level=level),
        right_ally_princess=Tower(hp=3052, level=level),
        ally_king=Tower(hp=4824, level=level),
        left_enemy_princess=Tower(hp=left_enemy, level=level),
        right_enemy_princess=Tower(hp=3052, level=level),
        enemy_king=Tower(hp=4824, level=level),
    )


def test_spell_catalog_covers_the_damaging_spells() -> None:
    names = {spell.name for spell in spell_catalog()}
    assert {"arrows", "fireball", "zap", "rocket", "lightning"} <= names
    assert "knight" not in names


def test_enemy_arrows_on_our_tower_are_named_from_radius_and_damage() -> None:
    base = _base()
    detector = SpellDetector()
    assert (
        detector.observe(base, towers=_towers(), allies=[], enemies=[]) == []
    )

    flash = _flash(base, 4.0, 7.0, 3.5)
    # Arrows at level 11 deal 24 crown-tower damage.
    hurt = _towers(left_ally=3052 - 24)
    events: list[SpellCast] = []
    for image, towers in (
        (flash, _towers()),
        (flash, hurt),
        (base, hurt),
        (base, hurt),
    ):
        events.extend(
            detector.observe(
                image, towers=towers, allies=[], enemies=[], elapsed=1.0
            )
        )
    # Counted exactly once, even though the effect lasted two frames.
    assert len(events) == 1
    event = events[0]
    assert event.side == "enemy"
    assert event.card == "arrows"
    assert event.cost == 3.0
    assert event.basis == "vfx+tower_damage"
    assert event.confidence >= 0.8
    assert event.tile_x == 4
    assert abs(event.tile_y - 7) <= 1
    assert event.elapsed == 1.0


def test_our_rocket_on_their_tower_is_an_ally_cast() -> None:
    base = _base()
    detector = SpellDetector()
    detector.observe(base, towers=_towers(), allies=[], enemies=[])
    flash = _flash(base, 4.0, 26.0, 2.0)
    # Rocket at level 11 deals 341 crown-tower damage.
    hurt = _towers(left_enemy=3052 - 341)
    events: list[SpellCast] = []
    for image, towers in (
        (flash, _towers()),
        (flash, hurt),
        (base, hurt),
    ):
        events.extend(
            detector.observe(image, towers=towers, allies=[], enemies=[])
        )
    assert len(events) == 1
    assert events[0].side == "ally"
    assert events[0].card == "rocket"
    assert events[0].cost == 6.0


def test_unexplained_area_damage_is_emitted_unnamed() -> None:
    base = _base()
    detector = SpellDetector()
    detector.observe(base, towers=_towers(), allies=[], enemies=[])
    flash = _flash(base, 4.0, 7.0, 3.5)
    # A drop that matches no spell's crown-tower damage: the event is real
    # (something was cast) but its card can't be named, so the ledger will
    # carry it as uncertainty instead of guessing.
    hurt = _towers(left_ally=3052 - 1200)
    events: list[SpellCast] = []
    for image, towers in (
        (flash, _towers()),
        (flash, hurt),
        (base, hurt),
        (base, hurt),
    ):
        events.extend(
            detector.observe(image, towers=towers, allies=[], enemies=[])
        )
    assert len(events) == 1
    assert events[0].card is None
    assert events[0].cost is None
    assert events[0].basis == "vfx+tower_damage_unknown"


def test_noise_without_damage_is_not_a_spell() -> None:
    base = _base()
    detector = SpellDetector()
    detector.observe(base, towers=_towers(), allies=[], enemies=[])
    flash = _flash(base, 4.0, 12.0, 1.2)  # below the confirm logic, no damage
    events: list[SpellCast] = []
    for image in (flash, base, base, base, base):
        events.extend(
            detector.observe(image, towers=_towers(), allies=[], enemies=[])
        )
    assert events == []


def test_reset_forgets_the_previous_frame() -> None:
    detector = SpellDetector()
    detector.observe(_base(), towers=_towers(), allies=[], enemies=[])
    detector.reset()
    # After a reset the first frame is a baseline, never a difference.
    events = detector.observe(
        _flash(_base(), 4.0, 7.0, 3.5),
        towers=_towers(left_ally=3052 - 24),
        allies=[],
        enemies=[],
    )
    assert events == []


def test_state_carries_events_by_default() -> None:
    from tests.conftest import make_state

    state = make_state()
    assert state.events == []

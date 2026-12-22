"""Swarm decoding: close-together small units each keep their own foot."""

from __future__ import annotations

import numpy as np

from clashroyale_noob_bot.detectors.unit_detector import (
    DETECTOR_UNITS,
    SWARM_UNITS,
    UnitDetector,
)


def _bare_detector() -> UnitDetector:
    """A UnitDetector without loading the model: just the tables _feet uses."""
    detector = object.__new__(UnitDetector)
    detector.units = DETECTOR_UNITS
    detector._foot_groups = np.arange(2 * len(DETECTOR_UNITS), dtype=np.int64)
    return detector


def _index(name: str) -> int:
    for index, unit in enumerate(DETECTOR_UNITS):
        if unit.name == name:
            return index
    raise AssertionError(f"{name} is not in the unit model")


def _grid(
    sub: int = 2,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    rows, cols = UnitDetector.ROWS * sub, UnitDetector.COLS * sub
    probs = np.zeros((2 * len(DETECTOR_UNITS), rows, cols), np.float32)
    offsets = np.zeros((2, rows, cols), np.float32)
    return probs, offsets, rows, cols


def test_swarm_units_include_skeletons_bats_and_goblins() -> None:
    assert {
        "skeleton",
        "bat",
        "spear_goblin",
        "goblin",
        "minion",
    } <= SWARM_UNITS
    assert "knight" not in SWARM_UNITS
    assert UnitDetector.SWARM_MERGE_RADIUS < UnitDetector.MERGE_RADIUS


def test_two_skeletons_half_a_tile_apart_are_both_kept() -> None:
    detector = _bare_detector()
    probs, offsets, _, _ = _grid()
    skeleton = _index("skeleton")
    channel = 2 * skeleton  # ally side
    # Two adjacent half-tile cells: feet at (5.0, 5.0) and (5.0, 5.5).
    probs[channel, 10, 10] = 0.9
    probs[channel, 10, 11] = 0.8
    found = detector._feet(probs, offsets)
    assert len(found) == 2
    assert {round(item[6], 2) for item in found} == {5.0, 5.5}


def test_swarm_members_are_kept_at_lower_confidence() -> None:
    detector = _bare_detector()
    probs, offsets, _, _ = _grid()
    skeleton = _index("skeleton")
    knight = _index("knight")
    probs[2 * skeleton, 10, 10] = 0.25  # above swarm threshold, below 0.4
    probs[2 * knight, 20, 5] = 0.25
    found = detector._feet(probs, offsets)
    assert [item[0] for item in found] == [2 * skeleton]
    assert UnitDetector.SWARM_OFFSET_CONF < 0.25 < UnitDetector.OFFSET_CONF


def test_two_troops_half_a_tile_apart_still_merge() -> None:
    detector = _bare_detector()
    probs, offsets, _, _ = _grid()
    knight = _index("knight")
    channel = 2 * knight
    probs[channel, 10, 10] = 0.9
    probs[channel, 10, 11] = 0.8
    found = detector._feet(probs, offsets)
    assert len(found) == 1


def test_swarm_members_further_apart_are_all_kept() -> None:
    detector = _bare_detector()
    probs, offsets, _, _ = _grid()
    bat = _index("bat")
    channel = 2 * bat + 1  # enemy bats
    for col in (4, 5, 6, 7):  # 0.5-tile spacing, four bats in a row
        probs[channel, 12, col] = 0.7
    found = detector._feet(probs, offsets)
    assert len(found) == 4

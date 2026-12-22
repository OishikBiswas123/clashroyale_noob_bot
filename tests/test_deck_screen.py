"""Reading the user's 8-card deck from a deck-screen screenshot."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from clashroyale_noob_bot.detectors.deck_screen import (
    DeckReadError,
    DeckScreenReader,
    find_card_boxes,
)
from clashroyale_noob_bot.game.cards import Card, Cards
from clashroyale_noob_bot.utils.image import load, resize

if TYPE_CHECKING:
    from collections.abc import Sequence

ART_DIR = Path(__file__).parent / "data" / "cards"
ARTS = [
    "archers",
    "cannon",
    "goblin_barrel",
    "knight",
    "minipekka",
    "musketeer",
    "witch",
    "archers",  # only 7 distinct real arts ship in tests
]
# Every card is a real card; the matcher is the one stubbed in these tests.
EIGHT = [
    Cards.ARCHERS,
    Cards.CANNON,
    Cards.GOBLIN_BARREL,
    Cards.KNIGHT,
    Cards.MINIPEKKA,
    Cards.MUSKETEER,
    Cards.WITCH,
    Cards.BABY_DRAGON,
]


def _deck_image(arts: list[str], *, cols: int = 4) -> np.ndarray:
    """A 368x652 screen with card faces pasted in a 4 x 2 grid."""
    image = np.full((652, 368, 3), (24, 44, 96), np.uint8)
    width, height = 72, 90
    for index, name in enumerate(arts):
        col = index % cols
        row = index // cols
        left, top = 16 + col * 84, 150 + row * 140
        art = resize(load(str(ART_DIR / f"{name}.jpg")), (width, height))
        image[top : top + height, left : left + width] = art
    return image


def test_finds_the_eight_cards_on_a_deck_screen() -> None:
    image = _deck_image(ARTS)
    boxes = find_card_boxes(image)
    assert len(boxes) == 8
    # Row by row, left to right.
    tops = [box[1] for box in boxes]
    assert tops[:4] == sorted(tops[:4])
    assert tops[4:] == sorted(tops[4:])


def test_reads_eight_cards_with_the_matcher() -> None:
    image = _deck_image(ARTS)
    seen: list[int] = []

    def matcher(
        crops: Sequence[np.ndarray],
    ) -> list[tuple[Card, float, float, str | None]]:
        seen.append(len(crops))
        return [(card, 0.92, 0.10, None) for card in EIGHT]

    result = DeckScreenReader(matcher=matcher).read(image)
    assert seen == [8]
    assert result.cards == tuple(EIGHT)
    assert result.source == "cv"
    assert result.confidence == pytest.approx(0.92)
    assert "8 cards" in result.note


def test_more_boxes_than_eight_selects_the_4x2_deck_grid() -> None:
    # A collection screen: deck grid at top, extra cards below.
    image = _deck_image(ARTS)
    extra = np.full((652, 368, 3), (24, 44, 96), np.uint8)
    extra[:] = image
    # Paste one more card face below the grid, away from the 4 x 2 block.
    art = resize(load(str(ART_DIR / "knight.jpg")), (60, 75))
    extra[560:635, 20:80] = art
    boxes = find_card_boxes(extra)
    assert len(boxes) >= 8
    captured: list[list[tuple[int, int, int, int]]] = []

    def matcher(
        crops: Sequence[np.ndarray],
    ) -> list[tuple[Card, float, float, str | None]]:
        captured.append(list(crops))
        return [(card, 0.9, 0.1, None) for card in EIGHT]

    result = DeckScreenReader(matcher=matcher).read(extra)
    assert len(captured[0]) == 8
    assert result.cards == tuple(EIGHT)


def test_fewer_than_eight_cards_fails_with_a_plain_reason() -> None:
    image = _deck_image(ARTS[:7])
    # The matcher stub returns no matches, so no slot is recognized.
    # We get a clear error about not being able to read any card faces.
    with pytest.raises(DeckReadError, match="Could not read any"):
        DeckScreenReader(matcher=lambda crops: []).read(image)


def test_duplicate_cards_are_rejected() -> None:
    image = _deck_image(["archers", "cannon", "knight", "witch"] * 2)
    duplicate = [
        Cards.ARCHERS,
        Cards.CANNON,
        Cards.KNIGHT,
        Cards.WITCH,
        Cards.ARCHERS,
        Cards.CANNON,
        Cards.KNIGHT,
        Cards.WITCH,
    ]
    result = DeckScreenReader(
        matcher=lambda crops: [(card, 0.9, 0.1, None) for card in duplicate]
    ).read(image)
    # Duplicates are resolved: keep the higher-confidence one, mark the other
    # as unrecognized. 4 of 8 are recognized.
    assert result.recognized == (0, 1, 2, 3)
    assert result.cards[0] == Cards.ARCHERS
    assert result.cards[1] == Cards.CANNON
    assert result.cards[2] == Cards.KNIGHT
    assert result.cards[3] == Cards.WITCH
    assert result.cards[4] is None
    assert result.cards[5] is None
    assert result.cards[6] is None
    assert result.cards[7] is None
    assert "4 of 8" in result.note


def test_a_weak_match_is_rejected() -> None:
    image = _deck_image(ARTS)
    results = [(card, 0.9, 0.1, None) for card in EIGHT]
    results[3] = (Cards.KNIGHT, 0.2, 0.01, None)
    result = DeckScreenReader(matcher=lambda crops: results).read(image)
    # Weak match is marked unrecognized, the other 7 are kept.
    assert result.recognized == (0, 1, 2, 4, 5, 6, 7)
    assert result.cards[3] is None
    assert "7 of 8" in result.note


def test_vlm_path_is_used_when_it_returns_a_valid_deck() -> None:
    image = _deck_image(ARTS)
    names = [
        "archers",
        "cannon",
        "goblin_barrel",
        "knight",
        "minipekka",
        "musketeer",
        "witch",
        "baby_dragon",
    ]
    result = DeckScreenReader(
        vlm=lambda screenshot: names,
        matcher=lambda crops: (_ for _ in ()).throw(
            AssertionError("CV should not run")
        ),
    ).read(image)
    assert result.source == "vlm"
    assert result.cards == tuple(EIGHT)
    assert result.confidence == 0.9


def test_vlm_invalid_answer_falls_back_to_cv() -> None:
    image = _deck_image(ARTS)
    result = DeckScreenReader(
        vlm=lambda screenshot: ["archers"] * 8,
        matcher=lambda crops: [(card, 0.9, 0.1, None) for card in EIGHT],
    ).read(image)
    assert result.source == "cv"
    assert "Vision model unavailable" in result.note


def test_vlm_only_and_bad_screen_fails_clearly() -> None:
    blank = np.full((652, 368, 3), 30, np.uint8)
    with pytest.raises(DeckReadError, match="Found 0 card faces"):
        DeckScreenReader(vlm=lambda screenshot: None).read(blank)


def test_real_arts_match_their_cards_in_a_deck_grid() -> None:
    # Real embedder against the shipped real art: 7 distinct cards + one
    # duplicate art.  Duplicate is resolved: one kept, the other marked
    # unrecognized.
    image = _deck_image(ARTS)
    result = DeckScreenReader().read(image)
    assert len(result.recognized) == 7
    assert sum(1 for c in result.cards if c is not None) == 7
    assert sum(1 for c in result.cards if c is None) == 1

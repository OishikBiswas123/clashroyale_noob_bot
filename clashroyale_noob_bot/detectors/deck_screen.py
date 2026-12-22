"""Read the user's eight deck cards from a Clash Royale deck screen.

The user opens the deck screen with all eight cards visible and clicks
``Copy Deck``. The bot takes one fresh screenshot and reads the cards from
it, so the deck never has to be typed in by hand.

Two readers, best first:

* the slow VLM (``vision`` package) when it is configured and healthy: it
  names the eight cards in the screenshot, validated against the game's
  cards here;
* the local CV reader: find the rectangular card faces on the screen, embed
  each with the same card embedder the battle hand uses, and match it
  against every card art in the game (open-set).

Either way the result must be exactly eight distinct, known cards. Anything
else raises :class:`DeckReadError` with a plain-English reason, and the old
deck is kept.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from clashroyale_noob_bot.detectors.card_detector import match_card_crops
from clashroyale_noob_bot.game import game_data
from clashroyale_noob_bot.game.cards import DECK_SIZE, Card, Cards
from clashroyale_noob_bot.utils.image import crop

# A VLM reader: screenshot -> card names (or None when unavailable).
type VisionReader = Callable[[np.ndarray], Sequence[str] | None]
# The CV matcher: card-face crops -> (card, similarity, margin) per crop.
type CardMatcher = Callable[
    [Sequence[np.ndarray]], list[tuple[Card | None, float, float]]
]


class DeckReadError(Exception):
    """The screenshot couldn't be read as a deck of eight cards."""


@dataclass(frozen=True)
class DeckReadResult:
    cards: tuple[Card, ...]
    source: str
    confidence: float
    note: str


def _resolve_card(name: str) -> Card | None:
    """A card from a name the VLM wrote: its id, its game name or its
    display name, ignoring case and spaces."""
    wanted = name.strip().lower().replace(" ", "_").replace("-", "_")
    if not wanted:
        return None
    for card in Cards.all():
        if card.name == wanted:
            return card
    for card_name in game_data.card_names():
        if card_name.lower().replace(" ", "_") == wanted:
            try:
                return Cards.by_name(card_name)
            except KeyError:
                continue
    try:
        stats = game_data.card_stats(wanted, level=None)
    except Exception:
        return None
    game_name = stats.get("game_name") if isinstance(stats, dict) else None
    if isinstance(game_name, str):
        key = game_name.lower().replace(" ", "_")
        try:
            return Cards.by_name(key)
        except KeyError:
            return None
    return None


def _validate_names(names: Sequence[str]) -> list[Card]:
    cards: list[Card] = []
    for name in names:
        card = _resolve_card(str(name))
        if card is None:
            raise DeckReadError(f"Unknown card name from the VLM: {name!r}.")
        cards.append(card)
    if len(cards) != DECK_SIZE:
        raise DeckReadError(
            f"The VLM named {len(cards)} cards, not {DECK_SIZE}."
        )
    if len({card.name for card in cards}) != DECK_SIZE:
        raise DeckReadError("The VLM named the same card twice.")
    return cards


def _box_score(
    contour: np.ndarray, width: int, height: int
) -> tuple[tuple[int, int, int, int], float] | None:
    """A contour as a card-face box (left, top, right, bottom), with a score
    from how well its shape matches a card face on the battle hand (about
    0.80 wide as tall), or None if it isn't card-shaped."""
    x, y, w, h = cv2.boundingRect(contour)
    if w < width * 0.10 or w > width * 0.30:
        return None
    if h < height * 0.09 or h > height * 0.30:
        return None
    aspect = w / h
    # The battle-hand card face is 61 x 76 px (0.803); allow squarer arts.
    if not 0.66 <= aspect <= 0.92:
        return None
    area_ratio = (w * h) / float(width * height)
    if not 0.008 <= area_ratio <= 0.06:
        return None
    # Penalise deviation from the typical card-face aspect ratio.
    score = 1.0 - abs(aspect - 0.80)
    return (x, y, x + w, y + h), score


def find_card_boxes(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """The card faces visible on the screen, ordered top-to-bottom then
    left-to-right. Cards are found as bright, rectangular, card-shaped
    regions with strong edges, which is how Clash Royale draws them on the
    deck and collection screens."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 40, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates: list[tuple[tuple[int, int, int, int], float]] = []
    for contour in contours:
        found = _box_score(contour, width, height)
        if found is not None:
            candidates.append(found)
    # A card's frame can be detected twice (inner art and outer frame):
    # keep the biggest box of any overlapping pair.
    candidates.sort(
        key=lambda item: -(item[0][2] - item[0][0]) * (item[0][3] - item[0][1])
    )
    kept: list[tuple[tuple[int, int, int, int], float]] = []
    for box, score in candidates:
        left, top, right, bottom = box
        duplicate = False
        for other, _ in kept:
            o_left, o_top, o_right, o_bottom = other
            ix = max(0, min(right, o_right) - max(left, o_left))
            iy = max(0, min(bottom, o_bottom) - max(top, o_top))
            if ix * iy > 0.45 * min(
                (right - left) * (bottom - top),
                (o_right - o_left) * (o_bottom - o_top),
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append((box, score))
    boxes = [box for box, _ in kept]
    boxes.sort(key=lambda box: (box[1], box[0]))
    return boxes


def _select_deck_boxes(
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Choose the 8 boxes most likely to be the deck: a regular 4 x 2 grid
    (two rows of four aligned cards) if one is visible, else a single row of
    eight, else the topmost eight."""
    if len(boxes) <= DECK_SIZE:
        return boxes
    heights = [bottom - top for _, top, _, bottom in boxes]
    median_height = float(np.median(heights)) if heights else 1.0
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in boxes:
        for row in rows:
            if abs(row[0][1] - box[1]) <= 0.45 * median_height:
                row.append(box)
                break
        else:
            rows.append([box])
    for row in rows:
        row.sort(key=lambda item: item[0])
    rows.sort(key=lambda row: row[0][1])
    # A single row of 8 (the deck strip).
    for row in rows:
        if len(row) >= DECK_SIZE:
            return row[:DECK_SIZE]
    # Two aligned rows of 4 (the 4 x 2 deck grid).
    for first, second in itertools.pairwise(rows):
        if len(first) >= 4 and len(second) >= 4:
            aligned = min(
                abs(a[0] - b[0]) for a in first[:4] for b in second[:4]
            )
            if aligned <= 0.5 * (first[0][2] - first[0][0]):
                return [*first[:4], *second[:4]]
    # No regular grid: use the 8 highest boxes that still look card-sized.
    return boxes[:DECK_SIZE]


class DeckScreenReader:
    """Reads the eight deck cards from one deck-screen screenshot."""

    # A card face must be at least this alike to its best-matching art (they
    # are unit vectors, so this is cosine similarity) and beat the next card
    # by this margin; anything weaker is "not a card I can read".
    MIN_SIMILARITY = 0.45
    MIN_MARGIN = 0.015

    def __init__(
        self,
        vlm: VisionReader | None = None,
        matcher: CardMatcher | None = None,
    ) -> None:
        self.vlm = vlm
        self.matcher: CardMatcher = matcher or match_card_crops

    def read(self, image: np.ndarray) -> DeckReadResult:
        image = np.ascontiguousarray(image)
        if self.vlm is not None:
            names = None
            try:
                names = self.vlm(image)
            except Exception as error:  # VLM is best-effort; CV next
                names = None
                vlm_error = str(error)
            else:
                vlm_error = "the VLM returned no card list"
            if names:
                try:
                    cards = _validate_names(names)
                except DeckReadError as error:
                    vlm_error = str(error)
                else:
                    return DeckReadResult(
                        cards=tuple(cards),
                        source="vlm",
                        confidence=0.9,
                        note=(
                            f"Read {DECK_SIZE} cards from the deck screen "
                            "with the vision model."
                        ),
                    )
            # Fall through to the local reader, keeping the VLM's reason.
        else:
            vlm_error = ""

        boxes = find_card_boxes(image)
        if len(boxes) < DECK_SIZE:
            raise DeckReadError(
                f"Found {len(boxes)} card faces on the screen, need "
                f"{DECK_SIZE}. Open the deck screen so all {DECK_SIZE} "
                "cards are visible, then try Copy Deck again."
            )
        chosen = _select_deck_boxes(boxes)
        crops = [crop(image, box) for box in chosen]
        try:
            matches = self.matcher(crops)
        except Exception as error:
            raise DeckReadError(
                f"Could not match the cards on screen: {error}"
            ) from error
        if len(matches) != len(chosen):
            raise DeckReadError("Card matcher returned the wrong count.")
        cards: list[Card] = []
        confidence = 1.0
        weak: list[int] = []
        for index, (card, similarity, margin) in enumerate(matches):
            confidence = min(confidence, float(similarity))
            if (
                card is None
                or similarity < self.MIN_SIMILARITY
                or margin < self.MIN_MARGIN
            ):
                weak.append(index)
            else:
                cards.append(card)
        if weak:
            raise DeckReadError(
                f"Could not read {len(weak)} of the card faces on screen "
                "(not a deck screen, or a card is obscured)."
            )
        names = [card.name for card in cards]
        if len(set(names)) != DECK_SIZE:
            duplicates = sorted(
                {name for name in names if names.count(name) > 1}
            )
            raise DeckReadError(
                "The screen shows the same card more than once ("
                + ", ".join(duplicates)
                + "), so it doesn't look like an 8-card deck."
            )
        note = f"Read {DECK_SIZE} cards from the deck screen."
        if self.vlm is not None and vlm_error:
            note += f" (Vision model unavailable: {vlm_error})"
        return DeckReadResult(
            cards=tuple(cards),
            source="cv",
            confidence=max(0.0, min(1.0, confidence)),
            note=note,
        )

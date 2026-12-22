"""Read the user's eight deck cards from a Clash Royale deck screen.

The user opens the deck screen with all eight cards visible and clicks
``Copy Deck``. The bot takes one fresh screenshot and reads the cards from
it, so the deck never has to be typed in by hand.

Two readers, best first:

* the slow VLM (``vision`` package) when it is configured and healthy: it
  names the eight cards in the screenshot, validated against the game's
  cards here;
* the local CV reader: find the eight card positions on the deck screen,
  extract each card's artwork (trimming level banners, borders and hero
  frames), embed each with the card embedder, and match it against every
  card art in the game (open-set).

Each deck slot is classified independently at a fixed index (0-7).  A
failed recognition in slot 3 never moves slot 4 into slot 3 -- the slot
stays ``None`` and the other seven positions are preserved.

Either way the result must be exactly eight positions (some may be
``None``).  Anything else raises :class:`DeckReadError` with a
plain-English reason, and the old deck is kept.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from loguru import logger

from clashroyale_noob_bot.constants.paths import DATA_DIR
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

# How many top candidates to record per slot for diagnostic output.
_TOP_CANDIDATES = 5


class DeckReadError(Exception):
    """The screenshot couldn't be read as a deck of eight cards."""


@dataclass(frozen=True)
class DeckReadResult:
    # One entry per deck slot (8).  ``None`` means that slot couldn't be
    # read confidently (weak match, or a duplicate of another slot).  The
    # caller decides what to do with unrecognized slots.
    cards: tuple[Card | None, ...]
    source: str
    confidence: float
    note: str
    # Indices of slots that were recognized, so the caller can merge only
    # those into the deck and leave the rest untouched.
    recognized: tuple[int, ...] = ()
    # Per-slot diagnostic info: list of (slot_index, card_name_or_None,
    # similarity, margin, top_candidates) for each slot.
    diagnostics: tuple[tuple[int, str | None, float, float, tuple[str, ...]], ...] = (
    )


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


# ---- Relaxed thresholds for deck-screen cards -------------------------------
# Deck screen cards differ from battle hand cards: they are often larger,
# squarer (level banners / evo frames change the contour), and they frequently
# touch each other in a horizontal strip.  These ranges are wide enough to
# catch real deck-screen card faces while still rejecting obvious junk.
_MIN_CARD_WIDTH_FRAC = 0.05   # card must be at least  5% of screen width
_MAX_CARD_WIDTH_FRAC = 0.55   # card must be at most  55% of screen width
_MIN_CARD_HEIGHT_FRAC = 0.06  # card must be at least  6% of screen height
_MAX_CARD_HEIGHT_FRAC = 0.45  # card must be at most  45% of screen height
_MIN_CARD_ASPECT = 0.50       # squarer than battle-hand cards (0.803)
_MAX_CARD_ASPECT = 1.35       # wider than battle-hand cards (evo frames)
_MIN_CARD_AREA_FRAC = 0.003   # tiny slivers are not cards
_MAX_CARD_AREA_FRAC = 0.18    # huge blobs are not cards

# When a merged contour is split, try these card aspect ratios.  Deck-screen
# cards can be squarer than battle-hand cards because level banners and evo
# frames add height without adding width.
_SPLIT_ASPECTS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20)


def _box_dims_pass(w: int, h: int, width: int, height: int) -> bool:
    """Check if a box of given dimensions could be a card face."""
    if w < width * _MIN_CARD_WIDTH_FRAC or w > width * _MAX_CARD_WIDTH_FRAC:
        return False
    if h < height * _MIN_CARD_HEIGHT_FRAC or h > height * _MAX_CARD_HEIGHT_FRAC:
        return False
    if h == 0:
        return False
    aspect = w / h
    if not _MIN_CARD_ASPECT <= aspect <= _MAX_CARD_ASPECT:
        return False
    area_ratio = (w * h) / float(width * height)
    return _MIN_CARD_AREA_FRAC <= area_ratio <= _MAX_CARD_AREA_FRAC


def _box_score(
    contour: np.ndarray, width: int, height: int
) -> tuple[tuple[int, int, int, int], float] | None:
    """A contour as a card-face box (left, top, right, bottom), with a score
    from how well its shape matches a card face, or None if it isn't
    card-shaped.  Thresholds are relaxed to cover both battle hand cards and
    deck-screen cards (which are often larger, squarer, or touching)."""
    x, y, w, h = cv2.boundingRect(contour)
    if w < width * _MIN_CARD_WIDTH_FRAC or w > width * _MAX_CARD_WIDTH_FRAC:
        return None
    if h < height * _MIN_CARD_HEIGHT_FRAC or h > height * _MAX_CARD_HEIGHT_FRAC:
        return None
    aspect = w / h
    if not _MIN_CARD_ASPECT <= aspect <= _MAX_CARD_ASPECT:
        return None
    area_ratio = (w * h) / float(width * height)
    if not _MIN_CARD_AREA_FRAC <= area_ratio <= _MAX_CARD_AREA_FRAC:
        return None
    # Penalise deviation from the typical card-face aspect ratio (0.80).
    score = 1.0 - abs(aspect - 0.80)
    return (x, y, x + w, y + h), score


def _split_merged_contour(
    box: tuple[int, int, int, int], width: int, height: int
) -> list[tuple[int, int, int, int]]:
    """Split a wide contour that likely contains multiple touching cards.

    Deck-screen cards often sit in a horizontal strip with no gaps, so
    OpenCV's ``RETR_EXTERNAL`` merges them into one wide contour.  We try
    several card aspect ratios and slice counts, keeping the split that
    produces the most card-sized slices.  Card height is used as the anchor
    since it is more consistent than width when level banners / evo frames
    are present.
    """
    left, top, right, bottom = box
    box_w = right - left
    box_h = bottom - top

    # Not wide enough to be merged cards side by side.
    if box_w <= box_h * 1.30:
        return [box]

    best_slices: list[tuple[int, int, int, int]] | None = None
    best_count = 0

    for aspect in _SPLIT_ASPECTS:
        est_card_w = max(1, int(box_h * aspect))
        n_cards = max(1, round(box_w / est_card_w))
        if n_cards <= 1:
            continue
        # Clamp: never split into more cards than fit across the screen.
        n_cards = min(n_cards, max(1, width // est_card_w))
        if n_cards <= 1:
            continue

        slice_w = box_w // n_cards
        slices: list[tuple[int, int, int, int]] = []
        all_pass = True
        for i in range(n_cards):
            s_left = left + i * slice_w
            s_right = (
                left + (i + 1) * slice_w if i < n_cards - 1 else right
            )
            s_w = s_right - s_left
            if not _box_dims_pass(s_w, box_h, width, height):
                all_pass = False
                break
            slices.append((s_left, top, s_right, bottom))

        if all_pass and len(slices) > best_count:
            best_slices = slices
            best_count = len(slices)

    if best_slices:
        logger.debug(
            "Split merged contour {box} into {n} slices",
            box=box,
            n=best_count,
        )
        return best_slices

    return [box]


def _card_rows_from_brightness(
    gray: np.ndarray, width: int, height: int
) -> list[tuple[int, int]]:
    """Find horizontal bands where cards are likely, using row-wise
    brightness variance.  Card areas have more detail (art, text, borders)
    than the darker background, so they stand out in variance."""
    row_var = gray.var(axis=1)
    # Smooth the variance curve to find bands.
    kernel = np.ones(5) / 5.0
    smoothed = np.convolve(row_var, kernel, mode="same")

    # Normalize to [0, 1] for thresholding.
    v_min, v_max = float(smoothed.min()), float(smoothed.max())
    if v_max - v_min < 1e-6:
        return []
    norm = (smoothed - v_min) / (v_max - v_min)

    # Find contiguous bands above a threshold.
    threshold = 0.30
    bands: list[tuple[int, int]] = []
    in_band = False
    band_start = 0
    for y in range(height):
        if norm[y] > threshold and not in_band:
            in_band = True
            band_start = y
        elif norm[y] <= threshold and in_band:
            in_band = False
            if y - band_start > height * 0.05:  # band tall enough to be a card row
                bands.append((band_start, y))
    if in_band and height - band_start > height * 0.05:
        bands.append((band_start, height))

    return bands


def _card_cols_in_band(
    gray: np.ndarray, top: int, bottom: int, width: int
) -> list[tuple[int, int]]:
    """Find vertical card boundaries within a horizontal band by looking at
    column-wise brightness variance.  Card columns have detail; gaps between
    cards are flatter.  Returns (left, right) column pairs."""
    band = gray[top:bottom, :]
    col_var = band.var(axis=0)
    kernel = np.ones(5) / 5.0
    smoothed = np.convolve(col_var, kernel, mode="same")

    v_min, v_max = float(smoothed.min()), float(smoothed.max())
    if v_max - v_min < 1e-6:
        return []
    norm = (smoothed - v_min) / (v_max - v_min)

    threshold = 0.25
    edges: list[tuple[int, int]] = []
    in_card = False
    card_start = 0
    for x in range(width):
        if norm[x] > threshold and not in_card:
            in_card = True
            card_start = x
        elif norm[x] <= threshold and in_card:
            in_card = False
            card_w = x - card_start
            if card_w > width * 0.04:  # wide enough to be a card
                edges.append((card_start, x))
    if in_card and width - card_start > width * 0.04:
        edges.append((card_start, width))

    return edges


def _grid_fallback_boxes(
    image: np.ndarray, width: int, height: int
) -> list[tuple[int, int, int, int]]:
    """Fallback when contour detection finds fewer than 8 card boxes.

    Analyzes the image to find rows of card-like regions (by brightness
    variance), then splits each row into columns.  Returns boxes that pass
    the card-face dimension filters.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    rows = _card_rows_from_brightness(gray, width, height)

    boxes: list[tuple[int, int, int, int]] = []
    for top, bottom in rows:
        band_h = bottom - top
        if band_h < height * _MIN_CARD_HEIGHT_FRAC:
            continue
        cols = _card_cols_in_band(gray, top, bottom, width)
        for c_left, c_right in cols:
            c_w = c_right - c_left
            if _box_dims_pass(c_w, band_h, width, height):
                boxes.append((c_left, top, c_right, bottom))

    # Deduplicate overlapping boxes (same card found from multiple bands).
    boxes.sort(
        key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])
    )
    kept: list[tuple[int, int, int, int]] = []
    for box in boxes:
        left, top, right, bottom = box
        duplicate = False
        for other in kept:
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
            kept.append(box)

    kept.sort(key=lambda box: (box[1], box[0]))
    logger.debug(
        "Deck screen: grid fallback found {n} boxes", n=len(kept)
    )
    return kept


def _group_boxes_into_slots(
    boxes: list[tuple[int, int, int, int]], width: int, height: int
) -> list[tuple[int, int, int, int] | None]:
    """Group detected card boxes into 8 fixed deck slots (2 rows of 4).

    Returns a list of 8 elements: each is a (left, top, right, bottom) box
    or ``None`` if no box was detected for that slot.  Boxes are assigned
    to slots by row (top row = slots 0-3, bottom row = slots 4-7) and by
    left-to-right order within each row.  This guarantees fixed slot indices
    -- a missing box in slot 3 never shifts slot 4 into slot 3.
    """
    if not boxes:
        return [None] * DECK_SIZE

    # Sort boxes by (row, left).  Group into rows by vertical proximity.
    sorted_boxes = sorted(boxes, key=lambda b: (b[1], b[0]))

    # Estimate median box height to determine row threshold.
    heights = [b[3] - b[1] for b in sorted_boxes]
    median_h = float(np.median(heights)) if heights else float(height)

    # Cluster into rows: boxes whose top edges are within 45% of median height
    # belong to the same row.
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in sorted_boxes:
        placed = False
        for row in rows:
            if abs(row[0][1] - box[1]) <= 0.45 * median_h:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    # Sort each row left-to-right, sort rows top-to-bottom.
    for row in rows:
        row.sort(key=lambda b: b[0])
    rows.sort(key=lambda r: r[0][1])

    logger.debug(
        "Deck screen: detected {n} rows of card boxes", n=len(rows)
    )
    for ri, row in enumerate(rows):
        logger.debug(
            "  Row {ri}: {n} boxes at {boxes}",
            ri=ri,
            n=len(row),
            boxes=[(b[0], b[1], b[2], b[3]) for b in row],
        )

    # Assign boxes to fixed slots: row 0 -> slots 0-3, row 1 -> slots 4-7.
    slots: list[tuple[int, int, int, int] | None] = [None] * DECK_SIZE
    for row_idx, row in enumerate(rows[:2]):  # Only consider top 2 rows
        start_slot = row_idx * 4
        for col_idx, box in enumerate(row[:4]):  # Only consider first 4 per row
            slot_idx = start_slot + col_idx
            if slot_idx < DECK_SIZE:
                slots[slot_idx] = box

    return slots


def _find_card_boxes(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find card-face rectangles on the screen using contour detection."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 40, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    logger.debug(
        "Deck screen: {n} raw contours found", n=len(contours)
    )

    candidates: list[tuple[tuple[int, int, int, int], float]] = []
    rejected: dict[str, int] = {}
    for contour in contours:
        found = _box_score(contour, width, height)
        if found is None:
            x, y, w, h = cv2.boundingRect(contour)
            reason = _rejection_reason(x, y, w, h, width, height)
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        box, score = found
        # Split merged contours (several touching cards as one blob).
        candidates.extend(
            (slice_box, score)
            for slice_box in _split_merged_contour(box, width, height)
        )

    if rejected:
        logger.debug(
            "Deck screen: contours rejected — {reasons}",
            reasons=", ".join(
                f"{k}={v}" for k, v in sorted(rejected.items())
            ),
        )
    logger.debug(
        "Deck screen: {n} candidate card boxes after splitting",
        n=len(candidates),
    )

    # Deduplicate overlapping boxes (inner art + outer frame of same card).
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
    logger.debug(
        "Deck screen: {n} card boxes after contour dedup", n=len(boxes)
    )
    return boxes


def _rejection_reason(
    x: int, y: int, w: int, h: int, width: int, height: int
) -> str:
    """Human-readable reason why a contour was rejected as a card face."""
    checks: list[str] = []
    if w < width * _MIN_CARD_WIDTH_FRAC:
        checks.append("too_narrow")
    if w > width * _MAX_CARD_WIDTH_FRAC:
        checks.append("too_wide")
    if h < height * _MIN_CARD_HEIGHT_FRAC:
        checks.append("too_short")
    if h > height * _MAX_CARD_HEIGHT_FRAC:
        checks.append("too_tall")
    aspect = w / h if h else 0.0
    if not _MIN_CARD_ASPECT <= aspect <= _MAX_CARD_ASPECT:
        checks.append(f"bad_aspect({aspect:.2f})")
    area_ratio = (w * h) / float(width * height)
    if not _MIN_CARD_AREA_FRAC <= area_ratio <= _MAX_CARD_AREA_FRAC:
        checks.append(f"bad_area({area_ratio:.3f})")
    return ",".join(checks) if checks else "other"


def _trim_card_artwork(
    image: np.ndarray, box: tuple[int, int, int, int]
) -> np.ndarray:
    """Extract just the card artwork from a card box, trimming level banners,
    borders, elixir cost badges, and hero/golden frames.

    Clash Royale card faces on the deck screen include:
    - An outer card frame/border
    - Level banner at the bottom (showing card level)
    - Hero/golden frame for champion cards
    - Evolution frame borders

    These non-artwork elements distort the embedding match.  We crop to the
    inner artwork region by removing a margin from each edge and trimming
    the bottom level banner more aggressively.
    """
    left, top, right, bottom = box
    crop_img = crop(image, (left, top, right, bottom))
    c_h, c_w = crop_img.shape[:2]

    if c_h == 0 or c_w == 0:
        return crop_img

    # Trim outer border: remove ~8% from each side.
    margin_x = max(1, int(c_w * 0.08))
    margin_y = max(1, int(c_h * 0.08))

    # Trim bottom more aggressively to remove level banner (~15% from bottom).
    bottom_margin = max(1, int(c_h * 0.15))

    art_left = margin_x
    art_top = margin_y
    art_right = c_w - margin_x
    art_bottom = c_h - bottom_margin

    # Ensure valid box.
    if art_right <= art_left:
        art_right = c_w - 1
    if art_bottom <= art_top:
        art_bottom = c_h - 1

    return crop_img[art_top:art_bottom, art_left:art_right]


def _match_single_crop(
    crop_img: np.ndarray,
    matcher: CardMatcher,
    min_similarity: float,
    min_margin: float,
) -> tuple[Card | None, float, float, tuple[str, ...]]:
    """Match one card crop and return (card, similarity, margin, top_candidates).

    ``top_candidates`` lists the top N card names by similarity for
    diagnostic purposes.
    """
    if crop_img.size == 0:
        return None, 0.0, 0.0, ()

    matches = matcher([crop_img])
    if not matches:
        return None, 0.0, 0.0, ()

    card, similarity, margin = matches[0]

    # Build top-candidate list: recompute similarities against all arts.
    try:
        from clashroyale_noob_bot.detectors.card_detector import (
            art_embeddings,
            embed_crops,
        )

        embedded = embed_crops([crop_img])
        vectors_dict = art_embeddings()
        names = list(vectors_dict.keys())
        vectors = np.stack(list(vectors_dict.values()))

        # Cosine similarity to every art.
        sims = embedded @ vectors.T  # (1, n_arts)
        sim_row = sims[0]
        top_indices = np.argsort(sim_row)[::-1][:_TOP_CANDIDATES]
        top_candidates = tuple(
            f"{names[i]}:{sim_row[i]:.3f}" for i in top_indices
        )
    except Exception:
        top_candidates = ()

    if card is None or similarity < min_similarity or margin < min_margin:
        return None, float(similarity), float(margin), top_candidates

    return card, float(similarity), float(margin), top_candidates


class DeckScreenReader:
    """Reads the eight deck cards from one deck-screen screenshot.

    Each of the 8 deck slots (0-7, top row then bottom row) is classified
    independently.  Unrecognized slots stay ``None`` -- no shifting.
    """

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
        height, width = image.shape[:2]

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
                        recognized=tuple(range(DECK_SIZE)),
                        diagnostics=tuple(
                            (i, cards[i].name, 0.9, 0.9, ())
                            for i in range(DECK_SIZE)
                        ),
                    )
            # Fall through to the local reader, keeping the VLM's reason.
        else:
            vlm_error = ""

        # ---- Find card boxes ------------------------------------------------
        boxes = _find_card_boxes(image)
        logger.debug(
            "Deck screen: {n} card boxes detected on screenshot", n=len(boxes)
        )

        # ---- Group into 8 fixed slots ---------------------------------------
        slots = _group_boxes_into_slots(boxes, width, height)
        recognized_count = sum(1 for s in slots if s is not None)
        logger.debug(
            "Deck screen: {n} of 8 slots have card boxes", n=recognized_count
        )

        if recognized_count == 0:
            raise DeckReadError(
                "Found 0 card faces on the screen, need "
                f"{DECK_SIZE}. Open the deck screen with all {DECK_SIZE} "
                "cards visible (two rows of four), then try Copy Deck "
                "again."
            )

        # ---- Classify each slot independently -------------------------------
        cards: list[Card | None] = [None] * DECK_SIZE
        confidence = 1.0
        recognized: list[int] = []
        diagnostics_list: list[
            tuple[int, str | None, float, float, tuple[str, ...]]
        ] = []

        # Collect all crops first, then batch-match for efficiency.
        slot_crops: list[np.ndarray] = []
        slot_indices: list[int] = []
        for slot_idx, box in enumerate(slots):
            if box is None:
                diagnostics_list.append(
                    (slot_idx, None, 0.0, 0.0, ())
                )
                continue
            _left, _top, _right, _bottom = box
            # Trim artwork before matching.
            trimmed = _trim_card_artwork(image, box)
            slot_crops.append(trimmed)
            slot_indices.append(slot_idx)

        if slot_crops:
            try:
                batch_matches = self.matcher(slot_crops)
            except Exception as error:
                raise DeckReadError(
                    f"Could not match the cards on screen: {error}"
                ) from error
            # A matcher should return one result per crop, but some test
            # stubs may return fewer.  Pad with no-match entries.
            if len(batch_matches) < len(slot_crops):
                batch_matches = list(batch_matches) + [
                    (None, 0.0, 0.0, None)
                ] * (len(slot_crops) - len(batch_matches))

            for batch_idx, slot_idx in enumerate(slot_indices):
                card, similarity, margin, _art_name = batch_matches[batch_idx]
                top_candidates: tuple[str, ...] = ()

                # Get top-5 candidates for diagnostics.
                try:
                    from clashroyale_noob_bot.detectors.card_detector import (
                        art_embeddings,
                        embed_crops,
                    )

                    trimmed = slot_crops[batch_idx]
                    embedded = embed_crops([trimmed])
                    vectors_dict = art_embeddings()
                    names = list(vectors_dict.keys())
                    vectors = np.stack(list(vectors_dict.values()))
                    sims = embedded @ vectors.T
                    sim_row = sims[0]
                    top_indices = np.argsort(sim_row)[::-1][:_TOP_CANDIDATES]
                    top_candidates = tuple(
                        f"{names[i]}:{sim_row[i]:.3f}"
                        for i in top_indices
                    )
                except Exception:
                    pass

                diagnostics_list.append(
                    (
                        slot_idx,
                        card.name if card else None,
                        float(similarity),
                        float(margin),
                        top_candidates,
                    )
                )

                if (
                    card is None
                    or similarity < self.MIN_SIMILARITY
                    or margin < self.MIN_MARGIN
                ):
                    logger.debug(
                        "Deck screen: slot {slot} weak match "
                        "(card={card}, sim={sim:.3f}, margin={margin:.3f})",
                        slot=slot_idx,
                        card=card.name if card else None,
                        sim=similarity,
                        margin=margin,
                    )
                    continue

                cards[slot_idx] = card
                confidence = min(confidence, float(similarity))
                recognized.append(slot_idx)
                logger.debug(
                    "Deck screen: slot {slot} = {card} "
                    "(sim={sim:.3f}, margin={margin:.3f})",
                    slot=slot_idx,
                    card=card.name,
                    sim=similarity,
                    margin=margin,
                )

        # ---- Resolve duplicates ---------------------------------------------
        # Clash Royale decks can't contain the same card twice.  When two
        # slots match the same card, keep the higher-confidence one and mark
        # the other as unrecognized (None).
        best_for_card: dict[str, tuple[int, float]] = {}
        for slot_idx in list(recognized):
            card = cards[slot_idx]
            if card is None:
                continue
            key = card.name
            # Find the similarity for this slot.
            slot_sim = next(
                (d[2] for d in diagnostics_list if d[0] == slot_idx), 0.0
            )
            if key in best_for_card:
                prev_idx, prev_sim = best_for_card[key]
                if slot_sim > prev_sim:
                    cards[prev_idx] = None
                    recognized.remove(prev_idx)
                    best_for_card[key] = (slot_idx, slot_sim)
                else:
                    cards[slot_idx] = None
                    recognized.remove(slot_idx)
            else:
                best_for_card[key] = (slot_idx, slot_sim)

        # Sort diagnostics by slot index for stable output.
        diagnostics_list.sort(key=lambda d: d[0])

        if not recognized:
            raise DeckReadError(
                "Could not read any of the card faces on screen "
                "(not a deck screen, or cards are obscured)."
            )

        recognized_count = len(recognized)
        weak_count = DECK_SIZE - recognized_count
        if weak_count:
            note = (
                f"Read {recognized_count} of {DECK_SIZE} card faces "
                f"({weak_count} unrecognized)."
            )
        else:
            note = f"Read {DECK_SIZE} cards from the deck screen."
        if self.vlm is not None and vlm_error:
            note += f" (Vision model unavailable: {vlm_error})"

        # ---- Save diagnostic crops for debugging ----------------------------
        _save_debug_crops(image, slots, cards, diagnostics_list)

        return DeckReadResult(
            cards=tuple(cards),
            source="cv",
            confidence=max(0.0, min(1.0, confidence)),
            note=note,
            recognized=tuple(recognized),
            diagnostics=tuple(diagnostics_list),
        )


def _save_debug_crops(
    image: np.ndarray,
    slots: list[tuple[int, int, int, int] | None],
    cards: list[Card | None],
    diagnostics: list[
        tuple[int, str | None, float, float, tuple[str, ...]]
    ],
) -> None:
    """Save diagnostic images for each Copy Deck attempt.

    Writes to debug/deck_copy/ with:
    - annotated screenshot with slot boxes drawn
    - individual crop per slot
    - a diagnostics text file with per-slot results
    """
    try:
        debug_dir = os.path.join(DATA_DIR, "debug", "deck_copy")
        os.makedirs(debug_dir, exist_ok=True)

        from datetime import datetime

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(debug_dir, ts)
        os.makedirs(run_dir, exist_ok=True)

        # Save annotated screenshot.
        annotated = image.copy()
        for slot_idx, box in enumerate(slots):
            if box is None:
                continue
            left, top, right, bottom = box
            card = cards[slot_idx]
            label = card.name if card else "?"
            color = (0, 255, 0) if card else (0, 0, 255)
            cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
            cv2.putText(
                annotated,
                f"{slot_idx}:{label}",
                (left, top - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )
        cv2.imwrite(
            os.path.join(run_dir, "annotated.png"),
            cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR),
        )

        # Save individual crops.
        for slot_idx, box in enumerate(slots):
            if box is None:
                continue
            left, top, right, bottom = box
            trimmed = _trim_card_artwork(image, box)
            card = cards[slot_idx]
            label = card.name if card else "unknown"
            cv2.imwrite(
                os.path.join(run_dir, f"slot_{slot_idx}_{label}.png"),
                cv2.cvtColor(trimmed, cv2.COLOR_RGB2BGR),
            )

        # Save diagnostics text.
        with open(os.path.join(run_dir, "diagnostics.txt"), "w") as f:
            f.write("Deck Copy Diagnostic Report\n")
            f.write("=" * 40 + "\n\n")
            for slot_idx, card_name, sim, margin, top_cands in diagnostics:
                f.write(f"Slot {slot_idx}: {card_name or 'UNKNOWN'}\n")
                f.write(f"  Similarity: {sim:.4f}\n")
                f.write(f"  Margin: {margin:.4f}\n")
                if top_cands:
                    f.write(f"  Top candidates: {', '.join(top_cands)}\n")
                f.write("\n")

        logger.debug(
            "Deck screen: debug crops saved to {run_dir}", run_dir=run_dir
        )
    except Exception as error:
        logger.debug(
            "Deck screen: could not save debug crops: {error}",
            error=error,
        )


def find_card_boxes(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Public wrapper around :func:`_find_card_boxes` for backward
    compatibility with existing tests and callers."""
    return _find_card_boxes(image)


def _select_deck_boxes(
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Choose the 8 boxes most likely to be the deck: a regular 4 x 2 grid
    (two rows of four aligned cards) if one is visible, else a single row of
    eight, else the topmost eight.

    Deprecated: kept for backward compatibility.  New code uses
    ``_group_boxes_into_slots`` instead.
    """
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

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
from loguru import logger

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
    # One entry per deck slot (8).  ``None`` means that slot couldn't be
    # read confidently (weak match, or a duplicate of another slot).  The
    # caller decides what to do with unrecognized slots.
    cards: tuple[Card | None, ...]
    source: str
    confidence: float
    note: str
    # Indices of slots that were recognized, so the caller can merge only
    # those into the deck and leave the rest untouched.
    recognized: tuple[int, ...]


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
) -> list[int]:
    """Find vertical card boundaries within a horizontal band by looking at
    column-wise brightness variance.  Card columns have detail; gaps between
    cards are flatter."""
    band = gray[top:bottom, :]
    col_var = band.var(axis=0)
    kernel = np.ones(5) / 5.0
    smoothed = np.convolve(col_var, kernel, mode="same")

    v_min, v_max = float(smoothed.min()), float(smoothed.max())
    if v_max - v_min < 1e-6:
        return []
    norm = (smoothed - v_min) / (v_max - v_min)

    threshold = 0.25
    edges: list[int] = []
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


def find_card_boxes(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """The card faces visible on the screen, ordered top-to-bottom then
    left-to-right. Cards are found as bright, rectangular, card-shaped
    regions with strong edges, which is how Clash Royale draws them on the
    deck and collection screens.

    Deck-screen cards often touch each other in a horizontal strip, so a
    single OpenCV contour may cover several cards side by side.  Such merged
    contours are split vertically into individual card-width boxes before
    deduplication.

    If contour detection finds fewer than eight boxes (common on real deck
    screens where cards touch and have level banners), a brightness-variance
    grid fallback is used to locate card rows and columns.
    """
    height, width = image.shape[:2]

    # ---- Primary: contour-based detection -----------------------------------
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

    # ---- Fallback: brightness-variance grid when contours fail -------------
    if len(boxes) < DECK_SIZE:
        logger.debug(
            "Deck screen: only {n} contour boxes, trying grid fallback",
            n=len(boxes),
        )
        fallback = _grid_fallback_boxes(image, width, height)
        if len(fallback) >= len(boxes):
            boxes = fallback
        logger.debug(
            "Deck screen: {n} card boxes after fallback", n=len(boxes)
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
                        recognized=tuple(range(DECK_SIZE)),
                    )
            # Fall through to the local reader, keeping the VLM's reason.
        else:
            vlm_error = ""

        boxes = find_card_boxes(image)
        logger.debug(
            "Deck screen: {n} card boxes detected on screenshot", n=len(boxes)
        )
        if len(boxes) < DECK_SIZE:
            raise DeckReadError(
                f"Found {len(boxes)} card faces on the screen, need "
                f"{DECK_SIZE}. Open the deck screen so all {DECK_SIZE} "
                "cards are visible (two rows of four), then try Copy Deck "
                "again."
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
        cards: list[Card | None] = [None] * DECK_SIZE
        confidence = 1.0
        recognized: list[int] = []
        weak: list[int] = []
        # Resolve duplicates: since a Clash Royale deck can't contain the
        # same card twice, when two slots match the same card keep the
        # higher-confidence one and mark the other as unrecognized.
        best_for_card: dict[str, tuple[int, float]] = {}
        for index, (card, similarity, margin) in enumerate(matches):
            if card is None or similarity < self.MIN_SIMILARITY or margin < self.MIN_MARGIN:
                weak.append(index)
                continue
            key = card.name
            if key in best_for_card:
                prev_index, prev_sim = best_for_card[key]
                if similarity > prev_sim:
                    # Current match is better: replace previous, mark previous as weak.
                    cards[prev_index] = None
                    weak.append(prev_index)
                    best_for_card[key] = (index, similarity)
                    cards[index] = card
                    confidence = min(confidence, float(similarity))
                    recognized.append(index)
                else:
                    # Previous match is better: mark current as weak.
                    weak.append(index)
            else:
                best_for_card[key] = (index, similarity)
                cards[index] = card
                confidence = min(confidence, float(similarity))
                recognized.append(index)
        if weak:
            note = (
                f"Read {len(recognized)} of {DECK_SIZE} card faces "
                f"({len(weak)} unrecognized)."
            )
        else:
            note = f"Read {DECK_SIZE} cards from the deck screen."
        if self.vlm is not None and vlm_error:
            note += f" (Vision model unavailable: {vlm_error})"
        if not recognized:
            raise DeckReadError(
                "Could not read any of the card faces on screen "
                "(not a deck screen, or cards are obscured)."
            )
        return DeckReadResult(
            cards=tuple(cards),
            source="cv",
            confidence=max(0.0, min(1.0, confidence)),
            note=note,
            recognized=tuple(recognized),
        )

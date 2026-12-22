"""Read the next card and the four cards in hand.

A small CNN (models/card_embedder.xml) turns each card position into a
vector, trained so a position's vector lies close to its card art's,
whether the card is drawn in colour, greyed out with the elixir wedge, raised
or as the small next card. Every card art's vector ships in
models/card_embeddings.npz, so the art itself doesn't, and a card the game
adds later needs only its art's vector, not a new model (see the research project's
cards/).

Matching is open-set: a hand position is matched against the art of every
card in the game (and its evolution), not only the cards of the configured
deck, so the bot reads the hand correctly even when bot.deck is stale or the
user switched decks.
"""

import os
from collections.abc import Sequence
from functools import cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from clashroyale_noob_bot.constants.paths import MODELS_DIR
from clashroyale_noob_bot.constants.screenshot import CARD_BOXES
from clashroyale_noob_bot.detectors import openvino_model
from clashroyale_noob_bot.game.cards import Card, Cards
from clashroyale_noob_bot.utils.error_handling import WikifiedError
from clashroyale_noob_bot.utils.image import crop, resize

MODEL_PATH = os.path.join(MODELS_DIR, "card_embedder.xml")
EMBEDDINGS_PATH = os.path.join(MODELS_DIR, "card_embeddings.npz")
# The art name of an empty hand slot, read as None.
EMPTY_ART = "blank"


@cache
def art_embeddings(path: str = EMBEDDINGS_PATH) -> dict[str, np.ndarray]:
    """Every card art's vector, by art name: ``<card>`` and, for an
    evolution, ``<card>_ev1``."""
    with np.load(path) as data:
        return dict(zip(data["names"].tolist(), data["vectors"], strict=True))


def _art_card(art: str) -> Card | None:
    """The card an art belongs to, or None for the blank slot and for arts
    that aren't playable cards (event and special arts)."""
    base = art[:-4] if art.endswith("_ev1") else art
    try:
        return Cards.by_name(base)
    except KeyError:
        return None


@cache
def all_card_art(
    path: str = EMBEDDINGS_PATH,
) -> tuple[tuple[Card, ...], np.ndarray, np.ndarray]:
    """Every playable card and the art vectors of all of them:
    (cards, vectors, owners), where vectors[i] is the art of cards[owners[i]]
    (owners[i] == -1 is the blank slot)."""
    vectors = art_embeddings(path)
    cards = tuple(Cards.all())
    index = {card.name: i for i, card in enumerate(cards)}
    arts: list[np.ndarray] = []
    owners: list[int] = []
    for name, vector in vectors.items():
        if name == EMPTY_ART:
            continue
        card = _art_card(name)
        if card is None:
            continue
        arts.append(vector)
        owners.append(index[card.name])
    if EMPTY_ART not in vectors:
        raise WikifiedError("005", f"No card embedding for {EMPTY_ART}.")
    arts.append(vectors[EMPTY_ART])
    owners.append(-1)
    return cards, np.stack(arts), np.array(owners, dtype=np.int64)


@cache
def _shared_embedder(model_path: str = MODEL_PATH) -> openvino_model.OpenVINOModel:
    return openvino_model.load(model_path)


def embed_crops(
    crops: Sequence[np.ndarray], model_path: str = MODEL_PATH
) -> np.ndarray:
    """(positions, dim) unit-vector embeddings of card face crops."""
    model = _shared_embedder(model_path)
    height, width = model.input_size
    batch = np.stack([resize(c, (width, height)) for c in crops])
    return model(batch)


def match_card_crops(
    crops: Sequence[np.ndarray],
    *,
    embeddings_path: str = EMBEDDINGS_PATH,
    model_path: str = MODEL_PATH,
) -> list[tuple[Card | None, float, float]]:
    """Best card for each card-face crop, independently: (card, similarity,
    margin over the best other card). None means the blank/empty slot. Used
    by the deck-screen reader, where the same card may be drawn more than
    once in a row (a card and its evolution) and positions must match on
    their own evidence, not as a permutation."""
    if not crops:
        return []
    cards, vectors, owners = all_card_art(embeddings_path)
    n_cards = len(cards)
    embedded = embed_crops(crops, model_path)
    # Cosine similarity (embeddings are unit vectors) to every art, then the
    # best art per card and for the blank slot (owner -1).
    art_sim = embedded @ vectors.T
    sims = np.full((len(crops), n_cards + 1), -np.inf)
    for art, owner in enumerate(owners):
        column = n_cards if owner < 0 else int(owner)
        sims[:, column] = np.maximum(sims[:, column], art_sim[:, art])
    results: list[tuple[Card | None, float, float]] = []
    for row in sims:
        order = np.argsort(row)[::-1]
        best = int(order[0])
        best_sim = float(row[best])
        other = float(row[order[1]]) if len(order) > 1 else -1.0
        card = None if best == n_cards else cards[best]
        results.append((card, best_sim, best_sim - other))
    return results


class CardDetector:
    """Reads the next card and the four cards in hand, and which of those
    can be played.

    Each position is matched to the card whose art's vector is most alike
    (by cosine similarity), every position holding a different card. The
    match is open-set over every card in the game, so a stale configured
    deck can't make the bot misread its hand. An empty slot reads as None.
    The detector also remembers what it saw: a card stays in its position
    until it's played, and the card that replaces it is the one that was
    next. Call ``reset`` between battles.
    """

    # The next card plus the four in hand.
    HAND_SIZE = 5
    # How much a position prefers the card it held last frame, or the card
    # that was next, in cosine distance. On battle frames the right card is
    # typically 0.5 more alike than the best wrong one, and at least 0.14 in
    # 95% of positions, so this settles close calls while clear evidence of
    # another card still wins.
    MEMORY_BONUS = 0.1

    def __init__(
        self,
        cards: Sequence[Card],
        grey_std_threshold: int = 5,
        model_path: str = MODEL_PATH,
        embeddings_path: str = EMBEDDINGS_PATH,
    ) -> None:
        # Kept for callers that list the deck's cards (and for the rule that
        # every card in play must have an art embedding).
        self._deck_size = len(cards)
        self.cards: list[Card | None] = [*cards, *([None] * self.HAND_SIZE)]
        self.grey_std_threshold = grey_std_threshold
        self.model = openvino_model.load(model_path)
        self.art_vectors, self.art_owners = self._deck_art(
            embeddings_path, cards
        )
        # The open set: every playable card's art, plus the blank slot.
        self._open_cards, self._open_vectors, self._open_owners = (
            all_card_art(embeddings_path)
        )
        self._open_cost = self._open_art_costs(
            self._open_cards, self._open_vectors, self._open_owners
        )
        self._last: list[Card | None] | None = None

    def reset(self) -> None:
        """Forget the last hand, for the start of a new battle."""
        self._last = None

    def _deck_art(
        self, path: str, cards: Sequence[Card]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The vector of every art of the given cards (a card with an
        evolution has both arts, since an evolved card is drawn with the
        other), and the index in self.cards each belongs to. The blank
        slot's art is stored once at the end of art_vectors."""
        vectors = art_embeddings(path)
        arts, owners = [], []
        for i, card in enumerate(cards):
            art = card.name
            if art not in vectors:
                raise WikifiedError("005", f"No card embedding for {art}.")
            for name in (art, f"{art}_ev1"):
                if name in vectors:
                    arts.append(vectors[name])
                    owners.append(i)
        if EMPTY_ART not in vectors:
            raise WikifiedError("005", f"No card embedding for {EMPTY_ART}.")
        arts.append(vectors[EMPTY_ART])
        return np.stack(arts), np.array(owners, dtype=np.int64)

    @staticmethod
    def _open_art_costs(
        cards: tuple[Card, ...], vectors: np.ndarray, owners: np.ndarray
    ) -> np.ndarray:
        """(card_plus_blank, art) map: which art column belongs to which
        open-set card column (the blank slot is the last column)."""
        mapping = np.full((len(cards) + 1, len(vectors)), -1.0)
        for art, owner in enumerate(owners):
            column = len(cards) if owner < 0 else int(owner)
            mapping[column, art] = 0.0
        return mapping

    def embed(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """(positions, dim) unit vectors, one per card position. Each is
        resized to the model's input as it was in training."""
        height, width = self.model.input_size
        batch = np.stack([resize(c, (width, height)) for c in crops])
        return self.model(batch)

    def _open_costs(self, crops: list[np.ndarray]) -> np.ndarray:
        """(positions, cards + blank): cosine distance from each position to
        the closest art of each card in the game."""
        art_costs = 1 - self.embed(crops) @ self._open_vectors.T
        n_cards = len(self._open_cards)
        costs = np.full((len(crops), n_cards + 1), np.inf)
        for art, owner in enumerate(self._open_owners):
            column = n_cards if owner < 0 else int(owner)
            costs[:, column] = np.minimum(costs[:, column], art_costs[:, art])
        return costs

    def _apply_memory(self, costs: np.ndarray) -> np.ndarray:
        """Each hand position's costs, less MEMORY_BONUS for the card it
        held last frame and for the card that was next."""
        if self._last is None:
            return costs
        costs = costs.copy()
        n_cards = len(self._open_cards)
        index = {card.name: i for i, card in enumerate(self._open_cards)}
        for position in range(1, self.HAND_SIZE):
            kept = {self._last[position], self._last[0]} - {None}
            for card in kept:
                assert card is not None
                column = index.get(card.name)
                if column is not None:
                    costs[position, column] -= self.MEMORY_BONUS
        del n_cards
        return costs

    @staticmethod
    def _art_area(card: np.ndarray) -> np.ndarray:
        """The middle of a card's art: clear of the blue panel around the
        card and the cost badge along its bottom, which keep some colour
        even when the card is greyed out."""
        height, width = card.shape[:2]
        return crop(
            card,
            (0.2 * width, 0.1 * height, 0.8 * width, 0.7 * height),
        )

    def _is_coloured(self, card: np.ndarray) -> bool:
        """Whether the card is drawn in colour rather than grey. An empty
        slot's blue counts as colour."""
        art = self._art_area(card).astype(np.float32)
        # How far each pixel is from grey, on average.
        return bool(np.mean(np.std(art, axis=2)) > self.grey_std_threshold)

    def run(self, image: np.ndarray) -> tuple[list[Card | None], list[int]]:
        crops = [crop(image, position) for position in CARD_BOXES]
        costs = self._apply_memory(self._open_costs(crops))
        # Every position holds a different card.
        _, idx = linear_sum_assignment(costs)
        n_cards = len(self._open_cards)
        cards: list[Card | None] = [
            None if int(i) == n_cards else self._open_cards[int(i)]
            for i in idx
        ]
        # A card the player can't afford is drawn in grey, and an empty slot
        # is never ready.
        ready = [
            i
            for i, (card, image_crop) in enumerate(
                zip(cards[1:], crops[1:], strict=True)
            )
            if card is not None and self._is_coloured(image_crop)
        ]
        self._last = cards
        return cards, ready

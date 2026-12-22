"""Elixir timelines, spending plans and card-cycle beliefs.

Elixir values from the live screen are integers, so an unread fraction is
kept as a known lower bound. Opponent elixir is an exact ledger: starting
elixir, game-data regeneration capped at 10, and the cost of every observed
play subtracted at the time it was seen. Anything the ledger couldn't place
(unseen or untimed plays, unidentified spells) is reported as a separate
uncertainty, never folded into the number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from clashroyale_noob_bot.game import game_data
from clashroyale_noob_bot.game.cards import Cards
from clashroyale_noob_bot.game.screens import ScreenName

if TYPE_CHECKING:
    from collections.abc import Sequence

    from clashroyale_noob_bot.game.cards import Card
    from clashroyale_noob_bot.game.state import State

HAND_SIZE = 4
CYCLE_SIZE = 8


@dataclass(frozen=True)
class ElixirPhase:
    start: float
    end: float
    seconds_per_elixir: float


@dataclass(frozen=True)
class ElixirModel:
    max_elixir: int
    starting_elixir: int
    phases: tuple[ElixirPhase, ...]

    @classmethod
    def from_game_data(cls) -> ElixirModel:
        raw = game_data.elixir()
        phases = tuple(
            ElixirPhase(
                start=float(phase["from"]),
                end=float(phase["to"]),
                seconds_per_elixir=float(phase["seconds_per_elixir"]),
            )
            for phase in raw["phases"]
        )
        return cls(
            max_elixir=int(raw["max"]),
            starting_elixir=int(raw["starting"]),
            phases=phases,
        )

    def phase_at(self, elapsed: float) -> ElixirPhase:
        if elapsed < 0:
            raise ValueError("elapsed time must be non-negative")
        for phase in self.phases:
            if phase.start <= elapsed < phase.end:
                return phase
        if elapsed >= self.phases[-1].end:
            return self.phases[-1]
        return self.phases[0]

    def seconds_per_elixir(self, elapsed: float) -> float:
        return self.phase_at(elapsed).seconds_per_elixir

    def multiplier(self, elapsed: float) -> int:
        if not self.phases:
            return 1
        base = self.phases[0].seconds_per_elixir
        return max(1, round(base / self.seconds_per_elixir(elapsed)))

    def gained_without_cap(
        self, elapsed_start: float, elapsed_end: float
    ) -> float:
        """Raw regeneration across phase boundaries, ignoring the capacity."""
        if elapsed_end <= elapsed_start:
            return 0.0
        total = 0.0
        cursor = elapsed_start
        for phase in self.phases:
            if phase.end <= cursor:
                continue
            if phase.start >= elapsed_end:
                break
            overlap = min(elapsed_end, phase.end) - max(cursor, phase.start)
            if overlap > 0:
                total += overlap / phase.seconds_per_elixir
            cursor = max(cursor, phase.end)
        if elapsed_end > self.phases[-1].end:
            total += (
                elapsed_end - max(elapsed_start, self.phases[-1].end)
            ) / self.phases[-1].seconds_per_elixir
        return total

    def advance(
        self,
        elixir: float,
        elapsed_start: float,
        elapsed_end: float,
    ) -> tuple[float, float]:
        """Return (new elixir, wasted elixir) over a period without spending."""
        raw = self.gained_without_cap(elapsed_start, elapsed_end)
        room = max(0.0, self.max_elixir - elixir)
        kept = min(raw, room)
        return elixir + kept, raw - kept

    def future_elixir(
        self,
        elixir: float,
        elapsed: float,
        horizon: float,
    ) -> list[tuple[float, float]]:
        """Elixir at every whole second of a horizon, useful for planning."""
        samples = []
        steps = int(horizon)
        for offset in range(steps + 1):
            value, _ = self.advance(elixir, elapsed, elapsed + offset)
            samples.append((float(offset), value))
        return samples

    def time_until(
        self,
        elixir: float,
        target: float,
        elapsed: float,
        *,
        horizon: float = 300.0,
    ) -> float | None:
        """Seconds until ``elixir`` reaches ``target``, or None if impossible.

        The calculation integrates each phase boundary exactly rather than
        assuming the current phase's rate lasts forever.
        """
        if target > self.max_elixir:
            return None
        if elixir >= target:
            return 0.0
        current = elixir
        cursor = elapsed
        limit = elapsed + horizon
        while cursor < limit and current < target:
            phase = self.phase_at(cursor)
            phase_end = min(phase.end, limit) if cursor < phase.end else limit
            span = phase_end - cursor
            possible = span / phase.seconds_per_elixir
            room = self.max_elixir - current
            effective = min(possible, room)
            if current + effective >= target:
                return (
                    cursor
                    - elapsed
                    + (target - current) * phase.seconds_per_elixir
                )
            current += effective
            cursor = phase_end
        return None


@dataclass(frozen=True)
class Spend:
    at_offset: float
    cost: float
    label: str = ""


@dataclass(frozen=True)
class SpendingPlan:
    start_elixir: float
    elapsed_start: float
    duration: float
    final_elixir: float
    spent: float
    regenerated: float
    wasted: float
    events: tuple[tuple[float, float, str], ...]
    rejected: tuple[tuple[float, str, str], ...]


def simulate_spending(
    model: ElixirModel,
    *,
    start_elixir: float,
    elapsed_start: float,
    duration: float,
    spends: list[Spend],
) -> SpendingPlan:
    """Run an elixir plan, reporting capacity wastage and unaffordable plays."""
    if duration < 0 or elapsed_start < 0:
        raise ValueError("duration and elapsed time must be non-negative")
    ordered = sorted(spends, key=lambda item: item.at_offset)
    cursor = elapsed_start
    end = elapsed_start + duration
    current = start_elixir
    regenerated = 0.0
    wasted = 0.0
    spent = 0.0
    events: list[tuple[float, float, str]] = []
    rejected: list[tuple[float, str, str]] = []
    for spend in ordered:
        if spend.at_offset < 0 or spend.at_offset > duration:
            rejected.append(
                (spend.at_offset, spend.label, "outside_plan_horizon")
            )
            continue
        moment = elapsed_start + spend.at_offset
        current, waste = model.advance(current, cursor, moment)
        wasted += waste
        cursor = moment
        if spend.cost < 0:
            rejected.append((spend.at_offset, spend.label, "negative_cost"))
            continue
        if current + 1e-9 < spend.cost:
            rejected.append(
                (spend.at_offset, spend.label, "insufficient_elixir")
            )
            continue
        current -= spend.cost
        spent += spend.cost
        events.append((moment, spend.cost, spend.label))
    new_elixir, waste = model.advance(current, cursor, end)
    wasted += waste
    # Raw regeneration is the total resource generated over the whole plan;
    # wastes are the part that overflowed the capacity cap.
    regenerated = model.gained_without_cap(elapsed_start, end)
    return SpendingPlan(
        start_elixir=start_elixir,
        elapsed_start=elapsed_start,
        duration=duration,
        final_elixir=new_elixir,
        spent=spent,
        regenerated=regenerated,
        wasted=wasted,
        events=tuple(events),
        rejected=tuple(rejected),
    )


def next_hand(
    cards: list[Card | None],
    played_index: int,
) -> list[Card | None]:
    """The next five cards after playing hand position ``played_index``.

    ``cards`` is the live state's layout: [next, hand0, hand1, hand2, hand3].
    """
    if len(cards) < 1 + HAND_SIZE:
        raise ValueError("expected a full next + four-card hand")
    if not 0 <= played_index < HAND_SIZE:
        raise ValueError("played_index must be in 0..3")
    played = cards[played_index + 1]
    if played is None:
        raise ValueError("cannot play an empty hand slot")
    remaining_hand = [
        cards[i + 1] for i in range(HAND_SIZE) if i != played_index
    ]
    return [played, cards[0], *remaining_hand]


@dataclass(frozen=True)
class CycleState:
    hand: tuple[str, ...]
    next: str
    rest: tuple[str, ...]


class OwnCycle:
    """Exact own-deck cycle when all eight cards and their order are known."""

    def __init__(self, state: CycleState) -> None:
        all_cards = (*state.hand, state.next, *state.rest)
        if len(state.hand) != HAND_SIZE or len(all_cards) != CYCLE_SIZE:
            raise ValueError("an own cycle needs four hand cards and 8 total")
        if len(set(all_cards)) != CYCLE_SIZE:
            raise ValueError("cycle cards must be distinct")
        self._state = state

    @classmethod
    def from_order(cls, order: list[str] | tuple[str, ...]) -> OwnCycle:
        """From [hand 0..3, next, then the three cards behind next]."""
        if len(order) != CYCLE_SIZE:
            raise ValueError("order must list all 8 cards")
        return cls(
            CycleState(
                hand=tuple(order[:HAND_SIZE]),
                next=order[HAND_SIZE],
                rest=tuple(order[HAND_SIZE + 1 :]),
            )
        )

    @property
    def state(self) -> CycleState:
        return self._state

    def after_play(self, hand_index: int) -> OwnCycle:
        if not 0 <= hand_index < HAND_SIZE:
            raise ValueError("hand_index must be in 0..3")
        played = self._state.hand[hand_index]
        new_hand = (
            *(
                card
                for index, card in enumerate(self._state.hand)
                if index != hand_index
            ),
            self._state.next,
        )
        new_next = self._state.rest[0]
        new_rest = (*self._state.rest[1:], played)
        return OwnCycle(CycleState(new_hand, new_next, new_rest))


class AvailabilityStatus(StrEnum):
    IN_HAND = "in_hand"
    COOLING_DOWN = "cooling_down"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CardAvailability:
    card: str
    status: AvailabilityStatus
    plays_until_available: int | None
    probability_in_hand: float | None
    explanation: str


@dataclass(frozen=True)
class OpponentPlay:
    card: str
    elapsed: float
    cost: float
    observed: bool = True


@dataclass(frozen=True)
class OpponentRead:
    """Public, JSON-friendly view of the opponent belief for decisions.

    ``confidence`` is a heuristic score in [0, 1] describing how much of the
    opponent read rests on observations rather than assumptions: a readable
    timer (0.25), observed play timings (0.25), known deck fraction (up to
    0.25) and a complete eight-card deck (0.25). It is not a win probability.
    """

    elapsed: float | None
    elixir_low: float | None
    elixir_high: float | None
    waste_low: float | None
    waste_high: float | None
    deck: tuple[str, ...]
    deck_known_count: int
    deck_complete: bool
    plays_observed: int
    timing_uncertainty: float
    unseen_cost_budget: float
    in_hand: tuple[str, ...]
    cooling_down: tuple[tuple[str, int], ...]
    confidence: float
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    # The exact ledger value (single number) and how much it could be off
    # by from unknown spend. When every enemy play is seen this is exact
    # and ``uncertainty_elixir`` is 0.
    elixir_exact: float | None = None
    uncertainty_elixir: float = 0.0
    last_event_lag_ms: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "available": True,
            "elapsed": (
                None if self.elapsed is None else round(self.elapsed, 3)
            ),
            "elixir_exact": (
                None
                if self.elixir_exact is None
                else round(self.elixir_exact, 3)
            ),
            "uncertainty_elixir": round(self.uncertainty_elixir, 3),
            "last_event_lag_ms": (
                None
                if self.last_event_lag_ms is None
                else round(self.last_event_lag_ms, 1)
            ),
            "elixir_low": (
                None if self.elixir_low is None else round(self.elixir_low, 3)
            ),
            "elixir_high": (
                None
                if self.elixir_high is None
                else round(self.elixir_high, 3)
            ),
            "waste_low": (
                None if self.waste_low is None else round(self.waste_low, 3)
            ),
            "waste_high": (
                None if self.waste_high is None else round(self.waste_high, 3)
            ),
            "deck": list(self.deck),
            "deck_known_count": self.deck_known_count,
            "deck_complete": self.deck_complete,
            "plays_observed": self.plays_observed,
            "timing_uncertainty": round(self.timing_uncertainty, 3),
            "unseen_cost_budget": round(self.unseen_cost_budget, 3),
            "in_hand": list(self.in_hand),
            "cooling_down": [
                {"card": card, "plays_until_available": plays}
                for card, plays in self.cooling_down
            ],
            "confidence": round(self.confidence, 3),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
        }


@dataclass
class OpponentBelief:
    """Beliefs about the opponent's elixir and card cycle.

    Missing observations are kept as uncertainty. The model does not claim
    to know an opponent's hand when their full deck or plays are unseen.
    """

    model: ElixirModel
    deck: tuple[str, ...] = ()
    plays: list[OpponentPlay] = field(default_factory=list)
    unseen_cost_budget: float = 0.0
    timing_uncertainty: float = 0.0
    # Cost that may have been spent on an event seen without a matching
    # play (e.g. a spell whose card couldn't be identified). Kept apart
    # from unseen_cost_budget, which is about plays whose timing was lost.
    event_uncertainty: float = 0.0
    # Time between a play's real moment and the frame it was seen on, in
    # milliseconds, for the most recent observed play.
    last_event_lag_ms: float = 0.0
    _last_elapsed: float = 0.0

    def __post_init__(self) -> None:
        if len(self.deck) > CYCLE_SIZE or len(set(self.deck)) != len(
            self.deck
        ):
            raise ValueError("deck must contain at most 8 distinct cards")
        if self.unseen_cost_budget < 0 or self.timing_uncertainty < 0:
            raise ValueError(
                "opponent uncertainty bounds must be non-negative"
            )

    def record_card_seen(self, card: str) -> None:
        """Remember an opponent card without claiming its cycle position."""
        if card not in self.deck and len(self.deck) < CYCLE_SIZE:
            self.deck = (*self.deck, card)

    def record_play(self, play: OpponentPlay) -> None:
        self.plays.append(play)
        self._last_elapsed = max(self._last_elapsed, play.elapsed)
        self.record_card_seen(play.card)

    def _unseen_drain(self) -> float:
        return self.unseen_cost_budget + sum(
            p.cost for p in self.plays if not p.observed
        )

    def elixir_exact(self, elapsed: float) -> float:
        """The opponent's exact elixir at ``elapsed`` from the ledger.

        Starting elixir, game-data regeneration capped at the maximum, and
        the cost of every observed play subtracted at the time it was
        seen. With every play seen this is exact, including across the cap:
        an opponent sitting at 10 and spending from 10 is exact again right
        after the spend. Unknown spend (unseen budget, untimed plays,
        unidentified events) is not assumed away; it is reported separately
        by :meth:`elixir_uncertainty`.
        """
        if elapsed < 0:
            raise ValueError("elapsed time must be non-negative")
        current = float(self.model.starting_elixir)
        cursor = 0.0
        for play in sorted(
            (p for p in self.plays if p.observed), key=lambda p: p.elapsed
        ):
            if play.elapsed > elapsed:
                break
            current, _ = self.model.advance(current, cursor, play.elapsed)
            current = max(0.0, current - play.cost)
            cursor = play.elapsed
        current, _ = self.model.advance(current, cursor, elapsed)
        return current

    def elixir_uncertainty(self) -> float:
        """Elixir the opponent may have spent that the ledger couldn't
        place: cards seen without a time, plus events seen without a
        matching play. Zero when every play was seen."""
        return (
            self.unseen_cost_budget
            + self.event_uncertainty
            + sum(p.cost for p in self.plays if not p.observed)
        )

    def elixir_estimate(self, elapsed: float) -> tuple[float, float]:
        """Estimated opponent elixir interval [low, high] at ``elapsed``.

        Starts at the known battle starting elixir. Observed spends subtract
        from the trajectory; up to ``unseen_cost_budget`` additional elixir
        may have been spent on unseen cards, and ``timing_uncertainty`` widens
        the lower bound for plays whose exact time was not read. This is an
        interval, not an observation.
        """
        if elapsed < 0:
            raise ValueError("elapsed time must be non-negative")
        current = float(self.model.starting_elixir)
        cursor = 0.0
        for play in sorted(
            (p for p in self.plays if p.observed), key=lambda p: p.elapsed
        ):
            if play.elapsed > elapsed:
                break
            current, _ = self.model.advance(current, cursor, play.elapsed)
            current = max(0.0, current - play.cost)
            cursor = play.elapsed
        current, _ = self.model.advance(current, cursor, elapsed)
        high = current
        low_extra = self._unseen_drain() + self.timing_uncertainty
        low = max(0.0, current - low_extra)
        return (low, high)

    @staticmethod
    def _advance_with_drain(
        model: ElixirModel,
        current: float,
        start: float,
        end: float,
        remaining_budget: float,
    ) -> tuple[float, float, float]:
        """Advance while optionally spending an unseen budget as early as
        possible, which minimises capacity waste."""
        if end <= start:
            return current, 0.0, remaining_budget
        raw = model.gained_without_cap(start, end)
        available = current + raw
        drain = min(remaining_budget, available)
        available -= drain
        wasted = max(0.0, available - model.max_elixir)
        kept = min(float(model.max_elixir), available)
        return kept, wasted, remaining_budget - drain

    def _waste_trajectory(
        self, elapsed: float, extra_drain: float
    ) -> tuple[float, float]:
        current = float(self.model.starting_elixir)
        cursor = 0.0
        wasted = 0.0
        remaining = max(0.0, extra_drain)
        for play in sorted(
            (p for p in self.plays if p.observed), key=lambda p: p.elapsed
        ):
            if play.elapsed > elapsed:
                break
            current, wasted_part, remaining = self._advance_with_drain(
                self.model, current, cursor, play.elapsed, remaining
            )
            wasted += wasted_part
            current = max(0.0, current - play.cost)
            cursor = max(cursor, play.elapsed)
        current, wasted_part, remaining = self._advance_with_drain(
            self.model, current, cursor, elapsed, remaining
        )
        return current, wasted + wasted_part

    def waste_estimate(self, elapsed: float) -> tuple[float, float]:
        """Estimated opponent capacity waste interval [low, high] at
        ``elapsed``.

        The high bound assumes only observed plays were made; the low bound
        lets the unseen spend budget be spent as early as affordability
        allows, which removes as much overflow as possible. Neither bound is
        an observation of the opponent's screen.
        """
        if elapsed < 0:
            raise ValueError("elapsed time must be non-negative")
        _, high = self._waste_trajectory(elapsed, 0.0)
        _, low = self._waste_trajectory(elapsed, self._unseen_drain())
        return (min(low, high), high)

    def plays_since_card(self, card: str) -> int | None:
        """Observed opponent plays of other cards since ``card`` was played."""
        for index in range(len(self.plays) - 1, -1, -1):
            if self.plays[index].card == card:
                return len(self.plays) - 1 - index
        return None

    def card_availability(self, card: str) -> CardAvailability:
        since = self.plays_since_card(card)
        if card not in self.deck:
            if len(self.deck) == CYCLE_SIZE:
                return CardAvailability(
                    card,
                    AvailabilityStatus.UNKNOWN,
                    None,
                    0.0,
                    "card is not in the known complete deck",
                )
            return CardAvailability(
                card,
                AvailabilityStatus.UNKNOWN,
                None,
                None,
                "deck is incomplete and the card's cycle position is unseen",
            )
        if since is None:
            return CardAvailability(
                card,
                AvailabilityStatus.UNKNOWN,
                None,
                None,
                "card has not been observed played; its cycle position is unknown",
            )
        if since >= HAND_SIZE:
            return CardAvailability(
                card,
                AvailabilityStatus.IN_HAND,
                None,
                1.0,
                f"observed {since} other plays since this card: at least four",
            )
        return CardAvailability(
            card,
            AvailabilityStatus.COOLING_DOWN,
            HAND_SIZE - since,
            0.0,
            f"only {since} other plays since this card; needs four to cycle back",
        )

    def hand_size_probability(self, card: str) -> float | None:
        """Probability-like estimate only when there is an explicit model.

        With a complete known deck, card rotations put exactly four of eight
        cards in hand; without cycle history the estimate is 0.5. This is a
        labelled estimate, not an observation.
        """
        availability = self.card_availability(card)
        if availability.probability_in_hand is not None:
            return availability.probability_in_hand
        if len(self.deck) == CYCLE_SIZE:
            return 0.5
        return None


def _card_name(card: Card | None) -> str | None:
    return None if card is None else card.name


def _card_cost(card: Card) -> float:
    if card.name == "mirror":
        return float(card.cost + 1)
    return float(card.cost)


def _queue_from_layout(
    cards: Sequence[Card | None],
) -> list[str | None] | None:
    """Cycle queue [hand 0..3, next, hidden rest 0..2] from live cards."""
    if len(cards) < 1 + HAND_SIZE:
        return None
    hand = [_card_name(cards[index + 1]) for index in range(HAND_SIZE)]
    next_card = _card_name(cards[0])
    return [*hand, next_card, None, None, None]


def _rotate_queue(
    queue: Sequence[str | None], hand_index: int, played: str | None
) -> list[str | None] | None:
    if len(queue) != CYCLE_SIZE or not 0 <= hand_index < HAND_SIZE:
        return None
    hand = list(queue[:HAND_SIZE])
    next_card = queue[HAND_SIZE]
    rest = list(queue[HAND_SIZE + 1 :])
    removed = hand[hand_index]
    new_hand = [
        card for index, card in enumerate(hand) if index != hand_index
    ] + [next_card]
    new_next = rest[0] if rest else None
    new_rest = [*rest[1:], played if played is not None else removed]
    return [*new_hand, new_next, *new_rest]


@dataclass(frozen=True)
class OwnPlayRecord:
    card: str | None
    hand_index: int | None
    cost: float
    elapsed: float | None
    source: str

    def to_dict(self) -> dict[str, object]:
        return {
            "card": self.card,
            "hand_index": self.hand_index,
            "cost": self.cost,
            "elapsed": None
            if self.elapsed is None
            else round(self.elapsed, 3),
            "source": self.source,
        }


@dataclass(frozen=True)
class PlanCommitment:
    """A planned follow-up the bot is holding elixir for."""

    kind: str
    label: str
    first_card_key: str
    first_cost: float
    follow_up_card_key: str | None
    follow_up_hand_index: int | None
    follow_up_tile_x: int | None
    follow_up_tile_y: int | None
    follow_up_cost: float
    created_elapsed: float | None
    delay: float
    reserve: float
    emergency_override: bool = False

    def due_elapsed(self) -> float | None:
        if self.created_elapsed is None:
            return None
        return self.created_elapsed + self.delay

    def is_due(self, elapsed: float) -> bool:
        due = self.due_elapsed()
        return due is not None and elapsed + 1e-9 >= due

    def to_dict(self) -> dict[str, object]:
        due = self.due_elapsed()
        return {
            "kind": self.kind,
            "label": self.label,
            "first_card": self.first_card_key,
            "first_cost": self.first_cost,
            "follow_up_card": self.follow_up_card_key,
            "follow_up_hand_index": self.follow_up_hand_index,
            "follow_up_tile": (
                None
                if self.follow_up_tile_x is None
                or self.follow_up_tile_y is None
                else [self.follow_up_tile_x, self.follow_up_tile_y]
            ),
            "follow_up_cost": self.follow_up_cost,
            "created_elapsed": (
                None
                if self.created_elapsed is None
                else round(self.created_elapsed, 3)
            ),
            "delay": self.delay,
            "due_elapsed": None if due is None else round(due, 3),
            "reserve": self.reserve,
            "emergency_override": self.emergency_override,
        }


@dataclass(frozen=True)
class ChampionAbility:
    """A champion card's special ability state.

    Champions have a unique activated ability that costs elixir and has its
    own cooldown. The bot tracks whether the ability is available and when
    it was last used so it can make informed decisions about when to activate
    it.
    """

    card_key: str
    # Elixir cost to activate the ability.
    ability_elixir_cost: int
    # Seconds since the ability was last activated (None if never used).
    last_used_elapsed: float | None = None
    # Cooldown in seconds between ability activations.
    cooldown_seconds: float = 4.0
    # Whether the ability is currently available to use.
    available: bool = True

    def can_activate(self, elapsed: float | None, elixir: float) -> bool:
        """Return True if the ability can be activated right now.

        Requires: ability is available, elapsed time is known, enough elixir,
        and cooldown has elapsed since last use.
        """
        if not self.available:
            return False
        if elapsed is None:
            return False
        if elixir < self.ability_elixir_cost:
            return False
        return not (
            self.last_used_elapsed is not None
            and elapsed is not None
            and elapsed - self.last_used_elapsed < self.cooldown_seconds
        )

    def record_activation(self, elapsed: float) -> ChampionAbility:
        """Return a new ChampionAbility with the ability marked as used."""
        return ChampionAbility(
            card_key=self.card_key,
            ability_elixir_cost=self.ability_elixir_cost,
            last_used_elapsed=elapsed,
            cooldown_seconds=self.cooldown_seconds,
            available=True,
        )


@dataclass
class _PendingIntent:
    card: str
    hand_index: int
    cost: float
    recorded_elapsed: float | None


class BattleEconomy:
    """Stateful per-battle elixir, waste and card-cycle tracker.

    The live screen gives an integer elixir reading which can be a lower
    bound and never an upper bound. The tracker keeps a conservative
    regeneration model from those readings, reconciles every frame, subtracts
    confirmed own plays, rotates the learned own cycle and maintains an
    honest interval belief for the opponent. It treats missing timer or card
    observations as explicit limitations instead of inventing them.
    """

    def __init__(
        self,
        model: ElixirModel | None = None,
        *,
        intent_timeout: float = 2.0,
        reset_backwards_tolerance: float = 0.5,
    ) -> None:
        if not math.isfinite(intent_timeout) or intent_timeout < 0:
            raise ValueError("intent_timeout must be finite and non-negative")
        if reset_backwards_tolerance < 0:
            raise ValueError("reset_backwards_tolerance must be non-negative")
        self.model = model or ElixirModel.from_game_data()
        self.intent_timeout = intent_timeout
        self.reset_backwards_tolerance = reset_backwards_tolerance
        self._battle_id = 0
        self._in_battle = False
        self._clear()

    def _clear(self) -> None:
        self._elapsed: float | None = None
        self._elapsed_currently_known = False
        self._model_elixir: float | None = None
        self._observed_elixir: int | None = None
        self._spent = 0.0
        self._regenerated = 0.0
        self._wasted = 0.0
        self._plays: list[OwnPlayRecord] = []
        self._queue: list[str | None] | None = None
        self._last_cards: tuple[Card | None, ...] | None = None
        self._pending: _PendingIntent | None = None
        self._opponent = OpponentBelief(self.model)
        self._seen_opponent: tuple[str, ...] = ()
        self._opponent_initialized = False
        self._commitment: PlanCommitment | None = None
        self._runtime_limitations: list[str] = []
        self._timer_unknown_seen = False
        self._timer_gap = False
        self._screen_raises = 0
        self._screen_low_reads = 0
        self._stale_screen_reads = 0
        self._cycle_mismatches = 0
        self._unconfirmed_intents = 0
        self._commitment = None
        self._champion_abilities: dict[str, ChampionAbility] = {}

    def _note(self, limitation: str) -> None:
        if limitation not in self._runtime_limitations:
            self._runtime_limitations.append(limitation)

    @property
    def model_elapsed(self) -> float | None:
        return self._elapsed

    @property
    def timer_known(self) -> bool:
        return (
            self._in_battle
            and self._elapsed is not None
            and self._elapsed_currently_known
        )

    @property
    def in_battle(self) -> bool:
        return self._in_battle

    @property
    def elixir_lower_bound(self) -> float:
        if self._model_elixir is None:
            return 0.0
        observed = (
            0.0 if self._observed_elixir is None else self._observed_elixir
        )
        return min(
            float(self.model.max_elixir),
            max(self._model_elixir, observed),
        )

    @property
    def observed_elixir(self) -> int | None:
        return self._observed_elixir

    @property
    def cycle_queue(self) -> tuple[str | None, ...] | None:
        if self._queue is None:
            return None
        return tuple(self._queue)

    @property
    def commitment(self) -> PlanCommitment | None:
        return self._commitment

    def set_commitment(self, commitment: PlanCommitment | None) -> None:
        self._commitment = commitment

    def clear_commitment(self) -> None:
        self._commitment = None

    def _begin_battle(self, state: State, elapsed: float | None) -> None:
        self._battle_id += 1
        self._clear()
        self._in_battle = True
        self._elapsed = elapsed
        self._elapsed_currently_known = elapsed is not None
        if elapsed is None:
            self._timer_unknown_seen = True
            self._note(
                "Battle timer not read yet; elixir regeneration and waste "
                "are not projected until it is read."
            )
        self._observed_elixir = int(state.elixir)
        self._model_elixir = float(state.elixir)
        cards = tuple(state.cards[: 1 + HAND_SIZE])
        if len(cards) == 1 + HAND_SIZE:
            self._last_cards = cards
            self._queue = _queue_from_layout(cards)
        self._sync_opponent(state, elapsed, None)

    def _leave_battle(self) -> None:
        self._clear()
        self._in_battle = False

    def reset(self) -> None:
        self._leave_battle()

    def _sync_opponent(
        self, state: State, elapsed: float | None, dt: float | None
    ) -> None:
        events = [
            event
            for event in getattr(state, "events", ())
            if getattr(event, "side", None) == "enemy"
        ]
        current_cards = list(state.opponent_cards)
        current = tuple(card.name for card in current_cards)
        new_cards: list[Card] = []
        skip_events: set[str] = set()
        if not self._opponent_initialized:
            for card in current_cards:
                self._opponent.record_card_seen(card.name)
                self._opponent.unseen_cost_budget += _card_cost(card)
            if current_cards:
                self._note(
                    "Opponent cards already seen before tracking began are "
                    "charged as unseen spend budget because their play "
                    "timings were not observed."
                )
            self._seen_opponent = current
            self._opponent_initialized = True
            # Cards already charged above must not be charged again by an
            # event on this first frame.
            skip_events = set(current)
        elif current != self._seen_opponent:
            previous = self._seen_opponent
            if current[: len(previous)] == previous:
                new_cards = current_cards[len(previous) :]
            else:
                known = set(previous)
                new_cards = [
                    card for card in current_cards if card.name not in known
                ]
                self._note(
                    "Opponent card list changed unexpectedly; only newly "
                    "seen card names were recorded."
                )
            self._seen_opponent = current
        timing_added = False

        def record(
            card_name: str, cost: float, *, card: Card | None = None
        ) -> None:
            nonlocal timing_added
            self._opponent.record_card_seen(card_name)
            if elapsed is not None:
                self._opponent.record_play(
                    OpponentPlay(card_name, elapsed, cost, observed=True)
                )
                if dt is not None and dt > 0 and not timing_added:
                    rate = self.model.seconds_per_elixir(elapsed)
                    self._opponent.timing_uncertainty += (
                        dt / rate if rate > 0 else 0.0
                    )
                    self._opponent.last_event_lag_ms = dt * 1000.0
                    timing_added = True
            else:
                self._opponent.unseen_cost_budget += cost
                self._note(
                    "Opponent play seen while the battle timer was unread; "
                    "its timing is unknown, so its cost is kept as unseen "
                    "spend budget."
                )

        for card in new_cards:
            cost = _card_cost(card)
            event_cost = next(
                (
                    e.cost
                    for e in events
                    if getattr(e, "card", None) == card.name
                    and getattr(e, "cost", None) is not None
                ),
                None,
            )
            if event_cost is not None:
                cost = float(event_cost)
            record(card.name, cost, card=card)
            skip_events.add(card.name)

        for event in events:
            card_name = getattr(event, "card", None)
            if card_name is None:
                # A spell or effect the opponent paid for but that could
                # not be named: the ledger can't place its cost, so it is
                # carried as uncertainty rather than guessed away.
                cost = getattr(event, "cost", None)
                amount = float(cost) if cost is not None else 3.0
                self._opponent.event_uncertainty += amount
                self._note(
                    "An enemy spell or effect could not be identified; up "
                    f"to {amount:g} elixir of opponent spend is unaccounted for."
                )
                continue
            if card_name in skip_events:
                continue
            try:
                card = Cards.by_name(card_name)
            except KeyError:
                continue
            cost = getattr(event, "cost", None)
            record(
                card.name,
                float(cost) if cost is not None else _card_cost(card),
                card=card,
            )

    def _apply_play(
        self,
        *,
        card: str | None,
        hand_index: int | None,
        cost: float,
        elapsed: float | None,
        source: str,
        plays_out: list[OwnPlayRecord],
    ) -> None:
        if self._model_elixir is not None:
            self._model_elixir = max(0.0, self._model_elixir - cost)
        self._spent += cost
        record = OwnPlayRecord(
            card=card,
            hand_index=hand_index,
            cost=cost,
            elapsed=elapsed,
            source=source,
        )
        self._plays.append(record)
        plays_out.append(record)
        if self._queue is not None and hand_index is not None:
            rotated = _rotate_queue(self._queue, hand_index, card)
            if rotated is not None:
                self._queue = rotated

    def _detect_plays(
        self,
        previous_cards: tuple[Card | None, ...],
        current_cards: tuple[Card | None, ...],
        elapsed: float | None,
        plays_out: list[OwnPlayRecord],
    ) -> None:
        previous_hand = previous_cards[1 : 1 + HAND_SIZE]
        current_hand_names = [
            _card_name(card) for card in current_cards[1 : 1 + HAND_SIZE]
        ]
        missing: list[tuple[int, Card]] = []
        for index, card in enumerate(previous_hand):
            if card is None:
                continue
            if card.name not in current_hand_names:
                missing.append((index, card))
        if not missing:
            return
        selected: tuple[int, Card, float, str] | None = None
        pending = self._pending
        if pending is not None:
            for index, card in missing:
                if index == pending.hand_index and card.name == pending.card:
                    selected = (
                        index,
                        card,
                        pending.cost,
                        "intent_confirmed",
                    )
                    break
        remaining = list(missing)
        if selected is None:
            index, card = missing[0]
            source = (
                "hand_inference_single"
                if len(missing) == 1
                else "hand_inference_multiple"
            )
            selected = (index, card, _card_cost(card), source)
            remaining = list(missing[1:])
            if pending is not None:
                self._pending = None
        else:
            self._pending = None
            remaining = [
                item for item in missing if item != (selected[0], selected[1])
            ]
        index, card, cost, source = selected
        self._apply_play(
            card=card.name,
            hand_index=index,
            cost=cost,
            elapsed=elapsed,
            source=source,
            plays_out=plays_out,
        )
        for index, card in remaining:
            self._apply_play(
                card=card.name,
                hand_index=index,
                cost=_card_cost(card),
                elapsed=elapsed,
                source="hand_inference_multiple",
                plays_out=plays_out,
            )
        if len(missing) > 1:
            self._note(
                "Multiple card changes were observed between frames; spends "
                "were inferred from the hand and their order is approximate."
            )

    def _sync_cycle(self, cards: tuple[Card | None, ...]) -> None:
        if len(cards) < 1 + HAND_SIZE:
            return
        hand = [_card_name(cards[index + 1]) for index in range(HAND_SIZE)]
        next_card = _card_name(cards[0])
        visible = [*hand, next_card]
        if self._queue is None:
            self._queue = [*hand, next_card, None, None, None]
            return
        mismatch = False
        for index, value in enumerate(visible):
            if value is None:
                continue
            if self._queue[index] is None:
                self._queue[index] = value
            elif self._queue[index] != value:
                mismatch = True
        if mismatch:
            self._cycle_mismatches += 1
            self._note(
                "Observed hand did not match the tracked own cycle; the "
                "hidden cycle tail was reset from the visible hand."
            )
            self._queue = [*hand, next_card, None, None, None]

    def observe(self, state: State) -> dict[str, object]:
        """Update the battle tracker from one frame and return its snapshot."""
        if state.screen != ScreenName.IN_GAME:
            if self._in_battle:
                self._leave_battle()
            return self.snapshot()
        elapsed = game_data.seconds_since_start(state.timer)
        time_left = (
            None
            if math.isinf(state.timer.time_left)
            else float(state.timer.time_left)
        )
        if not self._in_battle:
            self._begin_battle(state, elapsed)
            return self.snapshot()
        if (
            self._elapsed is not None
            and elapsed is not None
            and elapsed < self._elapsed - self.reset_backwards_tolerance
        ):
            self._begin_battle(state, elapsed)
            return self.snapshot()
        dt: float | None = None
        self._elapsed_currently_known = elapsed is not None
        if elapsed is not None:
            if self._elapsed is None:
                self._elapsed = elapsed
                if self._timer_unknown_seen:
                    self._timer_gap = True
                    self._note(
                        "Battle timer was unread at the start; elixir from "
                        "the first readable timer is reconciled from the "
                        "screen lower bound rather than integrated backwards."
                    )
            elif elapsed > self._elapsed:
                dt = elapsed - self._elapsed
                if self._model_elixir is not None:
                    new_elixir, waste = self.model.advance(
                        self._model_elixir, self._elapsed, elapsed
                    )
                    self._model_elixir = new_elixir
                    self._wasted += waste
                    self._regenerated += self.model.gained_without_cap(
                        self._elapsed, elapsed
                    )
                if self._timer_unknown_seen and dt > 1.0:
                    self._timer_gap = True
                self._elapsed = elapsed
        else:
            if not self._timer_unknown_seen:
                self._timer_unknown_seen = True
                self._note(
                    "Battle timer was unread on at least one frame; "
                    "regeneration across that gap is approximated when it "
                    "is next read."
                )
        del time_left
        pre_spend_model = self._model_elixir
        plays_this_frame: list[OwnPlayRecord] = []
        cards = tuple(state.cards[: 1 + HAND_SIZE])
        if len(cards) == 1 + HAND_SIZE:
            if self._last_cards is not None:
                previous_names = tuple(
                    _card_name(card) for card in self._last_cards
                )
                current_names = tuple(_card_name(card) for card in cards)
                if previous_names != current_names:
                    self._detect_plays(
                        self._last_cards, cards, elapsed, plays_this_frame
                    )
            self._sync_cycle(cards)
            self._last_cards = cards
        self._observed_elixir = int(state.elixir)
        if self._model_elixir is None:
            self._model_elixir = float(state.elixir)
        elif state.elixir > self._model_elixir + 1e-9:
            stale_pre_spend = (
                plays_this_frame
                and pre_spend_model is not None
                and state.elixir >= pre_spend_model - 1e-9
            )
            if stale_pre_spend:
                self._stale_screen_reads += 1
                self._note(
                    "A frame still showed the pre-spend elixir on the same "
                    "frame a play was confirmed; that reading was ignored "
                    "for reconciliation."
                )
            else:
                self._model_elixir = min(
                    float(self.model.max_elixir), float(state.elixir)
                )
                self._screen_raises += 1
                self._note(
                    "Screen elixir read above the regeneration model on at "
                    "least one frame; tracked elixir was raised to the "
                    "screen lower bound."
                )
        elif state.elixir < math.floor(self._model_elixir - 1e-9):
            self._screen_low_reads += 1
            self._note(
                "Screen elixir read below the regeneration model on at "
                "least one frame; both are lower bounds, and the model "
                "value was kept."
            )
        if self._pending is not None and elapsed is not None:
            recorded = self._pending.recorded_elapsed
            if (
                recorded is not None
                and elapsed - recorded > self.intent_timeout + 1e-9
            ):
                self._pending = None
                self._unconfirmed_intents += 1
                self._note(
                    "A play intent was not confirmed on screen before the "
                    "timeout; no spend was recorded for it."
                )
        self._sync_opponent(state, elapsed, dt)
        return self.snapshot()

    def record_intent(self, state: State, play: object) -> None:
        """Remember the play the policy just returned so its spend and cycle
        rotation are confirmed on the next observed frame."""
        if not self._in_battle:
            self.observe(state)
        hand_index = getattr(play, "hand_index", None)
        if not isinstance(hand_index, int) or not (
            0 <= hand_index < HAND_SIZE
        ):
            return
        cards = list(state.cards)
        if len(cards) <= hand_index + 1:
            return
        card = cards[hand_index + 1]
        if card is None:
            return
        if self._pending is not None:
            self._unconfirmed_intents += 1
            self._note(
                "A newer play intent replaced an unconfirmed earlier "
                "intent; no spend was recorded for the earlier one."
            )
        self._pending = _PendingIntent(
            card=card.name,
            hand_index=hand_index,
            cost=_card_cost(card),
            recorded_elapsed=(
                self._elapsed if self._elapsed_currently_known else None
            ),
        )

    def plan_spending(
        self, spends: Sequence[Spend], duration: float
    ) -> tuple[SpendingPlan, tuple[str, ...]]:
        """Project a spending schedule with the same per-battle state."""
        notes: list[str] = []
        if not self._in_battle or self._observed_elixir is None:
            notes.append(
                "Economy tracker has no live battle reading; the spending "
                "plan uses the model's starting elixir."
            )
            start = float(self.model.starting_elixir)
            elapsed = 0.0
        else:
            start = self.elixir_lower_bound
            if self._elapsed is None or not self._elapsed_currently_known:
                if self._elapsed is None:
                    elapsed = 0.0
                    notes.append(
                        "Battle timer not read; the spending plan assumes "
                        "elapsed 0.0 (first elixir phase)."
                    )
                else:
                    elapsed = self._elapsed
                    notes.append(
                        "Battle timer is not currently readable; the "
                        "spending plan uses the last known elapsed time."
                    )
            else:
                elapsed = self._elapsed
            if self._timer_gap:
                notes.append(
                    "Battle timer was unread on some earlier frames; "
                    "regeneration planning uses the model's phase rates from "
                    "the current elapsed time."
                )
            if start < self.model.max_elixir:
                notes.append(
                    "Spending plan starts from the tracked lower bound "
                    f"{start:.2f} elixir; unread fractional elixir may "
                    "allow slightly earlier plays."
                )
        plan = simulate_spending(
            self.model,
            start_elixir=start,
            elapsed_start=elapsed,
            duration=duration,
            spends=list(spends),
        )
        return plan, tuple(notes)

    def _cycle_snapshot(self) -> dict[str, object]:
        queue = self._queue
        if queue is None or len(queue) != CYCLE_SIZE:
            return {
                "known": False,
                "queue": None,
                "hand": [],
                "next": None,
                "rest": [],
                "next_after_play": None,
                "unknown_slots": list(range(CYCLE_SIZE)),
            }
        known = (
            all(card is not None for card in queue)
            and len(set(queue)) == CYCLE_SIZE
        )
        return {
            "known": known,
            "queue": list(queue),
            "hand": list(queue[:HAND_SIZE]),
            "next": queue[HAND_SIZE],
            "rest": list(queue[HAND_SIZE + 1 :]),
            "next_after_play": queue[HAND_SIZE + 1],
            "unknown_slots": [
                index for index, card in enumerate(queue) if card is None
            ],
        }

    def opponent_read(self) -> OpponentRead | None:
        """Return the opponent belief for strategic decisions.

        Returns ``None`` outside a battle or before the tracker has seen the
        opponent's card list. All values remain estimates or intervals; the
        assumptions and limitations travel with the read.
        """
        if not self._in_battle or not self._opponent_initialized:
            return None
        elapsed = self._elapsed
        elixir_low = elixir_high = None
        elixir_exact = None
        waste_low = waste_high = None
        if elapsed is not None:
            elixir_low, elixir_high = self._opponent.elixir_estimate(elapsed)
            elixir_exact = self._opponent.elixir_exact(elapsed)
            waste_low, waste_high = self._opponent.waste_estimate(elapsed)
        deck = self._opponent.deck
        deck_known = len(deck)
        deck_complete = deck_known == CYCLE_SIZE
        plays_observed = sum(1 for p in self._opponent.plays if p.observed)
        confidence = 0.0
        if elapsed is not None:
            confidence = 0.25
            if plays_observed:
                confidence += 0.25
            confidence += 0.25 * (deck_known / CYCLE_SIZE)
            if deck_complete:
                confidence += 0.25
        in_hand: list[str] = []
        cooling_down: list[tuple[str, int]] = []
        for card in deck:
            availability = self._opponent.card_availability(card)
            if availability.status is AvailabilityStatus.IN_HAND:
                in_hand.append(card)
            elif (
                availability.status is AvailabilityStatus.COOLING_DOWN
                and availability.plays_until_available is not None
            ):
                cooling_down.append((card, availability.plays_until_available))
        assumptions = (
            (
                "Opponent elixir is a single ledger value: starting elixir "
                "plus game-data regeneration capped at 10, minus each "
                "observed play's cost. Spend the ledger could not place is "
                "reported separately as uncertainty_elixir; when it is 0 the "
                "number is exact."
            ),
            (
                "Opponent elixir is also kept as an interval for callers that "
                "want a conservative bound: the high bound assumes only "
                "observed plays; the low bound subtracts the unseen spend "
                "budget and timing uncertainty."
            ),
            (
                "Opponent card availability is inferred from observed plays "
                "since the card was last seen: four other plays cycle it back "
                "into the hand; cards never seen, including unidentified "
                "spells, stay unknown."
            ),
            (
                "Opponent confidence is a heuristic observability score: 0.25 "
                "for a readable timer, 0.25 when play timings are observed, up "
                "to 0.25 for known deck fraction and 0.25 for a complete "
                "eight-card deck; it is not a win probability."
            ),
        )
        limitations: list[str] = []
        if elapsed is None:
            limitations.append(
                "Battle timer not read; no opponent elixir bound or confidence "
                "estimate is available."
            )
        if not deck_complete:
            limitations.append(
                f"Opponent deck is incomplete ({deck_known} of {CYCLE_SIZE} "
                "cards seen); unseen cards and spells have unknown cycle "
                "positions."
            )
        if not plays_observed:
            limitations.append(
                "No opponent play timings observed yet; opponent elixir "
                "remains the starting assumption."
            )
        if self._opponent.timing_uncertainty > 0:
            limitations.append(
                "Opponent plays are timestamped at the frame they were first "
                "seen; timing uncertainty is included in the opponent elixir "
                "lower bound."
            )
        return OpponentRead(
            elapsed=elapsed,
            elixir_low=elixir_low,
            elixir_high=elixir_high,
            waste_low=waste_low,
            waste_high=waste_high,
            deck=tuple(deck),
            deck_known_count=deck_known,
            deck_complete=deck_complete,
            plays_observed=plays_observed,
            timing_uncertainty=self._opponent.timing_uncertainty,
            unseen_cost_budget=self._opponent.unseen_cost_budget,
            in_hand=tuple(in_hand),
            cooling_down=tuple(cooling_down),
            confidence=confidence,
            assumptions=assumptions,
            limitations=tuple(limitations),
            elixir_exact=elixir_exact,
            uncertainty_elixir=self._opponent.elixir_uncertainty(),
            last_event_lag_ms=self._opponent.last_event_lag_ms,
        )

    def _opponent_snapshot(self) -> dict[str, object]:
        elapsed = self._elapsed
        availability = []
        for card in self._opponent.deck:
            item = self._opponent.card_availability(card)
            availability.append(
                {
                    "card": item.card,
                    "status": item.status.value,
                    "plays_until_available": item.plays_until_available,
                    "probability_in_hand": item.probability_in_hand,
                    "explanation": item.explanation,
                }
            )
        elixir_low = elixir_high = None
        elixir_exact = None
        waste_low = waste_high = None
        if elapsed is not None:
            low, high = self._opponent.elixir_estimate(elapsed)
            elixir_low = round(low, 3)
            elixir_high = round(high, 3)
            elixir_exact = round(self._opponent.elixir_exact(elapsed), 3)
            w_low, w_high = self._opponent.waste_estimate(elapsed)
            waste_low = round(w_low, 3)
            waste_high = round(w_high, 3)
        return {
            "deck": list(self._opponent.deck),
            "deck_known_count": len(self._opponent.deck),
            "deck_complete": len(self._opponent.deck) == CYCLE_SIZE,
            "cards_seen": list(self._seen_opponent),
            "elixir_exact": elixir_exact,
            "uncertainty_elixir": round(
                self._opponent.elixir_uncertainty(), 3
            ),
            "last_event_lag_ms": round(self._opponent.last_event_lag_ms, 1),
            "elixir_low": elixir_low,
            "elixir_high": elixir_high,
            "waste_low": waste_low,
            "waste_high": waste_high,
            "unseen_cost_budget": round(self._opponent.unseen_cost_budget, 3),
            "timing_uncertainty": round(self._opponent.timing_uncertainty, 3),
            "availability": availability,
            "hand_size_probability": {
                card: self._opponent.hand_size_probability(card)
                for card in self._opponent.deck
            },
            "plays": [
                {
                    "card": play.card,
                    "elapsed": round(play.elapsed, 3),
                    "cost": play.cost,
                    "observed": play.observed,
                }
                for play in self._opponent.plays
            ],
            "estimated_from_elapsed": (
                None if elapsed is None else round(elapsed, 3)
            ),
        }

    def snapshot(self) -> dict[str, object]:
        """JSON-friendly view of own economy/cycle and opponent beliefs."""
        elapsed = self._elapsed
        own_elixir = (
            round(self.elixir_lower_bound, 3)
            if self._observed_elixir is not None
            else None
        )
        limitations = list(self._runtime_limitations)
        if not self._in_battle:
            limitations.append(
                "Economy tracker is not in a battle; no elixir or cycle is "
                "currently tracked."
            )
        if self._opponent_initialized:
            opponent = self._opponent_snapshot()
            if len(self._opponent.deck) < CYCLE_SIZE:
                limitations.append(
                    "Opponent deck is incomplete ("
                    f"{len(self._opponent.deck)} of {CYCLE_SIZE} cards seen); "
                    "unseen cards and spells have unknown cycle positions."
                )
            if not self._opponent.plays:
                limitations.append(
                    "No opponent play timings observed yet; opponent elixir "
                    "and waste remain starting assumptions."
                )
            if self._opponent.timing_uncertainty > 0:
                limitations.append(
                    "Opponent plays are timestamped at the frame they were "
                    "first seen; timing uncertainty is included in the "
                    "opponent elixir lower bound."
                )
        else:
            opponent = self._opponent_snapshot()
            opponent["elixir_exact"] = None
            opponent["elixir_low"] = None
            opponent["elixir_high"] = None
            opponent["waste_low"] = None
            opponent["waste_high"] = None
        assumptions = [
            (
                "Own elixir starts from the screen's integer lower bound; "
                "unread fractional elixir makes the tracked value a "
                "conservative lower bound."
            ),
            (
                "Own regeneration integrates game_data elixir phase rates "
                "across phase boundaries and reports overflow at the "
                "capacity cap as waste."
            ),
            (
                "Opponent elixir is a single ledger value: starting elixir "
                "plus game-data regeneration capped at 10, minus each "
                "observed play's cost. Spend the ledger could not place is "
                "reported separately as uncertainty_elixir; when it is 0 "
                "the number is exact."
            ),
            (
                "Opponent elixir is also kept as an uncertainty interval for "
                "callers that want a conservative bound: the high bound "
                "assumes only observed plays; the low bound subtracts the "
                "unseen spend budget and timing uncertainty."
            ),
            (
                "Opponent waste is an estimated interval: the high bound "
                "assumes no unobserved spending and the low bound spends "
                "the unseen budget as early as possible."
            ),
            (
                "Own spends are subtracted when the screen shows the hand "
                "change; the observation frame is the spend-timing "
                "resolution."
            ),
        ]
        return {
            "battle_id": self._battle_id,
            "in_battle": self._in_battle,
            "timer_known": self.timer_known,
            "elapsed": None if elapsed is None else round(elapsed, 3),
            "own": {
                "elixir": own_elixir,
                "screen_elixir": self._observed_elixir,
                "model_elixir": (
                    None
                    if self._model_elixir is None
                    else round(self._model_elixir, 3)
                ),
                "spent": round(self._spent, 3),
                "regenerated": round(self._regenerated, 3),
                "wasted": round(self._wasted, 3),
                "plays": [play.to_dict() for play in self._plays],
                "cycle": self._cycle_snapshot(),
                "corrections": {
                    "screen_raises": self._screen_raises,
                    "screen_low_reads": self._screen_low_reads,
                    "stale_screen_reads": self._stale_screen_reads,
                    "cycle_mismatches": self._cycle_mismatches,
                    "unconfirmed_intents": self._unconfirmed_intents,
                },
            },
            "opponent": opponent,
            "commitment": (
                None
                if self._commitment is None
                else self._commitment.to_dict()
            ),
            "assumptions": assumptions,
            "limitations": list(dict.fromkeys(limitations)),
        }


__all__ = [
    "AvailabilityStatus",
    "BattleEconomy",
    "CardAvailability",
    "CycleState",
    "ElixirModel",
    "ElixirPhase",
    "OpponentBelief",
    "OpponentPlay",
    "OpponentRead",
    "OwnCycle",
    "OwnPlayRecord",
    "PlanCommitment",
    "Spend",
    "SpendingPlan",
    "next_hand",
    "simulate_spending",
]

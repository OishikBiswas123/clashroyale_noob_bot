"""Elixir timelines, spending plans and card-cycle beliefs.

Elixir values from the live screen are integers, so an unread fraction is
kept as a known lower bound. Opponent elixir is never displayed: it is
represented as an interval with explicit assumptions, not as a fact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from clashroyale_noob_bot.game import game_data

if TYPE_CHECKING:
    from clashroyale_noob_bot.game.cards import Card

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
    _last_elapsed: float = 0.0

    def __post_init__(self) -> None:
        if len(self.deck) > CYCLE_SIZE or len(set(self.deck)) != len(
            self.deck
        ):
            raise ValueError("deck must contain at most 8 distinct cards")

    def record_play(self, play: OpponentPlay) -> None:
        self.plays.append(play)
        self._last_elapsed = max(self._last_elapsed, play.elapsed)

    def elixir_estimate(self, elapsed: float) -> tuple[float, float]:
        """Estimated opponent elixir interval [low, high] at ``elapsed``.

        Starts at the known battle starting elixir. Observed spends subtract
        from the trajectory; up to ``unseen_cost_budget`` additional elixir
        may have been spent on unseen cards, giving the lower bound.
        """
        if elapsed < 0:
            raise ValueError("elapsed time must be non-negative")
        current = float(self.model.starting_elixir)
        cursor = 0.0
        low_extra = self.unseen_cost_budget + sum(
            p.cost for p in self.plays if not p.observed
        )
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
        low = max(0.0, current - low_extra)
        return (low, high)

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

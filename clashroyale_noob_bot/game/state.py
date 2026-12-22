from dataclasses import field

from pydantic.dataclasses import dataclass

from clashroyale_noob_bot.game.cards import Card
from clashroyale_noob_bot.game.events import SpellCast
from clashroyale_noob_bot.game.screens import ButtonDetection, ScreenName
from clashroyale_noob_bot.game.timer import Timer
from clashroyale_noob_bot.game.towers import Towers
from clashroyale_noob_bot.game.units import UnitDetection


@dataclass
class State:
    allies: list[UnitDetection]
    enemies: list[UnitDetection]
    # 0 to 10.
    elixir: int
    towers: Towers
    timer: Timer
    # Five cards: the next card, then the four in hand. None is an empty
    # slot.
    cards: list[Card | None]
    # Playable hand positions (0-3). Hand position i is cards[i + 1].
    ready: list[int]
    screen: ScreenName
    # The opponent's cards seen this battle, from the units they put down
    # and confirmed spells, in the order they were first seen.
    opponent_cards: list[Card] = field(default_factory=list)
    # UI buttons detected outside a battle, in normalised [0, 1] coordinates.
    buttons: list[ButtonDetection] = field(default_factory=list)
    # Spell casts seen on this frame only (not cumulative): the economy
    # debits each one once.
    events: list[SpellCast] = field(default_factory=list)
    # Whether each hand card (cards[1:5]) is in evolved form. Index i
    # corresponds to cards[i + 1]. None/False means not evolved or unknown.
    evo_active: list[bool] = field(default_factory=list)
    # The sequence number of the source frame this state was read from.
    capture_seq: int = 0
    # The device's reported capture time for the source frame, in seconds
    # (monotonic clock on the device).
    capture_ts: float = 0.0

"""Events in the arena that leave no unit to track.

Spells (Fireball, Arrows, Zap, Rocket, Log, ...) are cast, do their damage
through a visual effect and vanish. The unit model has no channel for
them, so they are read from the frame's sudden area effect plus their
damage signature (a tower's HP dropping by the spell's crown-tower damage)
and reported here.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SpellCast:
    """One spell cast (or spell-like area effect) seen on a frame.

    ``side`` is who cast it: ``enemy`` casts land on our half, ``ally``
    casts on theirs. ``card`` is the identified spell, or None when the
    effect couldn't be narrowed to one card (then ``candidates`` lists the
    cards consistent with the evidence). ``cost`` is the elixir the cast
    costs, when known, so the economy ledger can debit it.
    """

    side: Literal["ally", "enemy"]
    tile_x: int
    tile_y: int
    card: str | None = None
    cost: float | None = None
    radius: float | None = None
    confidence: float = 0.0
    basis: str = ""
    elapsed: float | None = None
    candidates: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "spell",
            "side": self.side,
            "card": self.card,
            "cost": self.cost,
            "tile_x": self.tile_x,
            "tile_y": self.tile_y,
            "radius": None if self.radius is None else round(self.radius, 2),
            "confidence": round(self.confidence, 3),
            "basis": self.basis,
            "elapsed": None
            if self.elapsed is None
            else round(self.elapsed, 3),
            "candidates": list(self.candidates),
        }

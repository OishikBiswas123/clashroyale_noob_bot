"""Find spell casts in the arena from their area effect and damage.

The unit model has no channel for spells: a Fireball, Arrows or Zap is a
sudden area effect (VFX) that damages towers and troops and vanishes. This
detector finds those effects locally, every frame, without a network call:

1. **Area effect**: the mean absolute frame difference over the arena is
   reduced to the 18 x 32 tile grid. Tiles changing sharply form connected
   blobs; a blob big enough to be a spell (not a troop deployment flash) is
   a cast candidate.
2. **Evidence while it is open**: a tower's HP dropping on the blob's side
   gives the spell's crown-tower damage (game HP), and units vanishing
   around the blob confirms damage. The cast stays open for a couple of
   frames so a tower HP reading that lands a frame after the effect is
   attributed to it.
3. **Identification**: every spell in the game data is scored against the
   observed effect radius, the crown-tower damage at the tower's level and
   the cast's elixir cost. A clear winner names the card; otherwise the
   cast is reported unnamed with its candidates, so the elixir ledger can
   carry the unknown spend as uncertainty instead of guessing.

Each cast is emitted exactly once (a short cooldown stops one lasting
effect from being counted twice). The result travels in ``State.events``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import cv2
import numpy as np

from clashroyale_noob_bot.constants.screenshot import UNIT_VIEW_BOX
from clashroyale_noob_bot.game import game_data
from clashroyale_noob_bot.game.events import SpellCast

if TYPE_CHECKING:
    from clashroyale_noob_bot.game.towers import Towers
    from clashroyale_noob_bot.game.units import UnitDetection

ROWS, COLS = 32, 18
# The arena crop, as (left, top, right, bottom) in the 368 x 652 screenshot.
ARENA_BOX = UNIT_VIEW_BOX


# Where each tower stands, in the bot's tile coordinates (y grows toward the
# enemy side), to attribute a tower HP drop to the nearest effect.
TOWER_POSITIONS: dict[str, tuple[float, float]] = {
    "left_ally_princess": (3.5, 6.5),
    "right_ally_princess": (14.5, 6.5),
    "ally_king": (9.0, 3.0),
    "left_enemy_princess": (3.5, 25.5),
    "right_enemy_princess": (14.5, 25.5),
    "enemy_king": (9.0, 29.0),
}


@dataclass(frozen=True)
class _SpellLevel:
    level: int
    damage: float | None
    crown_tower_damage: float | None


@dataclass(frozen=True)
class SpellInfo:
    name: str
    cost: float
    radius: float
    levels: tuple[_SpellLevel, ...]


@cache
def spell_catalog() -> tuple[SpellInfo, ...]:
    """Every spell with an effect radius in the game data, with its damage
    and crown-tower damage at each level it can be played at."""
    raw = game_data.data()["cards"]
    spells: list[SpellInfo] = []
    lowest_level = 1
    highest_level = game_data.max_level()
    for name in sorted(raw):
        entry = raw[name]
        spell = entry.get("spell")
        if not isinstance(spell, dict) or spell.get("radius") is None:
            continue
        levels: list[_SpellLevel] = []
        for level in range(lowest_level, highest_level + 1):
            try:
                stats = game_data.card_stats(name, level).get("spell") or {}
            except game_data.BadLevel:
                continue
            damage = stats.get("damage")
            crown = stats.get("crown_tower_damage")
            levels.append(
                _SpellLevel(
                    level=level,
                    damage=None if damage is None else float(damage),
                    crown_tower_damage=None if crown is None else float(crown),
                )
            )
        if not levels:
            continue
        spells.append(
            SpellInfo(
                name=name,
                cost=float(entry.get("cost", 0)),
                radius=float(spell["radius"]),
                levels=tuple(levels),
            )
        )
    return tuple(spells)


@dataclass
class _Blob:
    tile_x: float
    tile_y: float
    radius: float
    area: int
    strength: float


@dataclass
class _OpenCast:
    """A cast candidate still collecting evidence before being emitted."""

    side: str
    tile_x: float
    tile_y: float
    radius: float
    first_frame: int
    frames: int
    strength: float
    tower_damage: float | None = None
    tower_level: int | None = None
    tower_kind: str | None = None
    unit_deaths: int = 0

    @property
    def key(self) -> tuple[float, float]:
        return (self.tile_x, self.tile_y)


@dataclass(frozen=True)
class _RecentCast:
    tile_x: float
    tile_y: float
    radius: float
    frame: int


class SpellDetector:
    """Detects spell casts from frame-to-frame area effects and their
    damage signature. Call ``reset`` between battles."""

    # Tile is "changed" when its mean absolute RGB difference exceeds this
    # (0-255 scale). A spell flash is far brighter than troop movement or
    # walking animation; raised to avoid noise if needed.
    TILE_DIFF = 26.0
    # An effect blob must cover at least this many tiles (a troop deployment
    # flash is ~1 tile; the smallest damaging spell, Barbarian Barrel, has
    # radius 1.3 = ~5 tiles) and at most this many (very large effects can
    # be wave spells filling the screen).
    MIN_BLOB_TILES = 3.0
    MAX_BLOB_TILES = 120.0
    # Frames to keep a cast open so tower HP / unit deaths that follow the
    # visual effect by a frame are attributed to it.
    CONFIRM_FRAMES = 3
    # Frames during which a re-detected blob near an already emitted cast
    # is the same lasting effect, not a new cast.
    COOLDOWN_FRAMES = 6
    # A tower HP drop counts when a blob's centre is within the effect
    # radius plus this many tiles of the tower.
    TOWER_REACH_TILES = 2.5
    # Identification tolerances.
    RADIUS_TOLERANCE = 1.1
    DAMAGE_TOLERANCE = 0.24

    def __init__(self) -> None:
        self._frame = 0
        self._prev_arena: np.ndarray | None = None
        self._prev_towers: Towers | None = None
        self._prev_ally_units: list[UnitDetection] = []
        self._prev_enemy_units: list[UnitDetection] = []
        self._open: list[_OpenCast] = []
        self._recent: list[_RecentCast] = []

    def reset(self) -> None:
        """Forget the previous frame and any open cast, for a new battle."""
        self._frame = 0
        self._prev_arena = None
        self._prev_towers = None
        self._prev_ally_units = []
        self._prev_enemy_units = []
        self._open = []
        self._recent = []

    # -- geometry ---------------------------------------------------------
    @staticmethod
    def _arena(image: np.ndarray) -> np.ndarray:
        left, top, right, bottom = ARENA_BOX
        return np.asarray(image[top:bottom, left:right], dtype=np.float32)

    @staticmethod
    def _tile_of(col: float, row: float) -> tuple[float, float]:
        """Continuous tile coordinates of a point in model grid space
        (col, row from the arena's top-left), in the bot's coordinates
        (y grows toward the enemy side)."""
        return col, ROWS - row

    def _blobs(self, arena: np.ndarray) -> list[_Blob]:
        if self._prev_arena is None:
            return []
        diff = np.abs(arena - self._prev_arena).mean(axis=2)
        # Mean change per tile, as a ROWS x COLS grid (model rows).
        tiles = cv2.resize(diff, (COLS, ROWS), interpolation=cv2.INTER_AREA)
        hot = (tiles >= self.TILE_DIFF).astype(np.uint8)
        if not hot.any():
            return []
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            hot, connectivity=8
        )
        blobs: list[_Blob] = []
        for label in range(1, count):
            area = float(stats[label, cv2.CC_STAT_AREA])
            if area < self.MIN_BLOB_TILES or area > self.MAX_BLOB_TILES:
                continue
            cx, cy = centroids[label]
            # Centroids are (col, row) in the tile grid.
            tile_x, tile_y = self._tile_of(cx, cy)
            radius = math.sqrt(area / math.pi)
            mask = labels == label
            strength = float(tiles[mask].mean()) / 255.0
            blobs.append(_Blob(tile_x, tile_y, radius, int(area), strength))
        return blobs

    @staticmethod
    def _unit_tile(unit: UnitDetection) -> tuple[float, float]:
        return float(unit.position.tile_x), float(unit.position.tile_y)

    def _deaths_near(
        self,
        previous: list[UnitDetection],
        current: list[UnitDetection],
        tile_x: float,
        tile_y: float,
        radius: float,
    ) -> int:
        """Previous units that vanished within the effect's reach."""
        current_tiles = [self._unit_tile(unit) for unit in current]
        reach = max(radius, 1.0) + 0.75
        deaths = 0
        for unit in previous:
            ux, uy = self._unit_tile(unit)
            if math.hypot(ux - tile_x, uy - tile_y) > reach:
                continue
            if any(
                math.hypot(ux - cx, uy - cy) <= 1.0 for cx, cy in current_tiles
            ):
                continue
            deaths += 1
        return deaths

    @staticmethod
    def _tower_drops(prev: Towers | None, curr: Towers) -> dict[str, float]:
        """Towers whose HP dropped this frame, as name -> damage (HP)."""
        drops: dict[str, float] = {}
        if prev is None:
            return drops
        for name, before in prev.items():
            after = getattr(curr, name)
            if not math.isfinite(before.hp) or not math.isfinite(after.hp):
                continue
            damage = before.hp - after.hp
            if damage > 0.5:
                drops[name] = damage
        return drops

    @staticmethod
    def _side_of(tile_y: float) -> str:
        # Effects on our half are the opponent's casts; on theirs, ours.
        return "enemy" if tile_y <= 16.0 else "ally"

    # -- identification ---------------------------------------------------
    @staticmethod
    def _attribute_tower(
        cast: _OpenCast,
        drops: dict[str, float],
        towers: Towers,
    ) -> None:
        """Attach the strongest tower HP drop on the cast's side, if the
        tower is within the effect's reach. The drop is consumed so another
        open cast can't also claim it."""
        best: tuple[float, float, str] | None = None
        for name, damage in drops.items():
            is_ally_tower = "ally" in name
            if is_ally_tower != (cast.side == "enemy"):
                continue
            pos = TOWER_POSITIONS.get(name)
            if pos is None:
                continue
            distance = math.hypot(pos[0] - cast.tile_x, pos[1] - cast.tile_y)
            if (
                distance
                > max(cast.radius, 1.5) + SpellDetector.TOWER_REACH_TILES
            ):
                continue
            if best is None or damage > best[0]:
                best = (damage, distance, name)
        if best is None:
            return
        damage, _, name = best
        drops.pop(name, None)
        tower = getattr(towers, name)
        kind = "king" if "king" in name else "princess"
        level = tower.level if tower.level and tower.level > 0 else None
        if cast.tower_damage is None or damage > cast.tower_damage:
            cast.tower_damage = damage
        cast.tower_kind = kind
        cast.tower_level = level

    def _identify(
        self, cast: _OpenCast, elapsed: float | None
    ) -> dict[str, object]:
        """Name the spell from radius, tower damage and level, or return
        the candidate list."""
        radius = float(cast.radius)
        tower_damage = cast.tower_damage
        tower_level = cast.tower_level
        scored: list[tuple[float, SpellInfo, float]] = []
        for spell in spell_catalog():
            radius_error = abs(spell.radius - radius)
            if radius_error > self.RADIUS_TOLERANCE + 0.2 * spell.radius:
                continue
            radius_penalty = radius_error / max(spell.radius, 0.5)
            score = 0.5 * radius_penalty
            if tower_damage is not None:
                best: tuple[float, float] | None = None
                for entry in spell.levels:
                    if entry.crown_tower_damage is None:
                        continue
                    if entry.crown_tower_damage <= 0:
                        continue
                    if not (
                        1.0 <= entry.level <= 20
                    ):  # levels outside play are noise
                        continue
                    relative = abs(
                        entry.crown_tower_damage - tower_damage
                    ) / max(tower_damage, 1.0)
                    level_gap = (
                        abs(entry.level - tower_level)
                        if tower_level is not None
                        else 0.0
                    )
                    candidate_score = relative + 0.03 * level_gap
                    if best is None or candidate_score < best[0]:
                        best = (candidate_score, relative)
                if best is None or best[1] > self.DAMAGE_TOLERANCE:
                    continue
                score += 2.0 * best[0]
            score += 0.05 * spell.cost / 6.0
            scored.append((score, spell, radius_penalty))
        scored.sort(key=lambda item: item[0])
        if not scored:
            return {
                "card": None,
                "candidates": (),
                "cost": None,
                "confidence": 0.45 if tower_damage is not None else 0.25,
                "basis": (
                    "vfx+tower_damage_unknown"
                    if tower_damage is not None
                    else "vfx_only"
                ),
            }
        best_score, best_spell, _ = scored[0]
        candidates = tuple(spell.name for _, spell, _ in scored[:4])
        if tower_damage is not None:
            # A clear winner on crown-tower damage + radius.
            if len(scored) == 1 or scored[1][0] > best_score * 1.2 + 0.03:
                return {
                    "card": best_spell.name,
                    "candidates": (best_spell.name,),
                    "cost": best_spell.cost,
                    "confidence": 0.9 if best_score < 0.3 else 0.78,
                    "basis": "vfx+tower_damage",
                }
            return {
                "card": None,
                "candidates": candidates,
                "cost": None,
                "confidence": 0.5,
                "basis": "vfx+tower_damage_ambiguous",
            }
        # No tower hit: only the effect radius (and any nearby unit deaths).
        if len(scored) == 1 and cast.unit_deaths >= 1:
            return {
                "card": best_spell.name,
                "candidates": (best_spell.name,),
                "cost": best_spell.cost,
                "confidence": 0.6,
                "basis": "vfx+unit_deaths",
            }
        return {
            "card": None,
            "candidates": candidates,
            "cost": None,
            "confidence": 0.35 if cast.unit_deaths else 0.28,
            "basis": "vfx_only",
        }

    def _emit(self, cast: _OpenCast, elapsed: float | None) -> SpellCast:
        identity = self._identify(cast, elapsed)
        nodeath = cast.tower_damage is not None or cast.unit_deaths > 0
        confidence = float(identity["confidence"])
        if not nodeath:
            # A big flash with no damage and no candidate is far more likely
            # a deployment or ability effect than a spell: lower confidence.
            confidence = min(confidence, 0.3)
        card = identity["card"]
        cost = identity["cost"]
        tile_x = int(np.clip(round(cast.tile_x), 0, COLS - 1))
        tile_y = int(np.clip(round(cast.tile_y), 0, ROWS - 1))
        return SpellCast(
            side="enemy" if cast.side == "enemy" else "ally",
            tile_x=tile_x,
            tile_y=tile_y,
            card=str(card) if card is not None else None,
            cost=float(cost) if cost is not None else None,
            radius=round(float(cast.radius), 2),
            confidence=round(confidence, 3),
            basis=str(identity["basis"]),
            elapsed=elapsed,
            candidates=tuple(identity["candidates"]),
        )

    # -- main entry -------------------------------------------------------
    def observe(
        self,
        image: np.ndarray,
        *,
        towers: Towers,
        allies: list[UnitDetection],
        enemies: list[UnitDetection],
        elapsed: float | None = None,
    ) -> list[SpellCast]:
        """Look at one battle frame. Returns the spell casts confirmed on
        this frame (each at most once)."""
        self._frame += 1
        arena = self._arena(image)
        blobs = self._blobs(arena)
        drops = self._tower_drops(self._prev_towers, towers)
        events: list[SpellCast] = []

        # Forget expired cooldown entries.
        self._recent = [
            recent
            for recent in self._recent
            if self._frame - recent.frame <= self.COOLDOWN_FRAMES
        ]
        remaining_drops = dict(drops)
        touched_ids: set[int] = set()

        for blob in blobs:
            # Blobs are already in the bot's tile coordinates (y grows
            # toward the enemy side).
            tile_x, tile_y_bot = blob.tile_x, blob.tile_y
            side = self._side_of(tile_y_bot)
            if any(
                math.hypot(tile_x - recent.tile_x, tile_y_bot - recent.tile_y)
                <= max(blob.radius, recent.radius) + 1.5
                for recent in self._recent
            ):
                continue
            matched = None
            for cast in self._open:
                if (
                    math.hypot(tile_x - cast.tile_x, tile_y_bot - cast.tile_y)
                    <= max(blob.radius, cast.radius) + 1.5
                ):
                    matched = cast
                    break
            if matched is None:
                matched = _OpenCast(
                    side=side,
                    tile_x=tile_x,
                    tile_y=tile_y_bot,
                    radius=blob.radius,
                    first_frame=self._frame,
                    frames=1,
                    strength=blob.strength,
                )
                self._open.append(matched)
            else:
                matched.frames += 1
                matched.radius = max(matched.radius, blob.radius)
                matched.strength = max(matched.strength, blob.strength)
            touched_ids.add(id(matched))
            self._attribute_tower(matched, remaining_drops, towers)
            prev_side = (
                self._prev_ally_units
                if side == "enemy"
                else self._prev_enemy_units
            )
            cur_side = allies if side == "enemy" else enemies
            deaths = self._deaths_near(
                prev_side, cur_side, tile_x, tile_y_bot, matched.radius
            )
            matched.unit_deaths = max(matched.unit_deaths, deaths)

        # A tower hit or unit deaths can land a frame after the visual
        # effect: attribute them to open casts even if no blob is visible
        # on this frame.
        for cast in self._open:
            if id(cast) not in touched_ids:
                self._attribute_tower(cast, remaining_drops, towers)
                prev_side = (
                    self._prev_ally_units
                    if cast.side == "enemy"
                    else self._prev_enemy_units
                )
                cur_side = allies if cast.side == "enemy" else enemies
                deaths = self._deaths_near(
                    prev_side, cur_side, cast.tile_x, cast.tile_y, cast.radius
                )
                cast.unit_deaths = max(cast.unit_deaths, deaths)

        # Emit casts that collected enough evidence or waited long enough.
        remaining: list[_OpenCast] = []
        for cast in self._open:
            age = self._frame - cast.first_frame
            has_damage = cast.tower_damage is not None or cast.unit_deaths > 0
            ready = (
                age >= self.CONFIRM_FRAMES - 1
                or (has_damage and age >= 1)
                or age >= self.CONFIRM_FRAMES + 1
            )
            if not ready:
                remaining.append(cast)
                continue
            emitted = self._emit(cast, elapsed)
            # Only effects with some confirmation become events; a faint
            # flash with no damage, no named spell and weak shape is noise.
            if (
                cast.tower_damage is None
                and cast.unit_deaths == 0
                and emitted.card is None
            ):
                continue
            events.append(emitted)
            self._recent.append(
                _RecentCast(cast.tile_x, cast.tile_y, cast.radius, self._frame)
            )
        self._open = remaining

        self._prev_arena = arena
        self._prev_towers = towers
        self._prev_ally_units = list(allies)
        self._prev_enemy_units = list(enemies)
        return events


__all__ = ["SpellCast", "SpellDetector", "SpellInfo", "spell_catalog"]

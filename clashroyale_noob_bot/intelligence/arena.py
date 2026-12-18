"""Continuous arena geometry on top of the existing calibrated tile grid.

Coordinates are logical arena tiles: x runs left to right from 0 to 18, y
runs from our baseline at 0 to the opponent's baseline at 32. Tile (i, j)
covers [i, i + 1] x [j, j + 1], so its centre is (i + 0.5, j + 0.5). This
separates game geometry from screenshot and device pixels, which are only
used when converting a logical point into a tap.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from math import hypot, sqrt

from clashroyale_noob_bot.constants import device_screen as screen

WIDTH = float(screen.N_WIDE_TILES)
HEIGHT = float(2 * screen.N_HEIGHT_TILES + 2)
RIVER_BOTTOM = float(screen.N_HEIGHT_TILES)
RIVER_TOP = float(screen.N_HEIGHT_TILES + 2)
ALLY_HALF_TOP = RIVER_BOTTOM
ENEMY_HALF_BOTTOM = RIVER_TOP

# Bridge centres and half-widths in tiles. The playable bridge/reach tiles in
# constants/device_screen.py sit at columns 3 and 14; the half-width is a
# calibrated approximation for collision and pathing, not a game-file value.
BRIDGE_CENTRES = (3.5, 14.5)
BRIDGE_HALF_WIDTH = 1.0

GRID_RESOLUTION = 0.5

# Tower centres are the points the project's existing TOWER_TILES footprints
# were derived from. Ally towers are at the bottom; enemy towers mirror them.
TOWER_CENTRES: dict[str, tuple[float, float]] = {
    "left_ally_princess": (3.5, 6.5),
    "right_ally_princess": (14.5, 6.5),
    "ally_king": (9.0, 3.0),
    "left_enemy_princess": (3.5, 25.5),
    "right_enemy_princess": (14.5, 25.5),
    "enemy_king": (9.0, 29.0),
}
TOWER_SIDES: dict[str, str] = {
    "left_ally_princess": "ally",
    "right_ally_princess": "ally",
    "ally_king": "ally",
    "left_enemy_princess": "enemy",
    "right_enemy_princess": "enemy",
    "enemy_king": "enemy",
}
TOWER_FOOTPRINTS: dict[str, tuple[float, float, float, float]] = {
    name: (
        float(bounds[0]),
        float(bounds[1]),
        float(bounds[2] + 1),
        float(bounds[3] + 1),
    )
    for name, bounds in screen.TOWER_TILES.items()
}
TOWER_RADIUS: dict[str, float] = {
    "king": 1.0,
    "princess": 0.75,
}

Point = tuple[float, float]


@dataclass(frozen=True)
class PlacementCandidate:
    tile_x: int
    tile_y: int
    point: Point
    reason: str


def tile_centre(tile_x: int, tile_y: int) -> Point:
    return (tile_x + 0.5, tile_y + 0.5)


def point_to_tile(point: Point) -> tuple[int, int]:
    return (int(point[0] // 1), int(point[1] // 1))


def in_river(point: Point) -> bool:
    return RIVER_BOTTOM < point[1] < RIVER_TOP


def on_bridge(point: Point) -> bool:
    return any(
        abs(point[0] - centre) <= BRIDGE_HALF_WIDTH
        for centre in BRIDGE_CENTRES
    )


def in_tower_footprint(point: Point) -> bool:
    return any(
        left <= point[0] <= right and bottom <= point[1] <= top
        for left, bottom, right, top in TOWER_FOOTPRINTS.values()
    )


def is_passable(point: Point) -> bool:
    if not (0.0 <= point[0] <= WIDTH and 0.0 <= point[1] <= HEIGHT):
        return False
    if in_river(point) and not on_bridge(point):
        return False
    return not in_tower_footprint(point)


def legal_placement_tiles(
    *,
    left_enemy_princess_destroyed: bool = False,
    right_enemy_princess_destroyed: bool = False,
) -> list[tuple[int, int]]:
    """Legal troop/building tiles, matching bot/plays.py's existing rules."""
    ally_tower_tiles = {
        (x, y)
        for x0, y0, x1, y1 in (
            screen.TOWER_TILES["left_ally_princess"],
            screen.TOWER_TILES["right_ally_princess"],
            screen.TOWER_TILES["ally_king"],
        )
        for x in range(x0, x1 + 1)
        for y in range(y0, y1 + 1)
    }
    tiles = [
        (int(x), int(y))
        for x, y in screen.ALLY_TILES
        if (int(x), int(y)) not in ally_tower_tiles
    ]
    if left_enemy_princess_destroyed:
        tiles += [(int(x), int(y)) for x, y in screen.LEFT_PRINCESS_TILES]
    if right_enemy_princess_destroyed:
        tiles += [(int(x), int(y)) for x, y in screen.RIGHT_PRINCESS_TILES]
    return sorted(set(tiles))


def all_tiles() -> list[tuple[int, int]]:
    return sorted({(int(x), int(y)) for x, y in screen.ALL_TILES})


def tile_to_screenshot(
    tile_x: int,
    tile_y: int,
    *,
    screenshot_width: int = screen.SCREENSHOT_WIDTH,
    screenshot_height: int = screen.SCREENSHOT_HEIGHT,
) -> Point:
    """Centre of a tile in screenshot pixels (bottom-left tile origin)."""
    x = screen.TILE_INIT_X + (tile_x + 0.5) * screen.TILE_WIDTH
    y = (
        screen.DISPLAY_HEIGHT
        - screen.TILE_INIT_Y
        - (tile_y + 0.5) * screen.TILE_HEIGHT
    )
    return (
        x * screenshot_width / screen.DISPLAY_WIDTH,
        y * screenshot_height / screen.DISPLAY_HEIGHT,
    )


def screenshot_to_tile(
    x: float,
    y: float,
    *,
    screenshot_width: int = screen.SCREENSHOT_WIDTH,
    screenshot_height: int = screen.SCREENSHOT_HEIGHT,
) -> tuple[int, int]:
    """Inverse of :func:`tile_to_screenshot` for a point in pixels."""
    display_x = x * screen.DISPLAY_WIDTH / screenshot_width
    display_y = y * screen.DISPLAY_HEIGHT / screenshot_height
    tile_x = (display_x - screen.TILE_INIT_X) / screen.TILE_WIDTH
    tile_y = (
        screen.DISPLAY_HEIGHT - screen.TILE_INIT_Y - display_y
    ) / screen.TILE_HEIGHT
    return (int(tile_x // 1), int(tile_y // 1))


def tower_at(point: Point) -> str | None:
    for name, bounds in TOWER_FOOTPRINTS.items():
        left, bottom, right, top = bounds
        if left <= point[0] <= right and bottom <= point[1] <= top:
            return name
    return None


def _cell_key(point: Point) -> tuple[int, int]:
    return (
        round(point[0] / GRID_RESOLUTION - 0.5),
        round(point[1] / GRID_RESOLUTION - 0.5),
    )


def _cell_centre(cell: tuple[int, int]) -> Point:
    return (
        (cell[0] + 0.5) * GRID_RESOLUTION,
        (cell[1] + 0.5) * GRID_RESOLUTION,
    )


class Arena:
    """Grid pathfinder and arena measurements in logical tile coordinates."""

    def __init__(self) -> None:
        cols = round(WIDTH / GRID_RESOLUTION)
        rows = round(HEIGHT / GRID_RESOLUTION)
        self._passable: set[tuple[int, int]] = set()
        for i in range(cols):
            for j in range(rows):
                if is_passable(_cell_centre((i, j))):
                    self._passable.add((i, j))
        self._nearest_cache: dict[tuple[int, int], tuple[int, int]] = {}
        self._path_cache: dict[
            tuple[tuple[int, int], tuple[int, int]], list[Point]
        ] = {}
        self._length_cache: dict[
            tuple[tuple[int, int], tuple[int, int]], float
        ] = {}

    def nearest_passable(self, cell: tuple[int, int]) -> tuple[int, int]:
        if cell in self._passable:
            return cell
        cached = self._nearest_cache.get(cell)
        if cached is not None:
            return cached
        # Small local search first; tower footprints are at most a few cells.
        for radius in range(1, 12):
            candidates = []
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if max(abs(dx), abs(dy)) != radius:
                        continue
                    candidate = (cell[0] + dx, cell[1] + dy)
                    if candidate in self._passable:
                        distance = hypot(dx, dy)
                        centre = _cell_centre(candidate)
                        candidates.append((distance, candidate, centre))
            if candidates:
                candidates.sort(key=lambda item: (item[0], item[1]))
                chosen = candidates[0][1]
                self._nearest_cache[cell] = chosen
                return chosen
        raise ValueError(f"No passable arena cell near {cell}")

    def _neighbours(
        self, cell: tuple[int, int]
    ) -> list[tuple[tuple[int, int], float]]:
        i, j = cell
        result: list[tuple[tuple[int, int], float]] = []
        for di, dj in (
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ):
            nxt = (i + di, j + dj)
            if nxt not in self._passable:
                continue
            if di and dj:
                # No cutting through blocked corners.
                if (i + di, j) not in self._passable or (
                    i,
                    j + dj,
                ) not in self._passable:
                    continue
                result.append((nxt, sqrt(2) * GRID_RESOLUTION))
            else:
                result.append((nxt, GRID_RESOLUTION))
        return result

    def _route_cells(
        self, start: tuple[int, int], goal: tuple[int, int]
    ) -> list[tuple[int, int]]:
        if start == goal:
            return [start]
        open_heap: list[tuple[float, float, tuple[int, int]]] = []
        g_score = {start: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        heapq.heappush(
            open_heap,
            (
                hypot(goal[0] - start[0], goal[1] - start[1])
                * GRID_RESOLUTION,
                0.0,
                start,
            ),
        )
        closed: set[tuple[int, int]] = set()
        while open_heap:
            _, current_g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path
            closed.add(current)
            for nxt, cost in self._neighbours(current):
                tentative = current_g + cost
                if tentative < g_score.get(nxt, float("inf")) - 1e-9:
                    g_score[nxt] = tentative
                    came_from[nxt] = current
                    heuristic = (
                        hypot(goal[0] - nxt[0], goal[1] - nxt[1])
                        * GRID_RESOLUTION
                    )
                    heapq.heappush(
                        open_heap, (tentative + heuristic, tentative, nxt)
                    )
        # A fully walled-off pair can happen only with blocked tower cells;
        # return the nearest reachable point rather than inventing a jump.
        nearest = min(
            g_score,
            key=lambda cell: hypot(goal[0] - cell[0], goal[1] - cell[1]),
        )
        path = [nearest]
        while nearest in came_from:
            nearest = came_from[nearest]
            path.append(nearest)
        path.reverse()
        return path

    def path(
        self, start: Point, goal: Point, *, flying: bool = False
    ) -> list[Point]:
        """Waypoints from start toward goal. Player units walk; air units fly."""
        if flying:
            return [start, goal]
        start_cell = self.nearest_passable(_cell_key(start))
        goal_cell = self.nearest_passable(_cell_key(goal))
        cache_key = (start_cell, goal_cell)
        cached = self._path_cache.get(cache_key)
        if cached is not None:
            return [start, *cached[1:]]
        cells = self._route_cells(start_cell, goal_cell)
        waypoints = [_cell_centre(cell) for cell in cells]
        if waypoints:
            waypoints[0] = _cell_centre(start_cell)
        if waypoints[-1] != goal:
            waypoints.append(goal)
        self._path_cache[cache_key] = waypoints
        return [start, *waypoints[1:]]

    def path_length(
        self, start: Point, goal: Point, *, flying: bool = False
    ) -> float:
        """Shortest walkable distance in tiles, or straight-line for flyers."""
        if flying:
            return hypot(goal[0] - start[0], goal[1] - start[1])
        start_cell = self.nearest_passable(_cell_key(start))
        goal_cell = self.nearest_passable(_cell_key(goal))
        key = (start_cell, goal_cell)
        cached = self._length_cache.get(key)
        if cached is not None:
            return cached
        cells = self._route_cells(start_cell, goal_cell)
        length = sum(
            hypot(b[0] - a[0], b[1] - a[1]) * GRID_RESOLUTION
            for a, b in pairwise(cells)
        )
        self._length_cache[key] = length
        return length

    def advance_along_path(
        self,
        point: Point,
        path: list[Point],
        distance: float,
    ) -> Point:
        """Move ``distance`` tiles along ``path`` and return the new point."""
        if distance <= 0:
            return point
        remaining = distance
        current = point
        for waypoint in path[1:]:
            segment = hypot(waypoint[0] - current[0], waypoint[1] - current[1])
            if segment <= remaining + 1e-12:
                current = waypoint
                remaining -= segment
            else:
                ratio = remaining / segment
                return (
                    current[0] + (waypoint[0] - current[0]) * ratio,
                    current[1] + (waypoint[1] - current[1]) * ratio,
                )
        return current


@lru_cache(maxsize=1)
def default_arena() -> Arena:
    return Arena()


def candidate_placements(
    *,
    target_anywhere: bool,
    points: tuple[Point, ...] = (),
    left_enemy_princess_destroyed: bool = False,
    right_enemy_princess_destroyed: bool = False,
    max_candidates: int = 48,
) -> list[PlacementCandidate]:
    """A bounded, deterministic set of placement tiles for evaluation.

    It does not rank placements: every returned tile still goes through the
    simulator and strategic evaluation. When every legal tile fits within
    the budget, all of them are returned. Otherwise priority tiles near
    observed entities and landmarks are combined with a uniform grid sample
    so no region of the legal arena is silently excluded.
    """
    legal = (
        all_tiles()
        if target_anywhere
        else legal_placement_tiles(
            left_enemy_princess_destroyed=left_enemy_princess_destroyed,
            right_enemy_princess_destroyed=right_enemy_princess_destroyed,
        )
    )
    legal_set = set(legal)
    if len(legal) <= max_candidates:
        return [
            PlacementCandidate(x, y, tile_centre(x, y), "all_legal")
            for x, y in legal
        ]
    chosen: dict[tuple[int, int], PlacementCandidate] = {}
    priority: list[tuple[int, int, str]] = []

    def add_near(point: Point, radius: int, reason: str) -> None:
        cx, cy = point_to_tile(point)
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                tile = (cx + dx, cy + dy)
                if tile in legal_set:
                    priority.append((tile[0], tile[1], reason))

    for point in points:
        add_near(point, 1, "near_observed")
    for name, centre in TOWER_CENTRES.items():
        add_near(centre, 1, f"near_{name}")
    for centre_x in BRIDGE_CENTRES:
        for y in (RIVER_BOTTOM - 1, RIVER_TOP + 0):
            add_near((centre_x, y + 0.5), 1, "near_bridge")
    for x, y, reason in priority:
        if len(chosen) >= max_candidates:
            break
        tile = (x, y)
        if tile in chosen:
            continue
        chosen[tile] = PlacementCandidate(x, y, tile_centre(x, y), reason)

    # Fill the rest with a deterministic stride across the sorted legal set
    # so candidates span the whole arena instead of clustering.
    remaining = max_candidates - len(chosen)
    if remaining > 0:
        pool = [tile for tile in legal if tile not in chosen]
        step = max(1, len(pool) // remaining)
        for tile in pool[::step]:
            if len(chosen) >= max_candidates:
                break
            x, y = tile
            chosen[tile] = PlacementCandidate(
                x, y, tile_centre(x, y), "grid_sample"
            )
    return [chosen[tile] for tile in sorted(chosen)]

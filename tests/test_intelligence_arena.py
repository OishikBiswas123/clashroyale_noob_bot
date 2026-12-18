"""Arena coordinates, legal placement parity, bridges and pathing."""

from types import SimpleNamespace

from clashroyale_noob_bot.bot import plays
from clashroyale_noob_bot.constants import device_screen as screen
from clashroyale_noob_bot.game.towers import Tower, Towers
from clashroyale_noob_bot.intelligence.arena import (
    BRIDGE_CENTRES,
    HEIGHT,
    RIVER_BOTTOM,
    RIVER_TOP,
    TOWER_CENTRES,
    WIDTH,
    Arena,
    candidate_placements,
    in_river,
    is_passable,
    legal_placement_tiles,
    on_bridge,
    point_to_tile,
    screenshot_to_tile,
    tile_centre,
    tile_to_screenshot,
)
from clashroyale_noob_bot.intelligence.mechanics import distance_between


def _state(left_dead: bool = False, right_dead: bool = False) -> object:
    return SimpleNamespace(
        towers=Towers(
            left_enemy_princess=Tower(hp=0 if left_dead else 3052),
            right_enemy_princess=Tower(hp=0 if right_dead else 3052),
        )
    )


def test_arena_dimensions_match_existing_grid() -> None:
    assert (WIDTH, HEIGHT) == (18.0, 32.0)
    assert (RIVER_BOTTOM, RIVER_TOP) == (15.0, 17.0)


def test_legal_tile_parity_with_existing_play_rules() -> None:
    for left in (False, True):
        for right in (False, True):
            state = _state(left, right)
            expected = sorted(
                (int(x), int(y)) for x, y in plays.placeable_tiles(state)
            )
            assert (
                legal_placement_tiles(
                    left_enemy_princess_destroyed=left,
                    right_enemy_princess_destroyed=right,
                )
                == expected
            )


def test_coordinate_round_trip_through_screenshot_pixels() -> None:
    for tile in [(0, 0), (3, 14), (14, 17), (17, 31), (9, 15)]:
        x, y = tile_to_screenshot(*tile)
        assert screenshot_to_tile(x, y) == tile


def test_tile_center_matches_known_tower_centres() -> None:
    assert tile_centre(3, 6) == TOWER_CENTRES["left_ally_princess"]
    assert tile_centre(14, 6) == TOWER_CENTRES["right_ally_princess"]
    assert point_to_tile((3.5, 25.5)) == (3, 25)


def test_river_blocks_walking_except_at_bridges() -> None:
    assert in_river((9.0, 15.5))
    assert not is_passable((9.0, 15.5))
    for centre in BRIDGE_CENTRES:
        assert on_bridge((centre, 15.5))
        assert is_passable((centre, 15.5))
    assert not is_passable((3.5, 6.5))  # inside ally princess tower


def test_path_crosses_a_bridge_and_is_longer_than_straight_line() -> None:
    arena = Arena()
    start = tile_centre(9, 12)
    goal = tile_centre(9, 20)
    straight = distance_between(start, goal)
    length = arena.path_length(start, goal)
    assert length > straight
    path = arena.path(start, goal)
    assert path[0] == start
    # Some waypoint on the route lies on a bridge over the river.
    assert any(
        on_bridge(point) and RIVER_BOTTOM <= point[1] <= RIVER_TOP
        for point in path
    )
    # Flying units go straight across the river.
    assert arena.path_length(start, goal, flying=True) == straight


def test_path_avoids_tower_footprints() -> None:
    arena = Arena()
    start = tile_centre(9, 0)
    goal = tile_centre(9, 6)
    path = arena.path(start, goal)
    interior = path[1:-1]
    assert interior
    assert all(not (7.0 <= x <= 11.0 and 1.0 <= y <= 5.0) for x, y in interior)


def test_advance_along_path_moves_exact_distance() -> None:
    arena = Arena()
    start = tile_centre(9, 10)
    goal = tile_centre(9, 12)
    path = arena.path(start, goal, flying=True)
    moved = arena.advance_along_path(start, path, 1.0)
    assert distance_between(start, moved) == 1.0
    assert moved[1] > start[1]


def test_candidate_placements_are_bounded_and_legal() -> None:
    legal = set(legal_placement_tiles())
    small = candidate_placements(target_anywhere=False, max_candidates=1000)
    assert len(small) == len(legal)
    assert all((c.tile_x, c.tile_y) in legal for c in small)

    bounded = candidate_placements(
        target_anywhere=False,
        points=(tile_centre(9, 12),),
        max_candidates=24,
    )
    assert len(bounded) == 24
    assert len({(c.tile_x, c.tile_y) for c in bounded}) == 24
    assert all((c.tile_x, c.tile_y) in legal for c in bounded)
    assert any(c.reason == "near_observed" for c in bounded)


def test_all_tiles_for_spells_include_river_and_enemy_half() -> None:
    candidates = candidate_placements(
        target_anywhere=True, max_candidates=2000
    )
    tiles = {(c.tile_x, c.tile_y) for c in candidates}
    assert tiles == {(int(x), int(y)) for x, y in screen.ALL_TILES}

"""Golden scenario tests for the deterministic battle simulator."""

import pytest

from clashroyale_noob_bot.intelligence.catalog import Catalog
from clashroyale_noob_bot.intelligence.simulator import (
    Scenario,
    Side,
    SpawnRequest,
    SpellCast,
    TowerSetup,
    run_simulation,
)
from clashroyale_noob_bot.intelligence.strategy import (
    ScenarioError,
    scenario_from_dict,
)


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return Catalog()


def _spawn(
    side: Side, card: str, unit: str, x: float, y: float, **kw: object
) -> SpawnRequest:
    return SpawnRequest(side, card, unit, (x, y), **kw)  # type: ignore[arg-type]


def test_equal_archers_kill_each_other_simultaneously() -> None:
    scenario = Scenario(
        allies=(_spawn(Side.ALLY, "archers", "archer", 9.0, 10.0, count=1),),
        enemies=(_spawn(Side.ENEMY, "archers", "archer", 9.0, 12.0, count=1),),
        duration=5.0,
    )
    result = run_simulation(scenario)
    assert result.complete
    assert result.kills == {"ally": 1, "enemy": 1}
    assert result.damage_to_units["ally"] == 304
    assert result.damage_to_units["enemy"] == 304
    attacks = [event for event in result.events if event.kind == "attack"]
    assert len(attacks) == 6
    # Both first hits land at deploy 1.0 + first hit 0.4.
    first_times = sorted({round(event.time, 6) for event in attacks})
    assert first_times[0] == 1.4
    assert first_times[1] == 2.3
    assert first_times[2] == 3.2


def test_duel_outcome_is_independent_of_side_order() -> None:
    def run(
        ally_pos: tuple[float, float], enemy_pos: tuple[float, float]
    ) -> object:
        return run_simulation(
            Scenario(
                allies=(
                    _spawn(Side.ALLY, "archers", "archer", *ally_pos, count=1),
                ),
                enemies=(
                    _spawn(
                        Side.ENEMY, "archers", "archer", *enemy_pos, count=1
                    ),
                ),
                duration=5.0,
            )
        )

    first = run((9.0, 10.0), (9.0, 12.0))
    second = run((9.0, 12.0), (9.0, 10.0))
    assert first.kills == second.kills
    assert first.damage_to_units == second.damage_to_units
    assert first.remaining_hp(Side.ALLY) == second.remaining_hp(Side.ALLY) == 0


def test_unit_walks_into_range_before_attacking() -> None:
    scenario = Scenario(
        allies=(_spawn(Side.ALLY, "archers", "archer", 9.0, 2.0, count=1),),
        enemies=(_spawn(Side.ENEMY, "archers", "archer", 9.0, 12.0, count=1),),
        duration=8.0,
    )
    result = run_simulation(scenario)
    attacks = [event for event in result.events if event.kind == "attack"]
    assert attacks
    assert attacks[0].time > 1.4  # had to walk before its first hit
    assert result.damage_to_units["ally"] > 0
    archers = [snap for snap in result.snapshots if snap.unit_key == "archer"]
    ally = next(snap for snap in archers if snap.side == "ally")
    assert ally.y > 2.0


def test_melee_units_cross_the_bridge_to_fight() -> None:
    scenario = Scenario(
        allies=(_spawn(Side.ALLY, "knight", "knight", 3.5, 13.0),),
        enemies=(_spawn(Side.ENEMY, "knight", "knight", 3.5, 19.0),),
        duration=12.0,
    )
    result = run_simulation(scenario)
    assert result.damage_to_units["ally"] > 0
    assert result.damage_to_units["enemy"] > 0
    for snap in result.snapshots:
        assert 0 <= snap.x <= 18
        assert 0 <= snap.y <= 32


def test_tower_shoots_and_takes_damage() -> None:
    scenario = Scenario(
        allies=(_spawn(Side.ALLY, "archers", "archer", 3.5, 22.0, count=1),),
        enemies=(),
        towers=(
            TowerSetup("left_enemy_princess", level=11),
            TowerSetup("right_enemy_princess", level=11),
            TowerSetup("enemy_king", level=11),
        ),
        duration=6.0,
    )
    result = run_simulation(scenario)
    assert result.damage_to_towers["ally"] == 224  # two 112-damage hits
    assert result.tower_hp_after["left_enemy_princess"] == 3052 - 224
    assert result.kills["enemy"] == 1
    assert result.damage_to_units["enemy"] > 0


def test_arrows_damage_units_and_uses_crown_damage_on_towers() -> None:
    scenario = Scenario(
        enemies=(
            _spawn(
                Side.ENEMY,
                "archers",
                "archer",
                3.5,
                24.4,
                count=1,
                already_deployed=True,
            ),
            _spawn(
                Side.ENEMY,
                "archers",
                "archer",
                4.5,
                24.4,
                count=1,
                already_deployed=True,
            ),
        ),
        towers=(TowerSetup("left_enemy_princess", level=11),),
        spells=(SpellCast(Side.ALLY, "arrows", (4.0, 24.6), level=11),),
        duration=1.0,
    )
    result = run_simulation(scenario)
    assert result.kills["ally"] == 2
    # Three 122-damage waves are 366 raw damage per archer, but effective
    # damage stops at their 304 health; overkill is not counted. Spell
    # damage includes the 75 effective damage dealt to the tower.
    assert result.spell_damage["ally"] == 2 * 304 + 75
    assert result.damage_to_towers["ally"] == 25 * 3
    assert result.tower_hp_after["left_enemy_princess"] == 3052 - 75
    assert any("multi-wave" in reason for reason in result.incomplete_reasons)


def test_death_spawns_create_the_spawned_units() -> None:
    scenario = Scenario(
        allies=(
            _spawn(Side.ALLY, "battle_ram", "battle_ram", 3.5, 22.0, hp=50),
        ),
        towers=(TowerSetup("left_enemy_princess", level=11),),
        duration=3.0,
    )
    result = run_simulation(scenario)
    assert result.kills["enemy"] == 1
    spawned = [
        snap for snap in result.snapshots if snap.unit_key == "barbarian"
    ]
    assert len(spawned) == 2
    assert all(snap.side == "ally" for snap in spawned)
    assert any(
        "Charge Damage" in reason for reason in result.incomplete_reasons
    )


def test_spawner_building_reports_unknown_cadence() -> None:
    scenario = Scenario(
        allies=(_spawn(Side.ALLY, "goblin_hut", "goblin_hut", 9.0, 8.0),),
        duration=2.0,
    )
    result = run_simulation(scenario)
    assert any(
        "spawn cadence" in reason for reason in result.incomplete_reasons
    )


def test_shield_absorbs_before_health_in_simulation() -> None:
    # A Level 11 Guard has 81 health and a 256-point shield from the
    # reference. One 128 damage tower hit must reduce shield only.
    scenario = Scenario(
        allies=(
            _spawn(
                Side.ALLY,
                "guards",
                "guard",
                3.5,
                22.0,
                count=1,
                already_deployed=True,
            ),
        ),
        towers=(TowerSetup("left_enemy_princess", level=11),),
        duration=0.1,
    )
    result = run_simulation(scenario)
    guard = next(snap for snap in result.snapshots if snap.unit_key == "guard")
    assert guard.alive
    assert guard.max_hp == 81
    assert guard.max_shield == 256
    assert guard.hp == 81
    assert guard.shield == 256 - 128


def test_spirit_units_explode_once_and_are_consumed(
    catalog: Catalog,
) -> None:
    # Ice Spirit previously stayed alive and landed five hits (550 tower
    # damage) over six seconds. It is single-use: one explosion, then gone.
    scenario = Scenario(
        allies=(
            _spawn(
                Side.ALLY,
                "ice_spirit",
                "ice_spirit",
                3.5,
                22.0,
                already_deployed=True,
            ),
        ),
        towers=(TowerSetup("left_enemy_princess", level=11),),
        duration=5.0,
    )
    result = run_simulation(scenario, catalog=catalog)
    assert result.damage_to_towers["ally"] == 110.0
    ally_attacks = [
        event
        for event in result.events
        if event.kind == "attack" and event.side == "ally"
    ]
    assert len(ally_attacks) == 1
    assert any(
        event.kind == "death" and "one_shot_consumed" in event.detail
        for event in result.events
    )
    assert any(
        "single-use unit removed after its first attack" in reason
        for reason in result.incomplete_reasons
    )
    # Fire Spirit's explosion uses its own area radius once, then stops.
    fire = Scenario(
        allies=(
            _spawn(
                Side.ALLY,
                "fire_spirit",
                "fire_spirit",
                3.5,
                22.0,
                already_deployed=True,
            ),
        ),
        towers=(TowerSetup("left_enemy_princess", level=11),),
        duration=5.0,
    )
    fire_result = run_simulation(fire, catalog=catalog)
    assert fire_result.damage_to_towers["ally"] == 215.0
    assert (
        sum(
            1
            for event in fire_result.events
            if event.kind == "attack" and event.side == "ally"
        )
        == 1
    )


def test_unknown_spell_effect_is_reported_not_silently_ignored() -> None:
    scenario = Scenario(
        spells=(SpellCast(Side.ALLY, "rage", (9.0, 16.0), level=11),),
        duration=1.0,
    )
    result = run_simulation(scenario)
    assert not result.complete
    assert any("rage" in reason for reason in result.incomplete_reasons)
    scenario = Scenario(
        spells=(SpellCast(Side.ALLY, "clone", (9.0, 16.0), level=11),),
        duration=1.0,
    )
    result = run_simulation(scenario)
    assert not result.complete
    assert any("clone" in reason for reason in result.incomplete_reasons)


def test_delayed_spawn_waits_before_deploying_and_attacking(
    catalog: Catalog,
) -> None:
    scenario = Scenario(
        allies=(
            _spawn(
                Side.ALLY, "archers", "archer", 3.5, 22.0, count=1, delay=1.0
            ),
        ),
        towers=(TowerSetup("left_enemy_princess", level=11),),
        duration=4.0,
    )
    result = run_simulation(scenario, catalog=catalog)
    assert result.complete
    spawns = [event for event in result.events if event.kind == "spawn"]
    assert [(event.time, event.side) for event in spawns] == [(1.0, "ally")]
    ally_attacks = [
        event.time
        for event in result.events
        if event.kind == "attack" and event.side == "ally"
    ]
    assert ally_attacks
    # Delayed spawn at 1.0 + 1.0s deploy + 0.4s first-hit delay.
    assert ally_attacks[0] == pytest.approx(2.4)


def test_delayed_spawn_beyond_horizon_is_reported(catalog: Catalog) -> None:
    scenario = Scenario(
        allies=(
            _spawn(
                Side.ALLY, "archers", "archer", 3.5, 22.0, count=1, delay=5.0
            ),
        ),
        duration=1.0,
    )
    result = run_simulation(scenario, catalog=catalog)
    assert not result.complete
    assert any(
        "unit spawns were scheduled after the simulation horizon" in reason
        for reason in result.incomplete_reasons
    )
    assert not [event for event in result.events if event.kind == "spawn"]


def test_scenario_from_dict_parses_and_validates_delays() -> None:
    scenario = scenario_from_dict(
        {
            "allies": [
                {
                    "card": "archers",
                    "unit": "archer",
                    "tile": [3, 14],
                    "delay": 1.25,
                }
            ],
            "spells": [
                {
                    "card": "fireball",
                    "point": [9.0, 16.0],
                    "delay": 0.5,
                }
            ],
            "duration": 2.0,
        }
    )
    assert scenario.allies[0].delay == pytest.approx(1.25)
    assert scenario.spells[0].delay == pytest.approx(0.5)
    with pytest.raises(ScenarioError, match=r"delay must be >= 0"):
        scenario_from_dict(
            {
                "allies": [
                    {
                        "card": "archers",
                        "unit": "archer",
                        "tile": [3, 14],
                        "delay": -0.1,
                    }
                ]
            }
        )
    with pytest.raises(ScenarioError, match=r"delay must be a number"):
        scenario_from_dict(
            {
                "spells": [
                    {
                        "card": "fireball",
                        "point": [9.0, 16.0],
                        "delay": "soon",
                    }
                ]
            }
        )


def test_unknown_first_hit_is_reported_with_explicit_fallback() -> None:
    scenario = Scenario(
        allies=(_spawn(Side.ALLY, "x_bow", "x_bow", 9.0, 10.0),),
        duration=2.0,
    )
    result = run_simulation(scenario)
    assert any(
        "x_bow/x_bow: missing first_hit" in reason
        for reason in result.incomplete_reasons
    )
    assert any(
        "first-hit delay unknown; treated as zero for this run" in reason
        for reason in result.incomplete_reasons
    )


def test_skeleton_barrel_reports_unmodelled_release_and_death_damage() -> None:
    scenario = Scenario(
        allies=(
            _spawn(
                Side.ALLY,
                "skeleton_barrel",
                "skeleton_barrel",
                3.5,
                25.0,
                hp=1,
                already_deployed=True,
            ),
        ),
        towers=(TowerSetup("left_enemy_princess", level=11),),
        duration=2.0,
    )
    result = run_simulation(scenario)
    # The reference table supplies 163 death damage at Level 11.
    assert result.damage_to_towers["ally"] == 163
    assert any(
        "skeleton release on death" in reason
        for reason in result.incomplete_reasons
    )


def test_auxiliary_death_entity_is_not_spawned_as_a_troop() -> None:
    scenario = Scenario(
        allies=(
            _spawn(
                Side.ALLY,
                "balloon",
                "balloon",
                3.5,
                25.0,
                hp=1,
                already_deployed=True,
            ),
        ),
        towers=(TowerSetup("left_enemy_princess", level=11),),
        duration=2.0,
    )
    result = run_simulation(scenario)
    assert result.damage_to_towers["ally"] == 240
    assert any(
        "balloon/bomb: auxiliary death-effect entity" in reason
        for reason in result.incomplete_reasons
    )
    assert not any(
        "balloon/bomb: hitpoints unknown" in reason
        for reason in result.incomplete_reasons
    )
    spawned_bombs = [
        event
        for event in result.events
        if event.kind == "spawn" and event.detail.endswith("/bomb")
    ]
    assert spawned_bombs == []


def test_simulator_reports_unquantified_mechanic_parameters() -> None:
    scenario = Scenario(
        allies=(_spawn(Side.ALLY, "battle_ram", "battle_ram", 9.0, 10.0),),
        duration=0.5,
    )
    result = run_simulation(scenario)
    assert any(
        "unmodelled mechanics (Charge Damage)" in reason
        and "unknown parameters: charge_trigger" in reason
        for reason in result.incomplete_reasons
    )

    spell = Scenario(
        spells=(
            SpellCast(Side.ALLY, "giant_snowball", (9.0, 16.0), level=11),
        ),
        duration=0.2,
    )
    snow = run_simulation(spell)
    assert any(
        "giant_snowball: unquantified mechanics" in reason
        and "slowdown_fraction" in reason
        for reason in snow.incomplete_reasons
    )

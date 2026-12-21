"""Endgame logic, tower-sacrifice evaluation and full candidate exposure."""

from clashroyale_noob_bot.game.timer import Timer
from clashroyale_noob_bot.intelligence.strategy import (
    CandidateRecord,
    EndGameAssessment,
    EndGameSettings,
    SimulationSummary,
    StrategyEngine,
    StrategySettings,
    StrategyWeights,
    _assess_endgame,
    _endgame_weights,
    _evaluate_tower_sacrifice,
)
from clashroyale_noob_bot.intelligence.tactics import (
    EnemyThreat,
    TacticalAssessment,
)
from tests.conftest import make_state


def _settings(**overrides: object) -> StrategySettings:
    values: dict[str, object] = {
        "horizon": 4.0,
        "dt": 0.1,
        "max_candidates_per_card": 8,
    }
    values.update(overrides)
    return StrategySettings(**values)  # type: ignore[arg-type]


def _endgame(
    elapsed: float, *, in_endgame: bool, in_overtime: bool = False
) -> EndGameAssessment:
    return EndGameAssessment(
        time_left=30.0 if in_endgame and not in_overtime else None,
        elapsed=elapsed,
        in_overtime=in_overtime,
        in_endgame=in_endgame,
        elixir_phase="120-240s",
        seconds_per_elixir=1.4,
        ally_total_hp=6000.0,
        enemy_total_hp=6000.0,
        tower_hp_lead=0.0,
        tower_hp_lead_fraction=0.0,
        behind=False,
        ahead=False,
        damage_multiplier=1.5 if in_endgame else 1.0,
        defense_factor=1.0,
    )


def _threat(
    target_tower: str = "left_ally_princess",
    *,
    estimated_tower_damage: float | None = 600.0,
    eta_to_tower: float = 5.0,
    dps: float | None = 100.0,
    one_shot: bool = False,
) -> EnemyThreat:
    return EnemyThreat(
        index=0,
        card_key="giant",
        unit_key="giant",
        name="Giant",
        tile_x=9,
        tile_y=20,
        point=(9.0, 20.0),
        hitpoints=3000.0,
        collision_radius=0.5,
        dps=dps,
        speed_tiles_per_second=1.0,
        attack_range=1.0,
        roles=("tank",),
        target_tower=target_tower,
        lane="left",
        path_length_to_tower=10.0,
        eta_to_tower=eta_to_tower,
        estimated_tower_damage=estimated_tower_damage,
        missing_fields=(),
        one_shot=one_shot,
        single_hit_damage=None,
    )


def _assessment(threat: EnemyThreat) -> TacticalAssessment:
    return TacticalAssessment(
        situation="threatened",
        threats=(threat,),
        pushes=(),
        clusters=(),
        assumptions=(),
        limitations=(),
    )


def _candidate(
    *,
    label: str = "giant at (9, 14)",
    card_key: str = "giant",
    cost: float = 5.0,
    score: float = 10.0,
    enemy_tower_damage: float = 0.0,
    enemy_towers_destroyed: float = 0.0,
    ally_tower_damage: float = 0.0,
) -> CandidateRecord:
    return CandidateRecord(
        label=label,
        kind="troop",
        hand_index=1,
        card_key=card_key,
        tile_x=9,
        tile_y=14,
        cost=cost,
        score=score,
        outcome={
            "enemy_tower_damage": enemy_tower_damage,
            "enemy_unit_damage": 0.0,
            "enemy_towers_destroyed": enemy_towers_destroyed,
            "ally_tower_damage": ally_tower_damage,
            "ally_unit_damage": 0.0,
            "elixir_spent": cost,
        },
        delta={},
        simulation=SimulationSummary(
            status="ok",
            duration=4.0,
            ticks=40,
            complete=True,
            incomplete_reasons=(),
            damage_to_towers={},
            damage_to_units={},
            kills={},
            towers_destroyed={},
            spell_damage={},
            tower_hp_before={},
            tower_hp_after={},
        ),
        terms={},
        assumptions=(),
        limitations=(),
        explanation=(),
        placement_reason="candidate",
    )


def test_endgame_starts_when_60_seconds_or_less_left() -> None:
    state = make_state(
        timer=Timer(time_left=30.0),
        left_ally_hp=3000.0,
        right_ally_hp=3000.0,
        left_enemy_hp=3000.0,
        right_enemy_hp=3000.0,
    )
    eng = _assess_endgame(state, None, _settings())
    assert eng.in_endgame is True
    assert eng.time_left == 30.0
    assert eng.damage_multiplier == 1.5
    assert eng.defense_factor == 1.0


def test_not_endgame_above_60_seconds_left() -> None:
    state = make_state(
        timer=Timer(time_left=100.0),
    )
    eng = _assess_endgame(state, None, _settings())
    assert eng.in_endgame is False
    assert eng.damage_multiplier == 1.0


def test_endgame_in_overtime() -> None:
    state = make_state(
        timer=Timer(time_left=60.0, overtime=True),
    )
    eng = _assess_endgame(state, None, _settings())
    assert eng.in_endgame is True
    assert eng.in_overtime is True


def test_endgame_eases_defense_when_behind() -> None:
    state = make_state(
        timer=Timer(time_left=30.0),
        left_ally_hp=1000.0,
        right_ally_hp=1000.0,
        left_enemy_hp=3000.0,
        right_enemy_hp=3000.0,
    )
    eng = _assess_endgame(state, None, _settings())
    assert eng.in_endgame is True
    assert eng.behind is True
    assert eng.defense_factor == 0.75


def test_endgame_tightens_defense_when_ahead() -> None:
    state = make_state(
        timer=Timer(time_left=30.0),
        left_ally_hp=3000.0,
        right_ally_hp=3000.0,
        left_enemy_hp=1000.0,
        right_enemy_hp=1000.0,
    )
    eng = _assess_endgame(state, None, _settings())
    assert eng.in_endgame is True
    assert eng.ahead is True
    assert eng.defense_factor == 1.25


def test_endgame_weights_scale_tower_terms() -> None:
    weights = StrategyWeights()
    scaled = _endgame_weights(weights, 1.5)
    assert scaled.enemy_tower_damage == 1.5
    assert scaled.ally_tower_damage == 1.25 * 1.5
    # Non-tower terms are unchanged.
    assert scaled.enemy_unit_damage == weights.enemy_unit_damage
    assert scaled.elixir_spent == weights.elixir_spent


def test_tower_sacrifice_not_considered_before_60_seconds() -> None:
    state = make_state(
        timer=Timer(
            time_left=100.0
        ),  # elapsed 80s -> but we pass elapsed=30 below
        left_ally_hp=3000.0,
    )
    eng = _endgame(30.0, in_endgame=True)
    record, accepted, _, _ = _evaluate_tower_sacrifice(
        state,
        _assessment(_threat()),
        eng,
        _settings(),
        [_candidate()],
        {"ally_tower_damage": 0.0, "enemy_towers_destroyed": 0.0},
    )
    assert record["considered"] is False
    assert accepted is False
    assert "below" in record["reason"]


def test_tower_sacrifice_not_considered_outside_endgame() -> None:
    state = make_state(
        timer=Timer(time_left=100.0),
        left_ally_hp=3000.0,
    )
    eng = _endgame(100.0, in_endgame=False)
    record, accepted, _, _ = _evaluate_tower_sacrifice(
        state,
        _assessment(_threat()),
        eng,
        _settings(),
        [_candidate()],
        {"ally_tower_damage": 0.0, "enemy_towers_destroyed": 0.0},
    )
    assert record["considered"] is False
    assert accepted is False


def test_tower_sacrifice_accepted_on_king_trade() -> None:
    state = make_state(
        timer=Timer(time_left=30.0),
        elixir=10,
        left_ally_hp=500.0,  # princess would die to the threat
    )
    eng = _endgame(100.0, in_endgame=True)
    ranked = [
        _candidate(
            label="fireball at (9, 14)",
            card_key="fireball",
            cost=4.0,
            score=10.0,
            enemy_towers_destroyed=1.0,  # destroys the enemy king
        )
    ]
    record, accepted, _, _ = _evaluate_tower_sacrifice(
        state,
        _assessment(_threat(estimated_tower_damage=600.0)),
        eng,
        _settings(),
        ranked,
        {"ally_tower_damage": 0.0, "enemy_towers_destroyed": 0.0},
    )
    assert record["considered"] is True
    assert record["tower"] == "left_ally_princess"
    assert record["hp_sacrificed"] == 500.0
    assert record["enemy_king_destroyed"] is True
    assert accepted is True


def test_tower_sacrifice_rejected_when_counter_play_worthless() -> None:
    state = make_state(
        timer=Timer(time_left=30.0),
        elixir=10,
        left_ally_hp=500.0,
    )
    eng = _endgame(100.0, in_endgame=True)
    ranked = [
        _candidate(
            label="archers at (3, 14)",
            card_key="archers",
            cost=3.0,
            score=2.0,
            enemy_towers_destroyed=0.0,
            ally_tower_damage=0.0,
        )
    ]
    record, accepted, _, _ = _evaluate_tower_sacrifice(
        state,
        _assessment(_threat(estimated_tower_damage=600.0)),
        eng,
        _settings(),
        ranked,
        {"ally_tower_damage": 0.0, "enemy_towers_destroyed": 0.0},
    )
    assert record["considered"] is True
    assert accepted is False
    assert record["enemy_king_destroyed"] is False


def test_tower_sacrifice_disabled_when_setting_off() -> None:
    state = make_state(
        timer=Timer(time_left=30.0),
        elixir=10,
        left_ally_hp=500.0,
    )
    eng = _endgame(100.0, in_endgame=True)
    ranked = [
        _candidate(
            label="fireball at (9, 14)",
            card_key="fireball",
            cost=4.0,
            score=10.0,
            enemy_towers_destroyed=1.0,
        )
    ]
    settings = _settings(endgame=EndGameSettings(enabled=False))
    record, accepted, _, _ = _evaluate_tower_sacrifice(
        state,
        _assessment(_threat(estimated_tower_damage=600.0)),
        eng,
        settings,
        ranked,
        {"ally_tower_damage": 0.0, "enemy_towers_destroyed": 0.0},
    )
    assert record["enabled"] is False
    assert accepted is False


def test_endgame_and_sacrifice_present_in_decision_dict() -> None:
    from tests.conftest import make_state

    state = make_state(
        timer=Timer(time_left=30.0),
        elixir=10,
        left_ally_hp=3000.0,
        right_ally_hp=3000.0,
        left_enemy_hp=3000.0,
        right_enemy_hp=3000.0,
    )
    decision = StrategyEngine(settings=_settings()).evaluate(state)
    data = decision.to_dict()
    assert "endgame" in data
    assert "sacrifice" in data
    assert data["endgame"]["in_endgame"] is True
    assert data["endgame"]["time_left"] == 30.0
    assert data["endgame"]["damage_multiplier"] == 1.5


def test_full_candidate_set_returned_when_defense_fires() -> None:
    from clashroyale_noob_bot.game.cards import Cards
    from clashroyale_noob_bot.game.timer import Timer
    from clashroyale_noob_bot.game.units import Position, UnitDetection, Units
    from clashroyale_noob_bot.intelligence.economy import BattleEconomy
    from clashroyale_noob_bot.intelligence.strategy import (
        DefenseSettings,
        MacroSettings,
    )

    enemy = (UnitDetection(Units.ARCHER, Position(1.0, 3, 13)),)
    fireball_hand = (
        None,
        Cards.FIREBALL,
        Cards.GOLEM,
        Cards.PEKKA,
        Cards.GIANT,
    )

    state = make_state(
        enemies=enemy,
        elixir=10,
        left_ally_hp=3000.0,
        right_ally_hp=3000.0,
        left_enemy_hp=3000.0,
        right_enemy_hp=3000.0,
        cards=fireball_hand,
        ready=(0, 1, 2, 3),
    )
    state.timer = Timer(time_left=180.0 - 15.0, overtime=False)
    state.opponent_cards = [Cards.KNIGHT]

    economy = BattleEconomy()
    base = make_state(
        left_ally_hp=3000.0,
        right_ally_hp=3000.0,
        left_enemy_hp=3000.0,
        right_enemy_hp=3000.0,
    )
    base.timer = Timer(time_left=180.0, overtime=False)
    economy.observe(base)
    second = make_state(
        enemies=enemy,
        left_ally_hp=3000.0,
        right_ally_hp=3000.0,
        left_enemy_hp=3000.0,
        right_enemy_hp=3000.0,
    )
    second.timer = Timer(time_left=180.0 - 15.0, overtime=False)
    second.opponent_cards = [Cards.KNIGHT]
    economy.observe(second)

    settings = StrategySettings(
        horizon=1.0,
        dt=0.1,
        tactical=True,
        planning=False,
        defense=DefenseSettings(enabled=True),
        macro=MacroSettings(enabled=False),
    )
    decision = StrategyEngine(settings=settings).evaluate(
        state, economy=economy
    )
    assert decision.decision_basis == "defense"
    assert decision.chosen is not None
    assert decision.chosen.card_key == "fireball"
    # The full offensive candidate set is returned even though defense fired.
    assert len(decision.candidates) > 1
    assert any(c.card_key != "fireball" for c in decision.candidates)

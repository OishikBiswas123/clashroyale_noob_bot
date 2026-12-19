"""Elixir phase maths, spending plans and card-cycle beliefs."""

import pytest

from clashroyale_noob_bot.game.timer import Timer
from clashroyale_noob_bot.intelligence.economy import (
    AvailabilityStatus,
    ElixirModel,
    OpponentBelief,
    OpponentPlay,
    OwnCycle,
    Spend,
    next_hand,
    simulate_spending,
)


@pytest.fixture(scope="module")
def model() -> ElixirModel:
    return ElixirModel.from_game_data()


def test_phase_rates_and_multipliers(model: ElixirModel) -> None:
    assert model.seconds_per_elixir(0) == 2.8
    assert model.seconds_per_elixir(120) == 1.4
    assert model.seconds_per_elixir(240) == 0.93
    assert model.multiplier(0) == 1
    assert model.multiplier(120) == 2
    assert model.multiplier(240) == 3


def test_time_until_crosses_phase_boundary(model: ElixirModel) -> None:
    # From 4 elixir at 118s: 2s of single elixir gives 2/2.8, then the
    # remaining (2 - 2/2.8) elixir takes 1.4s each at double elixir.
    seconds = model.time_until(4, 6, 118)
    assert seconds == pytest.approx(2 + (2 - 2 / 2.8) * 1.4)


def test_time_until_impossible_above_cap(model: ElixirModel) -> None:
    assert model.time_until(2, 11, 0) is None
    assert model.time_until(9, 8, 0) == 0.0


def test_regeneration_reports_capacity_waste(model: ElixirModel) -> None:
    # 5.6s gives 2 elixir; from 9.5 only 0.5 fits, so 1.5 is wasted.
    elixir, wasted = model.advance(9.5, 0, 5.6)
    assert elixir == 10.0
    assert wasted == pytest.approx(1.5)


def test_future_elixir_caps_at_ten(model: ElixirModel) -> None:
    samples = model.future_elixir(9, 0, 5)
    assert samples[0] == (0.0, 9.0)
    assert samples[-1] == (5.0, 10.0)


def test_spending_plan_tracks_spend_waste_and_rejections(
    model: ElixirModel,
) -> None:
    plan = simulate_spending(
        model,
        start_elixir=6,
        elapsed_start=0,
        duration=10,
        spends=[
            Spend(9.0, 3.0, "late play"),
            Spend(1.0, 1.0, "cheap play"),
            Spend(2.0, 10.0, "unaffordable"),
            Spend(11.0, 1.0, "outside"),
        ],
    )
    # At t=1 elixir is 6.357, enough for cost 1. At t=9 it is ~8.86 minus 1.
    assert plan.spent == 4.0
    assert plan.final_elixir == pytest.approx(6 + 10 / 2.8 - 4)
    assert plan.wasted == 0.0
    assert [event[2] for event in plan.events] == ["cheap play", "late play"]
    reasons = {label: reason for _, label, reason in plan.rejected}
    assert reasons["unaffordable"] == "insufficient_elixir"
    assert reasons["outside"] == "outside_plan_horizon"


def test_spending_waste_is_reported(model: ElixirModel) -> None:
    # Starting at 6, 10 elixir to spend needs 4 elixir of regeneration = 11.2s.
    plan = simulate_spending(
        model,
        start_elixir=6,
        elapsed_start=0,
        duration=11.2,
        spends=[Spend(11.2, 10.0, "at cap")],
    )
    assert plan.final_elixir == pytest.approx(0.0)
    assert plan.wasted == pytest.approx(0.0)
    plan = simulate_spending(
        model,
        start_elixir=9,
        elapsed_start=0,
        duration=10,
        spends=[],
    )
    assert plan.final_elixir == 10.0
    assert plan.wasted == pytest.approx(10 / 2.8 - 1)
    # Holding at the cap for longer wastes every later point of regeneration.
    plan = simulate_spending(
        model,
        start_elixir=6,
        elapsed_start=0,
        duration=28,
        spends=[Spend(28.0, 10.0, "late")],
    )
    assert plan.final_elixir == pytest.approx(0.0)
    assert plan.wasted == pytest.approx(10.0 - 4.0)


def test_next_hand_rotates_next_card_in() -> None:
    cards = ["next", "a", "b", "c", "d"]
    assert next_hand(cards, 1) == ["b", "next", "a", "c", "d"]
    with pytest.raises(ValueError, match="played_index"):
        next_hand(cards, 4)


def test_own_cycle_after_play_rotates_full_deck() -> None:
    cycle = OwnCycle.from_order(["a", "b", "c", "d", "e", "f", "g", "h"])
    cycle = cycle.after_play(0)
    assert cycle.state.hand == ("b", "c", "d", "e")
    assert cycle.state.next == "f"
    assert cycle.state.rest == ("g", "h", "a")


def test_opponent_elixir_is_an_interval(model: ElixirModel) -> None:
    belief = OpponentBelief(model)
    low, high = belief.elixir_estimate(5.6)
    assert low == high == pytest.approx(8.0)
    belief.record_play(OpponentPlay("knight", elapsed=5.6, cost=3))
    low, high = belief.elixir_estimate(5.6)
    assert low == high == pytest.approx(5.0)


def test_unseen_spending_widens_lower_bound(model: ElixirModel) -> None:
    belief = OpponentBelief(model, unseen_cost_budget=2.0)
    low, high = belief.elixir_estimate(0)
    assert (low, high) == (4.0, 6.0)


def test_opponent_cycle_availability_is_probabilistic_not_asserted(
    model: ElixirModel,
) -> None:
    belief = OpponentBelief(
        model, deck=("a", "b", "c", "d", "e", "f", "g", "h")
    )
    unknown = belief.card_availability("a")
    assert unknown.status == AvailabilityStatus.UNKNOWN
    assert belief.hand_size_probability("a") == 0.5
    belief.record_play(OpponentPlay("a", 0.0, 3))
    cooling = belief.card_availability("a")
    assert cooling.status == AvailabilityStatus.COOLING_DOWN
    assert cooling.plays_until_available == 4
    for card in ("b", "c", "d", "e"):
        belief.record_play(OpponentPlay(card, 1.0, 3))
    assert belief.card_availability("a").status == AvailabilityStatus.IN_HAND
    assert belief.hand_size_probability("a") == 1.0
    assert belief.card_availability("z").probability_in_hand == 0.0


def test_opponent_timing_uncertainty_widens_lower_bound(
    model: ElixirModel,
) -> None:
    belief = OpponentBelief(
        model, unseen_cost_budget=3.0, timing_uncertainty=2.0
    )
    # 10/2.8 = 3.571 regenerated, starting at 6 => 9.571, minus 5 => 4.571
    low, high = belief.elixir_estimate(10.0)
    assert low == pytest.approx(max(0.0, 6.0 + 10.0 / 2.8 - 3.0 - 2.0))
    assert high == pytest.approx(6.0 + 10.0 / 2.8)


def test_opponent_waste_estimate_interval(model: ElixirModel) -> None:
    belief = OpponentBelief(model)
    belief.record_play(OpponentPlay("knight", elapsed=10.0, cost=3))
    low, high = belief.waste_estimate(10.0)
    assert high >= low
    assert low >= 0.0
    assert high >= 0.0


def test_battle_economy_not_in_battle_initially() -> None:
    from clashroyale_noob_bot.intelligence.economy import BattleEconomy

    economy = BattleEconomy()
    assert not economy.in_battle
    assert economy.timer_known is False
    assert economy.elixir_lower_bound == 0.0
    assert economy.cycle_queue is None
    snapshot = economy.snapshot()
    assert snapshot["in_battle"] is False
    assert any("currently tracked" in lim for lim in snapshot["limitations"])


def _make_battle_state(
    elixir: int = 6,
    cards: list | None = None,
    screen: object | None = None,
) -> object:
    from clashroyale_noob_bot.game.screens import ScreenName
    from clashroyale_noob_bot.game.state import State
    from clashroyale_noob_bot.game.timer import Timer
    from clashroyale_noob_bot.game.towers import Tower, Towers

    towers = Towers(
        left_enemy_princess=Tower(hp=3000.0),
        right_enemy_princess=Tower(hp=3000.0),
        left_ally_princess=Tower(hp=3000.0),
        right_ally_princess=Tower(hp=3000.0),
    )
    return State(
        allies=[],
        enemies=[],
        elixir=elixir,
        towers=towers,
        timer=Timer(time_left=180.0, overtime=False),
        cards=list(cards or []),
        ready=(0, 1, 2, 3),
        screen=screen or ScreenName.IN_GAME,
        buttons=[],
    )


def test_battle_economy_begin_battle_from_state() -> None:
    from clashroyale_noob_bot.intelligence.economy import BattleEconomy

    state = _make_battle_state(elixir=6)
    economy = BattleEconomy()
    economy.observe(state)
    assert economy.in_battle is True
    assert economy.timer_known is True
    assert economy.elixir_lower_bound == 6.0
    assert economy.observed_elixir == 6


def test_battle_economy_confirms_pending_play_and_rotates_cycle() -> None:
    from clashroyale_noob_bot.game.cards import Cards
    from clashroyale_noob_bot.intelligence.economy import BattleEconomy

    state = _make_battle_state(
        elixir=10,
        cards=[
            Cards.GIANT,
            Cards.ARCHERS,
            Cards.KNIGHT,
            Cards.MUSKETEER,
            Cards.FIREBALL,
        ],
    )
    economy = BattleEconomy()
    economy.observe(state)  # begin battle
    economy.record_intent(
        state, type("P", (), {"hand_index": 1})()
    )  # archers at index 1

    # Next frame: archers leaves hand, elixir drops
    state2 = _make_battle_state(
        elixir=7,
        cards=[
            Cards.GIANT,
            Cards.KNIGHT,
            Cards.MUSKETEER,
            Cards.FIREBALL,
            Cards.BABY_DRAGON,
        ],
    )
    economy.observe(state2)

    assert economy.in_battle is True
    # Elixir should be tracked: 10 - 3 (archers cost) = 7, but regen adds a bit
    assert economy.elixir_lower_bound == pytest.approx(7.0, abs=0.1)
    cycle = economy.cycle_queue
    assert cycle is not None
    assert (
        cycle[1] == "musketeer"
    )  # knight was played, musketeer shifts to hand slot 1


def test_battle_economy_pending_intent_expires() -> None:
    from clashroyale_noob_bot.game.cards import Cards
    from clashroyale_noob_bot.intelligence.economy import BattleEconomy

    state = _make_battle_state(
        elixir=10,
        cards=[
            Cards.GIANT,
            Cards.ARCHERS,
            Cards.KNIGHT,
            Cards.MUSKETEER,
            Cards.FIREBALL,
        ],
    )
    economy = BattleEconomy(intent_timeout=0.5)
    economy.observe(state)
    economy.record_intent(state, type("P", (), {"hand_index": 1})())

    # Advance time beyond timeout without confirmation
    state2 = _make_battle_state(
        elixir=10,
        cards=[
            Cards.GIANT,
            Cards.ARCHERS,
            Cards.KNIGHT,
            Cards.MUSKETEER,
            Cards.FIREBALL,
        ],
    )
    state2.timer = Timer(time_left=179.4, overtime=False)  # 0.6s later
    economy.observe(state2)

    assert economy._pending is None  # expired


def test_battle_economy_battle_reset_on_timer_backwards() -> None:
    from clashroyale_noob_bot.intelligence.economy import BattleEconomy

    state = _make_battle_state(elixir=6)
    state.timer = Timer(time_left=170.0, overtime=False)  # elapsed = 10s
    economy = BattleEconomy()
    economy.observe(state)
    assert economy.in_battle is True
    assert economy.model_elapsed == 10.0

    # New battle starts: timer goes back to 180 (elapsed = 0), which is backwards
    state2 = _make_battle_state(elixir=6)
    state2.timer = Timer(time_left=180.0, overtime=False)  # elapsed = 0s
    economy.observe(state2)

    assert economy.in_battle is True
    assert economy._battle_id == 2  # new battle started


def test_battle_economy_reset_on_non_game_screen() -> None:
    from clashroyale_noob_bot.game.screens import ScreenName
    from clashroyale_noob_bot.intelligence.economy import BattleEconomy

    state = _make_battle_state(elixir=6)
    economy = BattleEconomy()
    economy.observe(state)
    assert economy.in_battle is True

    # Leave battle
    state2 = _make_battle_state(elixir=6, screen=ScreenName.END_OF_GAME)
    economy.observe(state2)

    assert economy.in_battle is False


def test_battle_economy_opponent_timing_uncertainty() -> None:
    from clashroyale_noob_bot.game.cards import Cards
    from clashroyale_noob_bot.intelligence.economy import BattleEconomy

    state = _make_battle_state(elixir=6)
    economy = BattleEconomy()
    economy.observe(state)
    assert economy.in_battle is True

    # Opponent plays a card seen at elapsed ~5s (opponent_cards is separate from enemies)
    state2 = _make_battle_state(
        elixir=6,
        cards=[],
    )
    state2.opponent_cards = [Cards.KNIGHT]
    state2.timer = Timer(time_left=175.0, overtime=False)  # 5s elapsed
    economy.observe(state2)

    snap = economy.snapshot()
    opp = snap["opponent"]
    assert "knight" in opp["cards_seen"]
    assert opp["timing_uncertainty"] > 0


def test_battle_economy_spending_plan_from_tracker() -> None:
    from clashroyale_noob_bot.game.cards import Cards
    from clashroyale_noob_bot.intelligence.economy import BattleEconomy, Spend

    state = _make_battle_state(
        elixir=6,
        cards=[
            Cards.GIANT,
            Cards.ARCHERS,
            Cards.KNIGHT,
            Cards.MUSKETEER,
            Cards.FIREBALL,
        ],
    )
    economy = BattleEconomy()
    economy.observe(state)

    plan, notes = economy.plan_spending(
        spends=[Spend(5.0, 5.0, "giant"), Spend(10.0, 3.0, "archers")],
        duration=10.0,
    )
    assert plan.spent == 8.0
    assert len(notes) >= 1


def test_unknown_timer_reported_as_limitation() -> None:
    from clashroyale_noob_bot.game.timer import Timer
    from clashroyale_noob_bot.intelligence.economy import BattleEconomy

    state = _make_battle_state(elixir=6)
    state.timer = Timer(time_left=float("inf"), overtime=False)

    economy = BattleEconomy()
    snapshot = economy.observe(state)
    assert economy.timer_known is False
    assert any(
        "not read" in lim.lower() or "unknown" in lim.lower()
        for lim in snapshot["limitations"]
    )

"""Phase 6 Component 2: checked-in scenario corpus regression tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clashroyale_noob_bot.intelligence.scenarios import (
    ScenarioFixtureError,
    run_scenario_corpus,
    state_from_dict,
)

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = ROOT / "tests" / "scenarios"


def _load_fixture(name: str) -> dict[str, object]:
    return json.loads(
        (SCENARIO_DIR / f"{name}.json").read_text(encoding="utf-8")
    )


def test_state_from_dict_builds_a_battle_state() -> None:
    data = _load_fixture("giant_push")
    state = state_from_dict(data)
    assert state.elixir == 6
    assert state.screen.name == "IN_GAME"
    assert len(state.cards) == 5
    assert state.cards[0] is not None
    assert [c.name if c is not None else None for c in state.cards[1:]] == [
        "knight",
        "archers",
        "ice_spirit",
        "cannon",
    ]
    assert [e.unit.name for e in state.enemies] == ["giant", "musketeer"]
    assert state.towers.left_ally_princess.hp == 3000.0
    assert state.opponent_cards[0].name == "giant"


def test_all_checked_in_scenarios_pass() -> None:
    outcomes = run_scenario_corpus()
    assert outcomes, "expected at least one checked-in scenario"
    failures = [o for o in outcomes if not o.passed]
    assert not failures, f"{len(failures)} scenario(s) failed: " + ", ".join(
        o.name for o in failures
    )


def test_scenario_corpus_is_deterministic_on_rerun() -> None:
    outcomes = run_scenario_corpus()
    first = {o.name: o.chosen_card for o in outcomes}
    second = {o.name: o.chosen_card for o in run_scenario_corpus()}
    assert first == second


def test_malformed_fixture_raises() -> None:
    bad = _load_fixture("clear_board_offense")
    bad["towers"] = {"not_a_tower": 3000.0}
    with pytest.raises(ScenarioFixtureError, match="unknown tower name"):
        state_from_dict(bad)

    bad = _load_fixture("clear_board_offense")
    bad["hand"] = ["knight", "archers"]  # only two cards
    with pytest.raises(ScenarioFixtureError, match="hand must list exactly"):
        state_from_dict(bad)

    bad = _load_fixture("clear_board_offense")
    bad["elapsed"] = -5.0
    with pytest.raises(ScenarioFixtureError, match="elapsed must be"):
        state_from_dict(bad)

    bad = _load_fixture("clear_board_offense")
    bad["our_elixir"] = 11
    with pytest.raises(ScenarioFixtureError, match="our_elixir"):
        state_from_dict(bad)

    bad = {"name": "junk"}
    with pytest.raises(ScenarioFixtureError):
        state_from_dict(bad)

"""Declarative validation and replay harness."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

import clashroyale_noob_bot.intelligence.validation as validation_module
from clashroyale_noob_bot.intelligence.validation import (
    ValidationSpecError,
    load_validation_document,
    resolve_path,
    scenario_view,
    validate_document,
    validate_file,
    validate_scenario,
    validate_scenarios,
)

if TYPE_CHECKING:
    from pathlib import Path

_ARROWS_SCENARIO: dict[str, object] = {
    "enemies": [
        {
            "card": "archers",
            "unit": "archer",
            "point": [3.5, 24.4],
            "count": 1,
            "already_deployed": True,
        },
        {
            "card": "archers",
            "unit": "archer",
            "point": [4.5, 24.4],
            "count": 1,
            "already_deployed": True,
        },
    ],
    "towers": [{"name": "left_enemy_princess", "level": 11}],
    "spells": [
        {"card": "arrows", "point": [4.0, 24.6], "level": 11},
    ],
    "duration": 1.0,
}


def test_validation_scenario_checks_outcome_towers_kills_and_gaps() -> None:
    spec: dict[str, object] = {
        "name": "arrows clear two archers",
        "scenario": _ARROWS_SCENARIO,
        "assertions": [
            {"path": "kills.ally", "equals": 2},
            {"path": "damage_to_towers.ally", "equals": 75},
            {"path": "tower_hp_after.left_enemy_princess", "approx": 2977},
            {"path": "spell_damage.ally", "min": 683, "max": 683},
            {"path": "incomplete_reasons", "contains": "multi-wave"},
            {"path": "complete", "equals": False},
            {"path": "surviving_counts.enemy.archer", "exists": False},
            {"path": "duration", "gt": 0},
            {"path": "ticks", "one_of": [1, 2, 3]},
            {"path": "incomplete_reasons", "length": 1},
            {"path": "status", "not_contains": "failed"},
        ],
    }
    report = validate_scenario(spec)
    assert report.name == "arrows clear two archers"
    assert report.passed
    assert report.deterministic
    assert report.failures == ()
    assert report.outcome["enemy_unit_damage"] == 608
    assert len(report.checks) == 12
    assert all(check.passed for check in report.checks)
    data = report.to_dict()
    assert data["passed"] is True
    assert data["outcome"]["enemy_tower_damage"] == 75
    assert data["incomplete_reasons"] == [
        "arrows: multi-wave spell timing collapsed into one cast"
    ]


def test_validation_scenario_failures_report_expected_and_actual() -> None:
    spec: dict[str, object] = {
        "name": "wrong expectation",
        "scenario": _ARROWS_SCENARIO,
        "assertions": [
            {"path": "kills.ally", "equals": 1, "name": "kills check"},
            {"path": "no.such.path", "equals": 0},
        ],
    }
    report = validate_scenario(spec)
    assert not report.passed
    assert len(report.failures) == 2
    first = report.failures[0]
    assert first.name == "kills check"
    assert first.expected == 1
    assert first.actual == 2
    missing = report.failures[1]
    assert missing.missing is True
    assert missing.actual is None
    assert missing.passed is False


def test_validation_reruns_deterministically_even_if_asked_not_to() -> None:
    spec: dict[str, object] = {
        "scenario": _ARROWS_SCENARIO,
        "assertions": [{"path": "kills.ally", "equals": 2}],
        "deterministic": False,
    }
    report = validate_scenario(spec)
    assert report.passed
    assert report.deterministic  # flag only skips the comparison run


def test_validation_detects_non_deterministic_simulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    real_run = validation_module.run_simulation

    def flaky_run(*args: object, **kwargs: object) -> object:
        calls.append(1)
        result = real_run(*args, **kwargs)
        if len(calls) == 2:
            return validation_module.SimulationResult(
                **{**result.__dict__, "ticks": result.ticks + 1}
            )
        return result

    monkeypatch.setattr(validation_module, "run_simulation", flaky_run)
    report = validate_scenario(
        {
            "name": "flaky",
            "scenario": _ARROWS_SCENARIO,
            "assertions": [{"path": "kills.ally", "equals": 2}],
        }
    )
    assert len(calls) == 2
    assert not report.deterministic
    assert not report.passed
    assert any(failure.path == "deterministic" for failure in report.failures)


def test_validation_spec_errors_name_the_problem() -> None:
    with pytest.raises(ValidationSpecError, match="must be an object"):
        validate_scenario([])  # type: ignore[arg-type]
    with pytest.raises(ValidationSpecError, match="unknown field"):
        validate_scenario({"scenario": _ARROWS_SCENARIO, "bogus": 1})
    with pytest.raises(ValidationSpecError, match="'scenario' object"):
        validate_scenario({})
    with pytest.raises(ValidationSpecError, match="invalid scenario"):
        validate_scenario({"scenario": {"duration": 0}})
    with pytest.raises(ValidationSpecError, match="must be a list"):
        validate_scenario({"scenario": _ARROWS_SCENARIO, "assertions": "x"})
    with pytest.raises(ValidationSpecError, match="elixir_spent"):
        validate_scenario({"scenario": _ARROWS_SCENARIO, "elixir_spent": -1})
    with pytest.raises(ValidationSpecError, match="assertions\\[0\\]"):
        validate_scenario(
            {"scenario": _ARROWS_SCENARIO, "assertions": [{"path": "kills"}]}
        )
    with pytest.raises(ValidationSpecError, match="unknown field"):
        validate_scenario(
            {
                "scenario": _ARROWS_SCENARIO,
                "assertions": [{"path": "kills.ally", "bogus": 1}],
            }
        )
    with pytest.raises(ValidationSpecError, match="needs one of"):
        validate_scenario(
            {
                "scenario": _ARROWS_SCENARIO,
                "assertions": [{"path": "kills.ally"}],
            }
        )
    with pytest.raises(ValidationSpecError, match="'approx' must be a number"):
        validate_scenario(
            {
                "scenario": _ARROWS_SCENARIO,
                "assertions": [{"path": "kills.ally", "approx": "2"}],
            }
        )
    with pytest.raises(ValidationSpecError, match="'one_of' must be a list"):
        validate_scenario(
            {
                "scenario": _ARROWS_SCENARIO,
                "assertions": [{"path": "kills.ally", "one_of": 2}],
            }
        )
    with pytest.raises(ValidationSpecError, match="must be true or false"):
        validate_scenario(
            {
                "scenario": _ARROWS_SCENARIO,
                "assertions": [{"path": "kills.ally", "exists": 1}],
            }
        )
    with pytest.raises(ValidationSpecError, match="tolerance"):
        validate_scenario(
            {
                "scenario": _ARROWS_SCENARIO,
                "assertions": [
                    {"path": "kills.ally", "approx": 2, "tolerance": -1}
                ],
            }
        )


def test_validation_batch_and_file_round_trip(tmp_path: Path) -> None:
    specs = [
        {
            "name": "ok",
            "scenario": _ARROWS_SCENARIO,
            "assertions": [{"path": "kills.ally", "equals": 2}],
            "elixir_spent": 3,
        },
        {
            "name": "fails",
            "scenario": _ARROWS_SCENARIO,
            "assertions": [{"path": "kills.ally", "equals": 0}],
        },
    ]
    reports = validate_scenarios(specs)
    assert [report.passed for report in reports] == [True, False]
    assert reports[0].outcome["elixir_spent"] == 3.0
    path = tmp_path / "replays.json"
    path.write_text(
        json.dumps({"scenarios": specs}),
        encoding="utf-8",
    )
    document = load_validation_document(path)
    assert [report.name for report in validate_document(document)] == [
        "ok",
        "fails",
    ]
    assert [report.name for report in validate_file(path)] == ["ok", "fails"]
    with pytest.raises(ValidationSpecError, match="requires a 'scenarios'"):
        validate_document({})
    with pytest.raises(ValidationSpecError, match="couldn't read"):
        validate_file(tmp_path / "missing.json")
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValidationSpecError, match="couldn't read"):
        load_validation_document(path)
    with pytest.raises(ValidationSpecError, match="must be a list"):
        validate_scenarios({"scenario": _ARROWS_SCENARIO})  # type: ignore[arg-type]


def test_scenario_view_and_path_resolution() -> None:
    report = validate_scenario(
        {
            "scenario": _ARROWS_SCENARIO,
            "assertions": [{"path": "kills.ally", "equals": 2}],
            "elixir_spent": 3,
        }
    )
    view = scenario_view(report.result, elixir_spent=3)
    assert view["kills"] == {"ally": 2, "enemy": 0}
    assert resolve_path(view, "outcome.elixir_spent") == 3.0
    assert resolve_path(view, "surviving_counts.enemy") == {}
    assert resolve_path(view, "missing.path") is not None
    with pytest.raises(ValidationSpecError, match="must not be empty"):
        resolve_path(view, "")

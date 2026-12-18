"""Declarative validation and replay harness for intelligence scenarios.

A validation document describes one or more simulator scenarios together with
assertions about the outcome, towers, kills, surviving units and modelling
gaps. Every scenario is rerun by default to catch non-determinism. This is the
same kind of scenario JSON accepted by the API's simulation endpoint, so a
behaviour can be captured as a regression test and replayed from a file.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from typing import cast

from clashroyale_noob_bot.intelligence.catalog import Catalog, default_catalog
from clashroyale_noob_bot.intelligence.simulator import (
    Side,
    SimulationResult,
    run_simulation,
)
from clashroyale_noob_bot.intelligence.strategy import (
    ScenarioError,
    outcome_vector,
    scenario_from_dict,
)

_MISSING = object()

_SPEC_KEYS = frozenset(
    {
        "name",
        "description",
        "scenario",
        "assertions",
        "elixir_spent",
        "deterministic",
    }
)
_ASSERTION_KEYS = frozenset(
    {
        "name",
        "path",
        "equals",
        "approx",
        "tolerance",
        "min",
        "max",
        "gt",
        "lt",
        "contains",
        "not_contains",
        "length",
        "one_of",
        "exists",
    }
)
_OPERATORS = (
    "equals",
    "approx",
    "min",
    "max",
    "gt",
    "lt",
    "contains",
    "not_contains",
    "length",
    "one_of",
    "exists",
)


class ValidationSpecError(ValueError):
    """A validation document or assertion is malformed."""


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _json_value(value: object) -> object:
    if value is _MISSING:
        return None
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


@dataclass(frozen=True)
class AssertionResult:
    """One operator check against a path in the simulation view."""

    name: str
    path: str
    operator: str
    expected: object
    actual: object
    passed: bool
    tolerance: float | None = None
    missing: bool = False

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "name": self.name,
            "path": self.path,
            "operator": self.operator,
            "expected": _json_value(self.expected),
            "actual": _json_value(self.actual),
            "passed": self.passed,
        }
        if self.tolerance is not None:
            result["tolerance"] = self.tolerance
        if self.missing:
            result["missing"] = True
        return result


@dataclass(frozen=True)
class ValidationReport:
    """The outcome of validating one named scenario."""

    name: str
    passed: bool
    deterministic: bool
    checks: tuple[AssertionResult, ...]
    failures: tuple[AssertionResult, ...]
    result: SimulationResult
    elixir_spent: float
    outcome: dict[str, float]

    @property
    def incomplete_reasons(self) -> tuple[str, ...]:
        return self.result.incomplete_reasons

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "passed": self.passed,
            "deterministic": self.deterministic,
            "checks": [check.to_dict() for check in self.checks],
            "failures": [failure.to_dict() for failure in self.failures],
            "status": self.result.status,
            "duration": self.result.duration,
            "ticks": self.result.ticks,
            "complete": self.result.complete,
            "incomplete_reasons": list(self.result.incomplete_reasons),
            "damage_to_towers": dict(self.result.damage_to_towers),
            "damage_to_units": dict(self.result.damage_to_units),
            "kills": dict(self.result.kills),
            "towers_destroyed": dict(self.result.towers_destroyed),
            "spell_damage": dict(self.result.spell_damage),
            "tower_hp_before": dict(self.result.tower_hp_before),
            "tower_hp_after": dict(self.result.tower_hp_after),
            "outcome": dict(self.outcome),
            "elixir_spent": self.elixir_spent,
        }


def scenario_view(
    result: SimulationResult,
    *,
    elixir_spent: float = 0.0,
) -> dict[str, object]:
    """A JSON-friendly view of a simulation used by assertion paths."""
    surviving_counts: dict[str, dict[str, int]] = {}
    surviving: dict[str, list[dict[str, object]]] = {}
    for side in Side:
        survivors = result.surviving(side)
        surviving_counts[side.value] = dict(
            Counter(snapshot.unit_key for snapshot in survivors)
        )
        surviving[side.value] = [
            {
                "unit_key": snapshot.unit_key,
                "name": snapshot.name,
                "hp": snapshot.hp,
                "max_hp": snapshot.max_hp,
                "shield": snapshot.shield,
                "x": snapshot.x,
                "y": snapshot.y,
            }
            for snapshot in survivors
        ]
    return {
        "status": result.status,
        "complete": result.complete,
        "duration": result.duration,
        "ticks": result.ticks,
        "incomplete_reasons": list(result.incomplete_reasons),
        "damage_to_towers": dict(result.damage_to_towers),
        "damage_to_units": dict(result.damage_to_units),
        "kills": dict(result.kills),
        "towers_destroyed": dict(result.towers_destroyed),
        "spell_damage": dict(result.spell_damage),
        "tower_hp_before": dict(result.tower_hp_before),
        "tower_hp_after": dict(result.tower_hp_after),
        "outcome": outcome_vector(result, elixir_spent=elixir_spent),
        "remaining_hp": {
            side.value: result.remaining_hp(side) for side in Side
        },
        "surviving_counts": surviving_counts,
        "surviving": surviving,
        "event_count": len(result.events),
    }


def resolve_path(view: object, path: str) -> object:
    """Resolve a dotted path in the scenario view, or return a sentinel."""
    if not path:
        raise ValidationSpecError("assertion path must not be empty")
    current: object = view
    for part in path.split("."):
        if isinstance(current, Mapping):
            if part not in current:
                return _MISSING
            current = current[part]
        elif isinstance(current, (list, tuple)) and part.isdigit():
            index = int(part)
            if not 0 <= index < len(current):
                return _MISSING
            current = current[index]
        else:
            return _MISSING
    return current


def _compare(
    operator: str,
    actual: object,
    expected: object,
    tolerance: float,
) -> bool:
    if operator == "exists":
        if not isinstance(expected, bool):
            raise ValidationSpecError("'exists' must be true or false")
        return (actual is not _MISSING) is expected
    if actual is _MISSING:
        return False
    if operator == "one_of":
        if not isinstance(expected, (list, tuple)):
            raise ValidationSpecError("'one_of' must be a list")
        return actual in expected
    if operator == "equals":
        return bool(actual == expected)
    if operator == "length":
        if not _is_number(expected):
            raise ValidationSpecError("'length' must be a number")
        if not isinstance(actual, (str, list, tuple, Mapping)):
            return False
        return len(actual) == expected
    if operator in {"approx", "min", "max", "gt", "lt"}:
        if not _is_number(expected):
            raise ValidationSpecError(f"'{operator}' must be a number")
        if not _is_number(actual):
            return False
    if operator == "approx":
        return isclose(
            float(cast("int | float", actual)),
            float(cast("int | float", expected)),
            rel_tol=0.0,
            abs_tol=tolerance,
        )
    if operator == "min":
        return float(cast("int | float", actual)) >= float(
            cast("int | float", expected)
        )
    if operator == "max":
        return float(cast("int | float", actual)) <= float(
            cast("int | float", expected)
        )
    if operator == "gt":
        return float(cast("int | float", actual)) > float(
            cast("int | float", expected)
        )
    if operator == "lt":
        return float(cast("int | float", actual)) < float(
            cast("int | float", expected)
        )
    if operator == "contains":
        if isinstance(actual, str):
            return str(expected) in actual
        if isinstance(actual, Mapping):
            return expected in actual
        if isinstance(actual, (list, tuple, set)):
            return any(
                item == expected
                or (
                    isinstance(item, str)
                    and isinstance(expected, str)
                    and expected in item
                )
                for item in actual
            )
        return False
    if operator == "not_contains":
        if isinstance(actual, str):
            return str(expected) not in actual
        if isinstance(actual, Mapping):
            return expected not in actual
        if isinstance(actual, (list, tuple, set)):
            return not any(
                item == expected
                or (
                    isinstance(item, str)
                    and isinstance(expected, str)
                    and expected in item
                )
                for item in actual
            )
        return False
    raise ValidationSpecError(f"unknown assertion operator {operator!r}")


def _assertion_results(
    raw: object,
    index: int,
    view: Mapping[str, object],
) -> list[AssertionResult]:
    context = f"scenario.assertions[{index}]"
    if not isinstance(raw, Mapping):
        raise ValidationSpecError(f"{context} must be an object")
    for key in raw:
        if not isinstance(key, str):
            raise ValidationSpecError(f"{context} keys must be strings")
    unknown = sorted(set(raw) - _ASSERTION_KEYS)
    if unknown:
        raise ValidationSpecError(
            f"{context}: unknown field(s) {', '.join(unknown)}"
        )
    path = raw.get("path")
    if not isinstance(path, str) or not path:
        raise ValidationSpecError(f"{context}.path is required")
    present = [name for name in _OPERATORS if name in raw]
    if not present:
        raise ValidationSpecError(
            f"{context} needs one of: {', '.join(_OPERATORS)}"
        )
    tolerance = raw.get("tolerance", 1e-6)
    if not _is_number(tolerance) or not isfinite(float(tolerance)):
        raise ValidationSpecError(
            f"{context}.tolerance must be a finite number"
        )
    if float(cast("int | float", tolerance)) < 0:
        raise ValidationSpecError(f"{context}.tolerance must be >= 0")
    custom_name = raw.get("name")
    if custom_name is not None and (
        not isinstance(custom_name, str) or not custom_name
    ):
        raise ValidationSpecError(f"{context}.name must be a non-empty string")
    actual = resolve_path(view, path)
    results = []
    for operator in present:
        expected = raw[operator]
        passed = _compare(
            operator,
            actual,
            expected,
            float(cast("int | float", tolerance)),
        )
        name = (
            f"{custom_name}:{operator}"
            if custom_name is not None and len(present) > 1
            else (custom_name or f"{path} {operator}")
        )
        results.append(
            AssertionResult(
                name=name,
                path=path,
                operator=operator,
                expected=expected,
                actual=None if actual is _MISSING else actual,
                passed=passed,
                tolerance=(
                    float(cast("int | float", tolerance))
                    if operator == "approx"
                    else None
                ),
                missing=actual is _MISSING,
            )
        )
    return results


def validate_scenario(
    spec: Mapping[str, object],
    *,
    catalog: Catalog | None = None,
) -> ValidationReport:
    """Run one scenario spec and check its assertions."""
    if not isinstance(spec, Mapping):
        raise ValidationSpecError("validation scenario must be an object")
    for key in spec:
        if not isinstance(key, str):
            raise ValidationSpecError(
                "validation scenario keys must be strings"
            )
    unknown = sorted(set(spec) - _SPEC_KEYS)
    if unknown:
        raise ValidationSpecError(
            f"validation scenario: unknown field(s) {', '.join(unknown)}"
        )
    scenario_raw = spec.get("scenario")
    if not isinstance(scenario_raw, Mapping):
        raise ValidationSpecError(
            "validation scenario requires a 'scenario' object"
        )
    try:
        scenario = scenario_from_dict(scenario_raw)
    except ScenarioError as error:
        raise ValidationSpecError(f"invalid scenario: {error}") from error
    elixir_spent = spec.get("elixir_spent", 0.0)
    if not _is_number(elixir_spent) or not isfinite(float(elixir_spent)):
        raise ValidationSpecError(
            "validation scenario 'elixir_spent' must be a finite number"
        )
    if float(cast("int | float", elixir_spent)) < 0:
        raise ValidationSpecError(
            "validation scenario 'elixir_spent' must be >= 0"
        )
    deterministic_requested = spec.get("deterministic", True)
    if not isinstance(deterministic_requested, bool):
        raise ValidationSpecError(
            "validation scenario 'deterministic' must be true or false"
        )
    raw_assertions = spec.get("assertions", ())
    if not isinstance(raw_assertions, Sequence) or isinstance(
        raw_assertions, (str, bytes)
    ):
        raise ValidationSpecError(
            "validation scenario 'assertions' must be a list"
        )
    catalog = catalog or default_catalog()
    result = run_simulation(scenario, catalog=catalog)
    deterministic = True
    if deterministic_requested:
        deterministic = result == run_simulation(scenario, catalog=catalog)
    view = scenario_view(
        result, elixir_spent=float(cast("int | float", elixir_spent))
    )
    checks: list[AssertionResult] = []
    for index, raw in enumerate(raw_assertions):
        checks.extend(_assertion_results(raw, index, view))
    failures = [check for check in checks if not check.passed]
    if not deterministic:
        failures.append(
            AssertionResult(
                name="deterministic rerun",
                path="deterministic",
                operator="equals",
                expected=True,
                actual=False,
                passed=False,
            )
        )
    name = spec.get("name")
    if name is None:
        name = f"scenario-{len(checks)}"
    elif not isinstance(name, str) or not name:
        raise ValidationSpecError(
            "validation scenario 'name' must be a non-empty string"
        )
    return ValidationReport(
        name=name,
        passed=not failures,
        deterministic=deterministic,
        checks=tuple(checks),
        failures=tuple(failures),
        result=result,
        elixir_spent=float(cast("int | float", elixir_spent)),
        outcome=cast("dict[str, float]", view["outcome"]),
    )


def validate_scenarios(
    specs: Sequence[Mapping[str, object]],
    *,
    catalog: Catalog | None = None,
) -> list[ValidationReport]:
    """Validate a list of named scenario specs, keeping every report."""
    if isinstance(specs, (str, bytes, Mapping)):
        raise ValidationSpecError("scenarios must be a list of objects")
    return [validate_scenario(spec, catalog=catalog) for spec in specs]


def load_validation_document(path: str | Path) -> dict[str, object]:
    """Read a JSON validation document from disk."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValidationSpecError(
            f"couldn't read validation document {path!s}: {error}"
        ) from error
    if not isinstance(data, dict):
        raise ValidationSpecError("validation document must be an object")
    return data


def validate_document(
    document: Mapping[str, object],
    *,
    catalog: Catalog | None = None,
) -> list[ValidationReport]:
    """Validate a document with a ``scenarios`` list."""
    scenarios = document.get("scenarios")
    if not isinstance(scenarios, list):
        raise ValidationSpecError(
            "validation document requires a 'scenarios' list"
        )
    return validate_scenarios(scenarios, catalog=catalog)


def validate_file(
    path: str | Path,
    *,
    catalog: Catalog | None = None,
) -> list[ValidationReport]:
    """Load and validate a JSON validation document."""
    return validate_document(load_validation_document(path), catalog=catalog)


__all__ = [
    "AssertionResult",
    "ValidationReport",
    "ValidationSpecError",
    "load_validation_document",
    "resolve_path",
    "scenario_view",
    "validate_document",
    "validate_file",
    "validate_scenario",
    "validate_scenarios",
]

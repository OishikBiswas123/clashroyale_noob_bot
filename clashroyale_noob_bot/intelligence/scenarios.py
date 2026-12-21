"""Checked-in battle scenarios and regression checks for the strategy engine.

A scenario fixture is a small JSON description of one observed battle
snapshot -- timer, elixir, towers, both hands and the units on the field --
together with a few semantic expectations about the decision the engine
should reach (for example "a tank threat is present" or "the defense gate
recognises a threat"). Fixtures are replayed through the same
:class:`~clashroyale_noob_bot.intelligence.strategy.StrategyEngine` the bot
uses, so a behaviour change shows up as a failing fixture rather than a
silent regression.

The fixtures live in ``tests/scenarios`` and are loaded by the test-suite.
This module only encodes the fixture format and runs it; it does not invent
battle states or rank plays.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from clashroyale_noob_bot.game.cards import Cards
from clashroyale_noob_bot.game.screens import ScreenName
from clashroyale_noob_bot.game.state import State
from clashroyale_noob_bot.game.timer import Timer
from clashroyale_noob_bot.game.towers import Tower, Towers
from clashroyale_noob_bot.game.units import Position, UnitDetection, Units
from clashroyale_noob_bot.intelligence.catalog import Catalog, default_catalog
from clashroyale_noob_bot.intelligence.strategy import (
    DecisionRecord,
    StrategyEngine,
    StrategySettings,
)

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "tests" / "scenarios"

_TOWER_NAMES = (
    "left_ally_princess",
    "right_ally_princess",
    "ally_king",
    "left_enemy_princess",
    "right_enemy_princess",
    "enemy_king",
)
_FIXTURE_KEYS = frozenset(
    {
        "name",
        "description",
        "elapsed",
        "our_elixir",
        "opponent_cards",
        "hand",
        "next",
        "allies",
        "enemies",
        "towers",
        "checks",
        "baseline",
    }
)
_CHECK_KEYS = frozenset(
    {
        "defense_expected",
        "offense_expected",
        "tank_present",
        "defense_action",
        "chosen_card",
        "situation",
    }
)


class ScenarioFixtureError(ValueError):
    """A scenario fixture is malformed."""


@dataclass(frozen=True)
class ScenarioCheck:
    """One expectation about the engine's decision on a fixture."""

    name: str
    expected: object
    actual: object
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "expected": self.expected,
            "actual": self.actual,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class ScenarioOutcome:
    """The replayed decision for one fixture plus its check results."""

    name: str
    description: str
    chosen_card: str | None
    chosen_score: float
    defense_action: str
    defense_threatened: bool
    defense_urgent: bool
    situation: str
    threat_cards: tuple[str, ...]
    tank_threats: tuple[str, ...]
    checks: tuple[ScenarioCheck, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "chosen_card": self.chosen_card,
            "chosen_score": round(self.chosen_score, 4),
            "defense_action": self.defense_action,
            "defense_threatened": self.defense_threatened,
            "defense_urgent": self.defense_urgent,
            "situation": self.situation,
            "threat_cards": list(self.threat_cards),
            "tank_threats": list(self.tank_threats),
            "checks": [check.to_dict() for check in self.checks],
            "passed": self.passed,
        }


def _unit_detection(raw: object) -> UnitDetection:
    if not isinstance(raw, Mapping):
        raise ScenarioFixtureError("unit entry must be an object")
    card = raw.get("card")
    x = raw.get("x")
    y = raw.get("y")
    if not isinstance(card, str) or not card:
        raise ScenarioFixtureError("unit entry requires a card name")
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        raise ScenarioFixtureError("unit entry x must be a number")
    if not isinstance(y, (int, float)) or isinstance(y, bool):
        raise ScenarioFixtureError("unit entry y must be a number")
    try:
        unit = Units.by_name(card)
    except KeyError as error:
        raise ScenarioFixtureError(f"unknown unit {card!r}") from error
    return UnitDetection(unit, Position(1.0, int(x), int(y)))


def _cards(raw: object, *, context: str) -> list:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ScenarioFixtureError(f"{context} must be a list of card names")
    result: list = []
    for item in raw:
        if item is None:
            result.append(None)
            continue
        if not isinstance(item, str):
            raise ScenarioFixtureError(f"{context} entries must be card names")
        try:
            result.append(Cards.by_name(item))
        except KeyError as error:
            raise ScenarioFixtureError(
                f"{context}: unknown card {item!r}"
            ) from error
    return result


def _towers(raw: object) -> Towers:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ScenarioFixtureError("towers must be an object")
    unknown = sorted(set(raw) - set(_TOWER_NAMES))
    if unknown:
        raise ScenarioFixtureError(
            f"towers: unknown tower name(s) {', '.join(unknown)}"
        )
    hp_by_name = {}
    for name in _TOWER_NAMES:
        value = raw.get(name, 3000.0)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ScenarioFixtureError(f"tower {name} hp must be a number")
        hp_by_name[name] = float(value)
    return Towers(
        left_enemy_princess=Tower(hp=hp_by_name["left_enemy_princess"]),
        right_enemy_princess=Tower(hp=hp_by_name["right_enemy_princess"]),
        left_ally_princess=Tower(hp=hp_by_name["left_ally_princess"]),
        right_ally_princess=Tower(hp=hp_by_name["right_ally_princess"]),
        enemy_king=Tower(hp=hp_by_name["enemy_king"]),
        ally_king=Tower(hp=hp_by_name["ally_king"]),
    )


def state_from_dict(data: Mapping[str, object]) -> State:
    """Build a live-battle :class:`State` from a scenario fixture mapping.

    The fixture is untrusted input: every field is checked and a malformed
    fixture raises :class:`ScenarioFixtureError` with the offending field.
    """
    if not isinstance(data, Mapping):
        raise ScenarioFixtureError("scenario fixture must be an object")
    for key in data:
        if not isinstance(key, str):
            raise ScenarioFixtureError("scenario fixture keys must be strings")
    unknown = sorted(set(data) - _FIXTURE_KEYS)
    if unknown:
        raise ScenarioFixtureError(
            f"scenario fixture: unknown field(s) {', '.join(unknown)}"
        )
    elapsed = data.get("elapsed", 0.0)
    if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool):
        raise ScenarioFixtureError("elapsed must be a number")
    if float(elapsed) < 0:
        raise ScenarioFixtureError("elapsed must be >= 0")
    elixir = data.get("our_elixir", 0)
    if not isinstance(elixir, (int, float)) or isinstance(elixir, bool):
        raise ScenarioFixtureError("our_elixir must be a number")
    if not 0 <= float(elixir) <= 10:
        raise ScenarioFixtureError("our_elixir must be between 0 and 10")

    hand = _cards(data.get("hand", []), context="hand")
    if len(hand) != 4:
        raise ScenarioFixtureError("hand must list exactly four cards")
    next_card = data.get("next")
    if next_card is not None and not isinstance(next_card, str):
        raise ScenarioFixtureError("next must be a card name or null")
    next_list = []
    if next_card is None:
        next_list.append(None)
    else:
        try:
            next_list.append(Cards.by_name(next_card))
        except KeyError as error:
            raise ScenarioFixtureError(
                f"next: unknown card {next_card!r}"
            ) from error

    allies_raw = data.get("allies", [])
    enemies_raw = data.get("enemies", [])
    if not isinstance(allies_raw, Sequence) or isinstance(
        allies_raw, (str, bytes)
    ):
        raise ScenarioFixtureError("allies must be a list")
    if not isinstance(enemies_raw, Sequence) or isinstance(
        enemies_raw, (str, bytes)
    ):
        raise ScenarioFixtureError("enemies must be a list")

    opponent_cards = data.get("opponent_cards", [])
    opponent_list: list = []
    if not isinstance(opponent_cards, Sequence) or isinstance(
        opponent_cards, (str, bytes)
    ):
        raise ScenarioFixtureError("opponent_cards must be a list")
    for item in opponent_cards:
        if not isinstance(item, str):
            raise ScenarioFixtureError(
                "opponent_cards entries must be card names"
            )
        try:
            opponent_list.append(Cards.by_name(item))
        except KeyError as error:
            raise ScenarioFixtureError(
                f"opponent_cards: unknown card {item!r}"
            ) from error

    return State(
        allies=[_unit_detection(item) for item in allies_raw],
        enemies=[_unit_detection(item) for item in enemies_raw],
        elixir=int(elixir),
        towers=_towers(data.get("towers")),
        timer=Timer(time_left=180.0 - float(elapsed), overtime=False),
        cards=[*next_list, *hand],
        ready=[0, 1, 2, 3],
        screen=ScreenName.IN_GAME,
        opponent_cards=opponent_list,
        buttons=[],
    )


def _tactic_threats(decision: DecisionRecord) -> list[Mapping[str, object]]:
    tactics = decision.tactics
    if not isinstance(tactics, Mapping):
        return []
    threats = tactics.get("threats", ())
    if not isinstance(threats, Sequence) or isinstance(threats, (str, bytes)):
        return []
    return [item for item in threats if isinstance(item, Mapping)]


def _evaluate_checks(
    checks_raw: object,
    decision: DecisionRecord,
) -> tuple[ScenarioCheck, ...]:
    if checks_raw is None:
        return ()
    if not isinstance(checks_raw, Mapping):
        raise ScenarioFixtureError("checks must be an object")
    unknown = sorted(set(checks_raw) - _CHECK_KEYS)
    if unknown:
        raise ScenarioFixtureError(
            f"checks: unknown field(s) {', '.join(unknown)}"
        )
    threats = _tactic_threats(decision)
    # ``is_tank`` is a property on EnemyThreat, not a payload key; the raw
    # role tags are what travel in the JSON-friendly tactics payload.
    tank_cards = tuple(
        str(item.get("card_key"))
        for item in threats
        if "tank" in (item.get("roles") or ())
    )
    defense = decision.defense if isinstance(decision.defense, Mapping) else {}
    checks: list[ScenarioCheck] = []

    def add(name: str, expected: object, actual: object, passed: bool) -> None:
        checks.append(
            ScenarioCheck(
                name=name,
                expected=expected,
                actual=actual,
                passed=passed,
            )
        )

    if "defense_expected" in checks_raw:
        expected = bool(checks_raw["defense_expected"])
        actual = bool(defense.get("threatened", False))
        add("defense_expected", expected, actual, actual is expected)
    if "defense_action" in checks_raw:
        expected = str(checks_raw["defense_action"])
        actual = str(defense.get("action", ""))
        add("defense_action", expected, actual, actual == expected)
    if "offense_expected" in checks_raw:
        expected = bool(checks_raw["offense_expected"])
        actual = decision.chosen is not None
        add("offense_expected", expected, actual, actual is expected)
    if "tank_present" in checks_raw:
        expected = bool(checks_raw["tank_present"])
        actual = bool(tank_cards)
        add(
            "tank_present",
            expected,
            actual,
            actual is expected,
        )
    if "chosen_card" in checks_raw:
        # A baseline snapshot: the engine must still pick the same card.
        expected = checks_raw["chosen_card"]
        actual = decision.chosen_card
        add("chosen_card", expected, actual, actual == expected)
    if "situation" in checks_raw:
        expected = str(checks_raw["situation"])
        actual = str(decision.tactics.get("situation", ""))
        add("situation", expected, actual, actual == expected)
    return tuple(checks)


def run_scenario(
    data: Mapping[str, object],
    *,
    settings: StrategySettings | None = None,
    catalog: Catalog | None = None,
) -> ScenarioOutcome:
    """Replay one scenario fixture through the strategy engine."""
    state = state_from_dict(data)
    engine = StrategyEngine(
        settings=settings or StrategySettings(),
        catalog=catalog or default_catalog(),
    )
    decision = engine.evaluate(state)
    name = data.get("name")
    description = data.get("description", "")
    threats = _tactic_threats(decision)
    threat_cards = tuple(str(item.get("card_key")) for item in threats)
    tank_cards = tuple(
        str(item.get("card_key"))
        for item in threats
        if "tank" in (item.get("roles") or ())
    )
    defense = decision.defense if isinstance(decision.defense, Mapping) else {}
    checks = _evaluate_checks(data.get("checks"), decision)
    return ScenarioOutcome(
        name=str(name) if isinstance(name, str) else "unnamed",
        description=str(description),
        chosen_card=decision.chosen_card,
        chosen_score=decision.chosen_score,
        defense_action=str(defense.get("action", "")),
        defense_threatened=bool(defense.get("threatened", False)),
        defense_urgent=bool(defense.get("urgent", False)),
        situation=str(decision.tactics.get("situation", "")),
        threat_cards=threat_cards,
        tank_threats=tank_cards,
        checks=checks,
    )


def load_scenario_corpus(
    directory: str | Path = SCENARIO_DIR,
) -> list[dict[str, object]]:
    """Load every numeric-named ``*.json`` fixture from ``directory``."""
    root = Path(directory)
    if not root.is_dir():
        raise ScenarioFixtureError(
            f"scenario directory {root!s} does not exist"
        )
    fixtures: list[dict[str, object]] = []
    for path in sorted(root.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ScenarioFixtureError(
                f"couldn't read scenario {path.name}: {error}"
            ) from error
        if not isinstance(data, dict):
            raise ScenarioFixtureError(
                f"scenario {path.name} must contain an object"
            )
        data = cast("dict[str, object]", data)
        data.setdefault("name", path.stem)
        # Validate eagerly so a malformed fixture is reported at load time.
        state_from_dict(data)
        fixtures.append(data)
    return fixtures


def run_scenario_corpus(
    directory: str | Path = SCENARIO_DIR,
    *,
    settings: StrategySettings | None = None,
    catalog: Catalog | None = None,
) -> list[ScenarioOutcome]:
    """Replay every checked-in fixture and return each outcome."""
    return [
        run_scenario(fixture, settings=settings, catalog=catalog)
        for fixture in load_scenario_corpus(directory)
    ]

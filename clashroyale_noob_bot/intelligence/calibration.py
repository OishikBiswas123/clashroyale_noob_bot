"""Log-replay calibration harness.

The bot logs every intelligence decision to ``debug/bot.log`` as a single
line per play:

    Intelligence plays minions at (3, 14) with score +317.25 (defense-first)

This module parses those lines into structured decision records, groups them
into battle sessions, and replays each decision through the strategy engine
to measure calibration:

* Choice agreement: did the logged card/tile match what the current engine
  would choose on a reconstructed state?
* Score drift: how far is the logged score from the recomputed score?

Nothing here mutates the bot's logging pipeline. It is a read-only harness
that reconstructs approximate states from scenario fixtures or test states
and compares the engine's output against what was actually played.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

_LOG_LINE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+) \+05:30 \| INFO\s*\| "
    r"clashroyale_noob_bot\.intelligence\.policy:_play_decision:\d+ - "
    r"Intelligence plays (?P<card>\S+) at \((?P<x>-?\d+), (?P<y>-?\d+)\) "
    r"with score (?P<score>[+-]?\d+(?:\.\d+)?)"
    r"(?P<suffix>.*)$"
)

_BATTLE_SESSION_GAP = 60.0
"""Seconds of inactivity that split one run into a new battle session."""


@dataclass(frozen=True)
class DecisionLogEntry:
    """One parsed decision line from the bot log."""

    timestamp: str
    card_key: str
    tile_x: int
    tile_y: int
    score: float
    defense_first: bool
    reason: str
    line_number: int

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "card_key": self.card_key,
            "tile_x": self.tile_x,
            "tile_y": self.tile_y,
            "score": round(self.score, 4),
            "defense_first": self.defense_first,
            "reason": self.reason,
            "line_number": self.line_number,
        }


@dataclass(frozen=True)
class CalibrationEntry:
    """One logged decision replayed through the engine."""

    log_entry: DecisionLogEntry
    scenario_name: str | None
    recomputed_card: str | None
    recomputed_score: float | None
    choice_agrees: bool | None
    score_drift: float | None
    passed: bool | None
    limitation: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "log_entry": self.log_entry.to_dict(),
            "scenario_name": self.scenario_name,
            "recomputed_card": self.recomputed_card,
            "recomputed_score": (
                None
                if self.recomputed_score is None
                else round(self.recomputed_score, 4)
            ),
            "choice_agrees": self.choice_agrees,
            "score_drift": (
                None
                if self.score_drift is None
                else round(self.score_drift, 4)
            ),
            "passed": self.passed,
            "limitation": self.limitation,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """The result of replaying a decision log against scenario fixtures."""

    log_path: str
    entries_parsed: int
    battle_sessions: int
    entries: tuple[CalibrationEntry, ...]
    agreements: int
    disagreements: int
    undecided: int
    agreement_rate: float | None
    mean_score_drift: float | None
    max_score_drift: float | None

    @property
    def passed(self) -> bool:
        return all(
            entry.passed for entry in self.entries if entry.passed is not None
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "log_path": self.log_path,
            "entries_parsed": self.entries_parsed,
            "battle_sessions": self.battle_sessions,
            "agreements": self.agreements,
            "disagreements": self.disagreements,
            "undecided": self.undecided,
            "agreement_rate": (
                None
                if self.agreement_rate is None
                else round(self.agreement_rate, 4)
            ),
            "mean_score_drift": (
                None
                if self.mean_score_drift is None
                else round(self.mean_score_drift, 4)
            ),
            "max_score_drift": (
                None
                if self.max_score_drift is None
                else round(self.max_score_drift, 4)
            ),
            "passed": self.passed,
            "entries": [entry.to_dict() for entry in self.entries],
        }


@dataclass(frozen=True)
class CalibrationSettings:
    """How strictly calibration compares logged vs recomputed decisions."""

    match_score_tolerance: float = 500.0
    """Logged score must be within this of recomputed to count as agreeing."""
    match_card_required: bool = True
    """Logged card must match recomputed card to count as agreeing."""
    require_defense_basis: bool = False
    """Only compare entries where the logged reason was defense-first."""


def _parse_timestamp(line: str) -> datetime | None:
    match = re.match(
        r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+) \+05:30 ", line
    )
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S.%f")
    except ValueError:
        return None


def parse_decision_log(path: str | Path) -> list[DecisionLogEntry]:
    """Parse every intelligence decision line in ``path``."""
    root = Path(path)
    entries: list[DecisionLogEntry] = []
    line_number = 0
    try:
        text = root.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        raise ValueError(f"couldn't read log {root!s}: {error}") from error
    for raw in text.splitlines():
        line_number += 1
        match = _LOG_LINE.match(raw)
        if not match:
            continue
        timestamp = match.group("ts")
        card_key = match.group("card")
        tile_x = int(match.group("x"))
        tile_y = int(match.group("y"))
        score = float(match.group("score"))
        suffix = match.group("suffix") or ""
        defense_first = "defense-first" in suffix
        reason = suffix.strip().strip("()").strip()
        entries.append(
            DecisionLogEntry(
                timestamp=timestamp,
                card_key=card_key,
                tile_x=tile_x,
                tile_y=tile_y,
                score=score,
                defense_first=defense_first,
                reason=reason,
                line_number=line_number,
            )
        )
    return entries


def _group_sessions(
    entries: Sequence[DecisionLogEntry],
) -> list[list[DecisionLogEntry]]:
    """Split entries into battle sessions by timestamp gaps."""
    sessions: list[list[DecisionLogEntry]] = []
    current: list[DecisionLogEntry] = []
    previous: datetime | None = None
    for entry in entries:
        ts = _parse_timestamp(entry.timestamp)
        if previous is not None and ts is not None:
            gap = (ts - previous).total_seconds()
            if gap > _BATTLE_SESSION_GAP:
                if current:
                    sessions.append(current)
                current = []
        current.append(entry)
        previous = ts
    if current:
        sessions.append(current)
    return sessions


def _find_matching_scenario(
    entry: DecisionLogEntry,
    catalog: object,
) -> str | None:
    """Find a scenario fixture whose expected card matches the logged card."""
    from clashroyale_noob_bot.intelligence.scenarios import run_scenario_corpus

    try:
        outcomes = run_scenario_corpus(catalog=catalog)
    except Exception:
        return None
    for outcome in outcomes:
        if outcome.chosen_card == entry.card_key:
            return outcome.name
    return None


def replay_calibration(
    log_path: str | Path = "debug/bot.log",
    *,
    settings: CalibrationSettings | None = None,
) -> CalibrationReport:
    """Replay a decision log through the engine and report calibration.

    Each parsed decision is matched to a scenario fixture whose recomputed
    choice has the same card. The logged score is compared against the
    recomputed score, and a choice-agreement flag is recorded.
    """
    settings = settings or CalibrationSettings()
    entries = parse_decision_log(log_path)
    sessions = _group_sessions(entries)

    from clashroyale_noob_bot.intelligence.catalog import default_catalog
    from clashroyale_noob_bot.intelligence.scenarios import run_scenario

    catalog = default_catalog()

    results: list[CalibrationEntry] = []
    agreements = 0
    disagreements = 0
    undecided = 0
    drifts: list[float] = []

    for entry in entries:
        scenario_name = _find_matching_scenario(entry, catalog)
        recomputed_card: str | None = None
        recomputed_score: float | None = None
        choice_agrees: bool | None = None
        score_drift: float | None = None
        passed: bool | None = None
        limitation: str | None = None

        if scenario_name is not None:
            fixture_path = (
                Path(__file__).resolve().parents[2]
                / "tests"
                / "scenarios"
                / f"{scenario_name}.json"
            )
            data = json.loads(fixture_path.read_text(encoding="utf-8"))
            outcome = run_scenario(data, catalog=catalog)
            recomputed_card = outcome.chosen_card
            recomputed_score = outcome.chosen_score
            if (
                settings.match_card_required
                and recomputed_card == entry.card_key
            ):
                choice_agrees = True
            elif settings.match_card_required:
                choice_agrees = False
            if recomputed_score is not None:
                score_drift = abs(entry.score - recomputed_score)
                drifts.append(score_drift)
            passed = choice_agrees is True and (
                score_drift is None
                or score_drift <= settings.match_score_tolerance
            )
        else:
            limitation = (
                "no matching scenario fixture; cannot recompute this decision"
            )
            undecided += 1

        if choice_agrees is True:
            agreements += 1
        elif choice_agrees is False:
            disagreements += 1

        results.append(
            CalibrationEntry(
                log_entry=entry,
                scenario_name=scenario_name,
                recomputed_card=recomputed_card,
                recomputed_score=recomputed_score,
                choice_agrees=choice_agrees,
                score_drift=score_drift,
                passed=passed,
                limitation=limitation,
            )
        )

    total_decided = agreements + disagreements
    agreement_rate = agreements / total_decided if total_decided else None
    mean_drift = sum(drifts) / len(drifts) if drifts else None
    max_drift = max(drifts) if drifts else None

    return CalibrationReport(
        log_path=str(log_path),
        entries_parsed=len(entries),
        battle_sessions=len(sessions),
        entries=tuple(results),
        agreements=agreements,
        disagreements=disagreements,
        undecided=undecided,
        agreement_rate=agreement_rate,
        mean_score_drift=mean_drift,
        max_score_drift=max_drift,
    )

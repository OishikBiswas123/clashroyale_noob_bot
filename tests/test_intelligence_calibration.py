"""Phase 6 Component 3: log-replay calibration harness tests."""

from __future__ import annotations

from pathlib import Path

from clashroyale_noob_bot.intelligence.calibration import (
    CalibrationReport,
    CalibrationSettings,
    DecisionLogEntry,
    parse_decision_log,
    replay_calibration,
)

LOG_PATH = Path(__file__).resolve().parents[1] / "debug" / "bot.log"


def test_parse_decision_log_reads_real_log_lines() -> None:
    entries = parse_decision_log(LOG_PATH)
    assert entries, "expected decision lines in debug/bot.log"
    first = entries[0]
    assert isinstance(first, DecisionLogEntry)
    assert first.card_key
    assert isinstance(first.tile_x, int)
    assert isinstance(first.tile_y, int)
    assert isinstance(first.score, float)
    assert isinstance(first.defense_first, bool)
    assert first.line_number > 0


def test_replay_calibration_produces_a_report() -> None:
    report = replay_calibration(LOG_PATH)
    assert isinstance(report, CalibrationReport)
    assert report.entries_parsed > 0
    assert report.battle_sessions >= 1
    assert isinstance(report.passed, bool)


def test_calibration_settings_defaults() -> None:
    settings = CalibrationSettings()
    assert settings.match_score_tolerance == 500.0
    assert settings.match_card_required is True
    assert settings.require_defense_basis is False


def test_report_round_trip() -> None:
    report = replay_calibration(LOG_PATH)
    data = report.to_dict()
    assert data["entries_parsed"] == report.entries_parsed
    assert data["battle_sessions"] == report.battle_sessions
    assert isinstance(data["passed"], bool)
    assert isinstance(data["entries"], list)
    # Every entry round-trips.
    for entry in data["entries"]:
        assert "log_entry" in entry
        assert "choice_agrees" in entry
        assert "passed" in entry

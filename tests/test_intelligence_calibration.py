"""Log-replay calibration harness tests with self-contained fixtures."""

from __future__ import annotations

from pathlib import Path  # noqa: TC003 -- Path is used at runtime with tmp_path fixture

from clashroyale_noob_bot.intelligence.calibration import (
    CalibrationReport,
    CalibrationSettings,
    DecisionLogEntry,
    parse_decision_log,
    replay_calibration,
)


def _write_log(tmp_path: Path, lines: list[str]) -> Path:
    log_file = tmp_path / "bot.log"
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return log_file


GOOD_LINES = [
    "2026-12-20 10:00:00.123 +05:30 | INFO | clashroyale_noob_bot.intelligence.policy:_play_decision:123 - Intelligence plays knight at (6, 10) with score +150.50 (defense-first)",
    "2026-12-20 10:00:05.456 +05:30 | INFO | clashroyale_noob_bot.intelligence.policy:_play_decision:123 - Intelligence plays arrows at (8, 12) with score +80.00",
    "2026-12-20 10:00:10.789 +05:30 | INFO | clashroyale_noob_bot.intelligence.policy:_play_decision:123 - Intelligence plays giant at (4, 14) with score +200.00",
]


def test_parse_decision_log_reads_real_log_lines(tmp_path: Path) -> None:
    log_file = _write_log(tmp_path, GOOD_LINES)
    entries = parse_decision_log(log_file)
    assert entries, "expected decision lines in log"
    first = entries[0]
    assert isinstance(first, DecisionLogEntry)
    assert first.card_key
    assert isinstance(first.tile_x, int)
    assert isinstance(first.tile_y, int)
    assert isinstance(first.score, float)
    assert isinstance(first.defense_first, bool)
    assert first.line_number > 0


def test_replay_calibration_produces_a_report(tmp_path: Path) -> None:
    log_file = _write_log(tmp_path, GOOD_LINES)
    report = replay_calibration(log_file)
    assert isinstance(report, CalibrationReport)
    assert report.entries_parsed > 0
    assert report.battle_sessions >= 1
    assert isinstance(report.passed, bool)


def test_calibration_settings_defaults() -> None:
    settings = CalibrationSettings()
    assert settings.match_score_tolerance == 500.0
    assert settings.match_card_required is True
    assert settings.require_defense_basis is False


def test_report_round_trip(tmp_path: Path) -> None:
    log_file = _write_log(tmp_path, GOOD_LINES)
    report = replay_calibration(log_file)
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

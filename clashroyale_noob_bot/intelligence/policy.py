"""Bot policy adapter for the calculation-driven intelligence engine.

The adapter has two live modes:

* ``shadow`` evaluates every decision and records the explanation, but keeps
  playing the original built-in scoring policy.
* ``active`` plays the calculated choice. If evaluation fails, or the chosen
  play is refused by ``plays.check``, it falls back to the built-in scoring
  policy and guards that play with ``plays.check`` too.

Every decision, including failures, is kept in a small thread-safe snapshot
for the API and dashboard. The policy never silently drops modelling gaps:
they travel in the decision record's ``assumptions`` and ``limitations``.
"""

from __future__ import annotations

import copy
import threading
import time
from typing import TYPE_CHECKING, Literal

from loguru import logger

from clashroyale_noob_bot.bot import plays
from clashroyale_noob_bot.bot.plays import PlayRejected
from clashroyale_noob_bot.intelligence.economy import BattleEconomy
from clashroyale_noob_bot.intelligence.strategy import (
    DecisionRecord,
    StrategyEngine,
    StrategySettings,
)

if TYPE_CHECKING:
    from clashroyale_noob_bot.bot.plays import Play
    from clashroyale_noob_bot.bot.policy import Policy
    from clashroyale_noob_bot.config import Config
    from clashroyale_noob_bot.game.state import State

LiveMode = Literal["shadow", "active"]


class IntelligencePolicy:
    """Wraps a fallback policy with simulation-based decision evaluation."""

    def __init__(
        self,
        *,
        settings: StrategySettings,
        mode: LiveMode,
        fallback: Policy,
        engine: StrategyEngine | None = None,
    ) -> None:
        if mode not in ("shadow", "active"):
            raise ValueError(
                "Live intelligence mode must be 'shadow' or 'active'"
            )
        self.settings = settings
        self.mode = mode
        self.fallback = fallback
        self.engine = engine or StrategyEngine(settings=settings)
        self._economy = BattleEconomy()
        self._lock = threading.Lock()
        self._latest_decision: DecisionRecord | None = None
        self._latest_payload: dict[str, object] | None = None
        self._error: str | None = None
        self._updated_at: float | None = None

    @classmethod
    def from_config(
        cls,
        config: Config,
        *,
        fallback: Policy,
        mode: LiveMode,
    ) -> IntelligencePolicy:
        settings = StrategySettings.from_dict(config.intelligence.model_dump())
        return cls(settings=settings, mode=mode, fallback=fallback)

    @property
    def latest_decision(self) -> DecisionRecord | None:
        with self._lock:
            return self._latest_decision

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._error

    def snapshot(self) -> dict[str, object]:
        """A JSON-friendly view of the latest evaluation for the API."""
        with self._lock:
            payload = copy.deepcopy(self._latest_payload)
            error = self._error
            updated_at = self._updated_at
        return {
            "mode": self.mode,
            "available": payload is not None,
            "decision": payload,
            "error": error,
            "updated_at": updated_at,
        }

    def economy_snapshot(self) -> dict[str, object]:
        """A JSON-friendly view of the battle economy tracker."""
        return self._economy.snapshot()

    def _record_decision(self, decision: DecisionRecord) -> None:
        payload = decision.to_dict()
        with self._lock:
            self._latest_decision = decision
            self._latest_payload = payload
            self._error = None
            self._updated_at = time.time()

    def _record_error(self, error: BaseException) -> None:
        message = f"{type(error).__name__}: {error}"
        with self._lock:
            self._error = message
            self._updated_at = time.time()

    def _evaluate(
        self, state: State, economy: BattleEconomy | None
    ) -> DecisionRecord | None:
        try:
            # Only pass economy to real StrategyEngine; FixedEngine in tests
            # only accepts state. Some tests also monkey-patch evaluate on the
            # real engine, so we try with economy first and fall back.
            if isinstance(self.engine, StrategyEngine):
                try:
                    return self.engine.evaluate(state, economy=economy)
                except TypeError:
                    # The evaluate method doesn't accept economy (e.g. mocked in tests).
                    pass
            return self.engine.evaluate(state)
        except Exception as error:
            self._record_error(error)
            logger.opt(exception=error).exception(
                "Intelligence evaluation failed; using the built-in policy"
            )
            return None

    def _fallback_choose(self, state: State) -> Play | None:
        try:
            play = self.fallback.choose(state)
        except Exception:
            logger.exception(
                "Fallback policy failed; doing nothing this frame"
            )
            return None
        if play is None:
            return None
        try:
            plays.check(state, play)
        except PlayRejected as error:
            logger.warning(
                "Fallback policy chose a play it can't make: {}", error
            )
            return None
        return play

    def choose(self, state: State) -> Play | None:
        # Update the economy tracker with the current frame.
        self._economy.observe(state)

        if self.mode == "shadow":
            fallback_play = self._fallback_choose(state)
            decision = self._evaluate(state, self._economy)
            if decision is not None:
                self._record_decision(decision)
                logger.debug(
                    "Intelligence shadow decision: {} ({:+.2f})",
                    decision.chosen_card or "do nothing",
                    decision.chosen_score,
                )
            return fallback_play

        decision = self._evaluate(state, self._economy)
        if decision is None:
            return self._fallback_choose(state)
        self._record_decision(decision)
        play = decision.to_play()
        if play is None:
            return None
        try:
            plays.check(state, play)
        except PlayRejected as error:
            logger.warning(
                "Intelligence chose a play it can't make ({}); "
                "falling back to the built-in policy",
                error,
            )
            return self._fallback_choose(state)
        if decision.chosen is not None:
            logger.info(
                "Intelligence plays {} at ({}, {}) with score {:+.2f}",
                decision.chosen.card_key,
                decision.chosen.tile_x,
                decision.chosen.tile_y,
                decision.chosen_score,
            )
        # Record the intent so the economy tracker can confirm it on the
        # next observed frame.
        self._economy.record_intent(state, play)
        return play


__all__ = ["IntelligencePolicy", "LiveMode"]

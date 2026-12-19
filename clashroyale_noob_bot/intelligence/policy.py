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
from clashroyale_noob_bot.intelligence.economy import (
    BattleEconomy,
    PlanCommitment,
)
from clashroyale_noob_bot.intelligence.strategy import (
    DecisionRecord,
    MacroPlan,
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
        # Update the economy tracker with the current frame. This also clears
        # any commitment when the battle resets.
        self._economy.observe(state)

        # Execute a scheduled macro follow-up once it is due, before running a
        # fresh evaluation. The follow-up takes priority so elixir is held for
        # the planned support card instead of being spent on something else.
        if self.mode == "active":
            follow_up = self._maybe_execute_commitment(state)
            if follow_up is not None:
                return follow_up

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
        # If the chosen play is the first step of a macro plan, hold elixir
        # for the scheduled follow-up so it can be played when due.
        if decision.chosen_macro_plan is not None:
            self._set_macro_commitment(state, decision.chosen_macro_plan)
        # Record the intent so the economy tracker can confirm it on the
        # next observed frame.
        self._economy.record_intent(state, play)
        return play

    def _maybe_execute_commitment(self, state: State) -> Play | None:
        """Play a scheduled macro follow-up once it is due and still legal.

        Returns the follow-up play, or ``None`` when there is no due
        commitment. A due commitment whose follow-up can no longer be made
        (wrong card in hand, not ready, not affordable, or illegal tile) is
        cleared so the frame falls through to a fresh evaluation.
        """
        commitment = self._economy.commitment
        if commitment is None or commitment.follow_up_hand_index is None:
            return None
        elapsed = self._economy.model_elapsed
        if elapsed is None or not commitment.is_due(elapsed):
            return None
        follow_up = self._follow_up_play(state, commitment)
        if follow_up is None:
            # Card moved out of the planned hand slot, or the play is no
            # longer ready/affordable/legal: drop the commitment.
            self._economy.clear_commitment()
            return None
        self._economy.clear_commitment()
        self._economy.record_intent(state, follow_up)
        logger.info(
            "Intelligence plays scheduled follow-up {} at ({}, {})",
            commitment.follow_up_card_key,
            follow_up.tile_x,
            follow_up.tile_y,
        )
        return follow_up

    @staticmethod
    def _follow_up_play(
        state: State, commitment: PlanCommitment
    ) -> Play | None:
        hand_index = commitment.follow_up_hand_index
        if hand_index is None:
            return None
        card = plays.hand_card(state, hand_index)
        if card is None or card.name != commitment.follow_up_card_key:
            return None
        if hand_index not in state.ready:
            return None
        if state.elixir < commitment.follow_up_cost:
            return None
        tile_x = commitment.follow_up_tile_x
        tile_y = commitment.follow_up_tile_y
        if tile_x is None or tile_y is None:
            return None
        if [tile_x, tile_y] not in plays.tiles_for(card, state):
            return None
        return plays.Play(hand_index, tile_x, tile_y)

    def _set_macro_commitment(self, state: State, plan: MacroPlan) -> None:
        """Hold elixir for the first follow-up of a newly accepted macro plan."""
        steps = plan.steps
        if len(steps) < 2:
            return
        follow_up = steps[1]
        hand_index = follow_up.get("hand_index")
        if hand_index is None:
            return
        self._economy.set_commitment(
            PlanCommitment(
                kind="macro_plan",
                label=plan.label,
                first_card_key=steps[0]["card_key"],
                first_cost=steps[0]["cost"],
                follow_up_card_key=follow_up["card_key"],
                follow_up_hand_index=hand_index,
                follow_up_tile_x=follow_up["tile_x"],
                follow_up_tile_y=follow_up["tile_y"],
                follow_up_cost=follow_up["cost"],
                created_elapsed=self._economy.model_elapsed,
                delay=follow_up["delay"],
                reserve=plan.reserve_elixir,
            )
        )


__all__ = ["IntelligencePolicy", "LiveMode"]

import time
from collections.abc import Sequence

import numpy as np
from loguru import logger

from clashroyale_noob_bot.detectors.card_detector import CardDetector
from clashroyale_noob_bot.detectors.elixir_reader import ElixirReader
from clashroyale_noob_bot.detectors.opponent_deck import OpponentDeck
from clashroyale_noob_bot.detectors.screen_detector import ScreenDetector
from clashroyale_noob_bot.detectors.spell_detector import SpellDetector
from clashroyale_noob_bot.detectors.timer_reader import TimerReader
from clashroyale_noob_bot.detectors.tower_hp_reader import TowerHPReader
from clashroyale_noob_bot.detectors.unit_detector import UnitDetector
from clashroyale_noob_bot.detectors.unit_tracker import UnitTracker
from clashroyale_noob_bot.game import ScreenName, State, game_data
from clashroyale_noob_bot.game.cards import DECK_SIZE, Card
from clashroyale_noob_bot.game.screens import ButtonDetection
from clashroyale_noob_bot.install import ensure_models
from clashroyale_noob_bot.utils.error_handling import WikifiedError

# Screens that only come between battles, so a battle has ended.
BETWEEN_BATTLES = {
    ScreenName.LOBBY,
    ScreenName.END_OF_GAME,
    ScreenName.BYPASS_END_OF_GAME,
}


class StateReader:
    def __init__(self, cards: Sequence[Card]) -> None:
        if len(cards) != DECK_SIZE:
            raise WikifiedError(
                "005",
                f"Your deck must have {DECK_SIZE} cards, "
                f"but {len(cards)} were given",
            )

        self.cards = cards

        ensure_models()

        self.card_detector = CardDetector(self.cards)
        self.elixir_reader = ElixirReader()
        self.unit_detector = UnitDetector(self.cards)
        self.unit_tracker = UnitTracker(
            unit for card in self.cards for unit in card.units
        )
        self.opponent_deck = OpponentDeck()
        self.spell_detector = SpellDetector()
        self.screen_detector = ScreenDetector()
        self.tower_hp_reader = TowerHPReader()
        self.timer_reader = TimerReader()

        # Parts that remember the battle so far, which start afresh with
        # each battle: each has a reset().
        self._battle_memory = [
            self.tower_hp_reader,
            self.timer_reader,
            self.card_detector,
            self.unit_tracker,
            self.opponent_deck,
            self.spell_detector,
        ]

    def run(self, image: np.ndarray) -> State | None:
        """
        Detect the state of one screenshot. Returns None if detection fails,
        and the bot moves on to the next screenshot. Retrying the same image
        would fail the same way, since detection is deterministic.

        Cards, units, elixir, tower HP and the timer are only read in a
        battle. On other screens they would be meaningless, so the state has
        no units or cards and 0 elixir.

        Whether this is a battle comes from the frame itself (the
        ScreenDetector reads the timer and looks for the elixir bar), so the
        bot plays as soon as a battle starts, and stops as soon as it ends.
        """
        logger.debug("Setting state...")
        try:
            screen = self.screen_detector.run(image)
            if screen != ScreenName.IN_GAME:
                if screen in BETWEEN_BATTLES:
                    # Start the next battle with fresh readings.
                    for part in self._battle_memory:
                        part.reset()
                # Otherwise it's a screen the bot waits through, or the
                # elixir bar is hidden for a moment mid-battle: keep the
                # readings in case the battle goes on.
                buttons = getattr(self.screen_detector, "last_buttons", [])
                return self._state_outside_battle(screen, buttons)

            cards, ready = self.card_detector.run(image)
            evo_status = self.card_detector.last_evo_status()
            # Before the units: a standing tower keeps them off its tiles.
            towers = self.tower_hp_reader.run(image)
            allies, enemies = self.unit_tracker.update(
                *self.unit_detector.run(image, self.opponent_deck, towers),
                now=time.monotonic(),
                opponent=self.opponent_deck,
            )
            # What this frame shows of their deck names their units from
            # the next frame on.
            self.opponent_deck.update(self.unit_tracker.tracks)
            cached_elixir = getattr(self.screen_detector, "last_elixir", None)
            elixir = (
                cached_elixir
                if cached_elixir is not None
                else self.elixir_reader.run(image)
            )
            cached_timer = getattr(self.screen_detector, "last_timer", None)
            timer = (
                self.timer_reader.record(cached_timer)
                if cached_timer is not None
                else self.timer_reader.run(image)
            )
            events = []
            if image is not None:
                elapsed = game_data.seconds_since_start(timer)
                events = self.spell_detector.observe(
                    image,
                    towers=towers,
                    allies=allies,
                    enemies=enemies,
                    elapsed=elapsed,
                )
            # A detected enemy spell names one of their cards: its slots
            # fill in on the opponent deck just like a unit's card.
            for event in events:
                if event.side == "enemy" and event.card:
                    self.opponent_deck.saw_card(event.card)
        except Exception:
            logger.exception("Detection failed, skipping this screenshot.")
            return None
        return State(
            allies=allies,
            enemies=enemies,
            elixir=elixir,
            towers=towers,
            timer=timer,
            cards=cards,
            ready=ready,
            screen=screen,
            opponent_cards=list(self.opponent_deck.cards),
            events=events,
            evo_status=evo_status,
        )

    def _state_outside_battle(
        self, screen: ScreenName, buttons: list[ButtonDetection] | None = None
    ) -> State:
        return State(
            allies=[],
            enemies=[],
            elixir=0,
            towers=self.tower_hp_reader.latest(),
            timer=self.timer_reader.latest(),
            cards=[],
            ready=[],
            screen=screen,
            buttons=list(buttons) if buttons else [],
        )

    def record_play(
        self, card: Card, tile_x: int, tile_y: int, now: float
    ) -> None:
        """Tell the unit tracker that ``card`` just landed on
        ``(tile_x, tile_y)`` at time ``now`` (seconds)."""
        self.unit_tracker.record_play(card, tile_x, tile_y, now)

    def close(self) -> None:
        """Nothing to release: every part reads frames as they come, with no
        threads of its own. The bot calls this when it stops."""

"""Starts, pauses and stops the bot on its own thread. The API and web UI
drive the bot through this."""

import contextlib
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import TimeoutError as FutureTimeout
from enum import StrEnum
from typing import Literal

import numpy as np
from loguru import logger

from clashroyale_noob_bot.actions import actions_for_deck
from clashroyale_noob_bot.actions.generic.action import Action
from clashroyale_noob_bot.bot.bot import Bot, BotMode, Observation
from clashroyale_noob_bot.bot.plays import (
    Play,
    PlayRejected,
    PlayRequest,
    PlayResult,
    Reason,
)
from clashroyale_noob_bot.bot.policy import Policy
from clashroyale_noob_bot.capture import ScreenCapture
from clashroyale_noob_bot.config import (
    Config,
    IntelligenceMode,
    apply_changes,
)
from clashroyale_noob_bot.config import (
    save_config as write_config,
)
from clashroyale_noob_bot.constants.device_screen import (
    DISPLAY_HEIGHT,
    DISPLAY_WIDTH,
)
from clashroyale_noob_bot.constants.screenshot import (
    SCREENSHOT_HEIGHT,
    SCREENSHOT_WIDTH,
)
from clashroyale_noob_bot.game.cards import DECK_SIZE
from clashroyale_noob_bot.utils.error_handling import WikifiedError


class BotStatus(StrEnum):
    STOPPED = "stopped"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"


class BotController:
    """Owns at most one bot and the thread it runs on.

    Frame listeners are called on the bot's thread. Status listeners are
    called on whichever thread changed the status: the caller's for start,
    stop and pause, the bot's when it finishes.
    """

    def __init__(
        self,
        config: Config,
        actions: Sequence[type[Action]] | None = None,
        policy: Policy | None = None,
    ) -> None:
        """Each bot plays with ``actions`` if given, otherwise the cards in
        ``config.bot.deck``, and with ``policy`` if given, otherwise as
        ``bot.policy`` in the config says."""
        self.config = config
        self._actions = actions
        self.policy = policy
        self._bot: Bot | None = None
        # What the running bot (or the next one) is allowed to do. The
        # dashboard starts in observe: watch, read state, never tap.
        self._mode: BotMode = "observe"
        self._thread: threading.Thread | None = None
        self._stop_requested = False
        # Guards _bot, _thread and _stop_requested, which the bot's thread
        # and the caller's thread both change.
        self._lock = threading.Lock()
        # Serialises status emissions. Each reads the status while holding
        # it, so the last one listeners get always matches the current
        # status, even when the bot's thread and the caller's race.
        self._emit_lock = threading.RLock()
        self._frame_listeners: list[Callable[[np.ndarray], None]] = []
        self._status_listeners: list[Callable[[BotStatus], None]] = []
        self._config_listeners: list[Callable[[Config], None]] = []
        self._observation_listeners: list[Callable[[Observation], None]] = []
        self._listeners_lock = threading.Lock()
        self._observation: Observation | None = None
        # Serialises concurrent config changes and the snapshot each new bot
        # takes.
        self._config_lock = threading.RLock()
        # The shared screen capture source, created when the bot starts and
        # shared between the emulator, the bot's perception pipeline, and
        # the dashboard WebSocket. Only one connection to the device's JPEG
        # server exists at a time.
        self._screen_capture: ScreenCapture | None = None
        # The deck the running bot is actually using (from its deep-copied
        # config at start time). Distinct from self.config.bot.deck which
        # may have changed since the bot started.
        self._active_deck: list[str] | None = None
        # The last deck read from the device screen via Copy Deck. This is
        # the "actual in-game deck" (B), distinct from the configured deck
        # (A) in self.config.bot.deck. Used to detect deck mismatches.
        self._last_deck_copy: list[str | None] | None = None
        # Timestamp of when _last_deck_copy was last updated. None if Copy
        # Deck has never been run.
        self._last_deck_copy_time: float | None = None

    @property
    def actions(self) -> Sequence[type[Action]]:
        """The actions the next bot will play with."""
        if self._actions is not None:
            return self._actions
        with self._config_lock:
            deck = list(self.config.bot.deck)
        return actions_for_deck(deck)

    def add_frame_listener(
        self, listener: Callable[[np.ndarray], None]
    ) -> None:
        """Called with each annotated frame while show_images is on."""
        with self._listeners_lock:
            self._frame_listeners.append(listener)

    def remove_frame_listener(
        self, listener: Callable[[np.ndarray], None]
    ) -> None:
        """Stop calling listener with annotated frames."""
        with self._listeners_lock, contextlib.suppress(ValueError):
            self._frame_listeners.remove(listener)

    def add_observation_listener(
        self, listener: Callable[[Observation], None]
    ) -> None:
        """Called with every frame's Observation, on the bot's thread."""
        with self._listeners_lock:
            self._observation_listeners.append(listener)

    def remove_observation_listener(
        self, listener: Callable[[Observation], None]
    ) -> None:
        """Stop calling listener with frame observations."""
        with self._listeners_lock:
            self._observation_listeners.remove(listener)

    @property
    def observation(self) -> Observation | None:
        """The running bot's latest Observation. None until it has read a
        frame, and once it stops."""
        return self._observation

    @property
    def active_mode(self) -> BotMode:
        """The running bot's mode, or the mode the next start will use."""
        with self._lock:
            bot = self._bot
            mode = self._mode
        if bot is not None:
            running = getattr(bot, "mode", None)
            if running in ("observe", "battle", "teach"):
                return running
        return mode

    def set_mode(self, mode: BotMode) -> bool:
        """Change what the running bot may do: observe, battle or teach.
        False if there's no running bot to switch (or it's stopping)."""
        if mode not in ("observe", "battle", "teach"):
            raise ValueError(f"Unknown bot mode: {mode!r}")
        with self._lock:
            bot = self._bot
            stopping = self._stop_requested
            if bot is None or stopping:
                return False
            self._mode = mode
            bot.mode = mode
        logger.info(f"Switched bot to {mode} mode")
        return True

    def copy_deck(self) -> dict[str, object]:
        """Read the user's eight deck cards from a fresh device screenshot
        and merge the recognized ones into bot.deck. Unrecognized slots keep
        their current value, so a partial read still updates the deck.

        Raises PlayRejected if the bot isn't running; DeckReadError if the
        screen can't be read at all.

        The slow vision model (``vision`` package) is tried first when it's
        configured and not off; local CV always falls back, so Copy Deck
        works without the vision model.
        """
        import cv2

        from clashroyale_noob_bot.detectors.deck_screen import (
            DeckReadError,
            DeckScreenReader,
        )
        from clashroyale_noob_bot.vision.client import VlmClient

        bot = self._running_bot()
        screenshot = bot.emulator.take_screenshot()
        if screenshot is None:
            raise DeckReadError("No screenshot from the device.")
        vlm = VlmClient()
        reader: DeckScreenReader
        if vlm.available():
            reader = DeckScreenReader(
                vlm=lambda image: vlm.scene_reader(
                    cv2.imencode(
                        ".jpg",
                        cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 90],
                    )[1].tobytes()
                )
            )
        else:
            reader = DeckScreenReader()
        result = reader.read(screenshot)

        # Store the actual in-game deck (from screenshot) for sync detection.
        # Recognized slots have the card name; unrecognized slots are None.
        actual_deck: list[str | None] = [None] * DECK_SIZE
        for index in result.recognized:
            if index < DECK_SIZE and result.cards[index] is not None:
                actual_deck[index] = result.cards[index].name
        with self._config_lock:
            self._last_deck_copy = actual_deck
            self._last_deck_copy_time = time.time()

        # Merge recognized cards into the current deck, leaving unrecognized
        # slots untouched.
        with self._config_lock:
            current_deck = list(self.config.bot.deck)
        deck = list(current_deck)
        for index in result.recognized:
            if index < len(deck):
                deck[index] = result.cards[index].name
        self.update_config({"bot": {"deck": deck}})
        write_config(self.config)
        recognized_count = len(result.recognized)
        return {
            "deck": deck,
            "source": result.source,
            "confidence": round(float(result.confidence), 3),
            "note": result.note,
            "recognized": recognized_count,
            "total": DECK_SIZE,
        }

    @property
    def deck_sync_status(self) -> dict[str, object]:
        """Compare the configured deck with the last actual in-game deck
        read from Copy Deck.

        Returns a dict with:

        - ``status``: ``"MATCH"``, ``"MISMATCH"``, ``"UNKNOWN"``,
          ``"NOT_CHECKED"`` or ``"STALE"``.
        - ``configured``: the 8 configured card names.
        - ``actual``: the last observed in-game deck (None if Copy Deck
          has never been run).
        - ``active``: the deck the running bot is actually using
          (None if no bot is running).
        - ``mismatches``: list of slot indices (1-based) where configured
          differs from actual.
        - ``unrecognized``: list of slot indices (1-based) where Copy Deck
          could not identify a card.
        - ``last_verified``: timestamp of the last Copy Deck, or None.
        - ``note``: human-readable description.
        """
        with self._config_lock:
            configured = list(self.config.bot.deck)
            actual = (
                list(self._last_deck_copy) if self._last_deck_copy else None
            )
            active = list(self._active_deck) if self._active_deck else None
            last_verified = self._last_deck_copy_time

        if actual is None:
            return {
                "status": "NOT_CHECKED",
                "configured": configured,
                "actual": None,
                "active": active,
                "mismatches": [],
                "unrecognized": [],
                "last_verified": None,
                "note": "No Copy Deck has been run yet; actual deck unknown.",
            }

        mismatches: list[int] = []
        unrecognized: list[int] = []
        for i in range(DECK_SIZE):
            cfg = configured[i]
            act = actual[i]
            if act is None:
                unrecognized.append(i + 1)
            elif cfg != act:
                mismatches.append(i + 1)

        # Determine staleness: if a bot is running, its deck was fixed at
        # start time. If config changed since then, the running bot is stale.
        stale = False
        if self._bot is not None and active != configured:
            stale = True

        if stale:
            status = "STALE"
            note = (
                f"Running bot uses deck from start time ({active}); "
                f"configured deck ({configured}) differs. "
                "Restart bot to sync."
            )
        elif mismatches:
            status = "MISMATCH"
            note = (
                f"Configured deck differs from actual deck at slots "
                f"{mismatches}."
            )
        elif unrecognized:
            status = "UNKNOWN"
            note = (
                f"Deck matches on recognized slots, but "
                f"{len(unrecognized)} slot(s) could not be identified: "
                f"{unrecognized}."
            )
        else:
            status = "MATCH"
            note = "Configured deck matches the actual in-game deck."

        return {
            "status": status,
            "configured": configured,
            "actual": actual,
            "active": active,
            "mismatches": mismatches,
            "unrecognized": unrecognized,
            "last_verified": last_verified,
            "note": note,
        }

    def sync_deck_with_config(self) -> dict[str, object]:
        """If the running bot's deck differs from the configured deck,
        pause the bot and report the mismatch so the user can restart with
        the updated configuration.

        Returns the deck_sync_status after attempting sync.
        """
        with self._config_lock:
            bot = self._bot
            active_deck = list(self._active_deck) if self._active_deck else None
            configured = list(self.config.bot.deck)

        if bot is None:
            # No bot running; nothing to sync.
            return self.deck_sync_status

        if active_deck == configured:
            return self.deck_sync_status

        # Deck mismatch: pause the bot so it doesn't keep playing with the
        # wrong deck. The user must restart to pick up changes.
        bot.pause()

        return self.deck_sync_status

    def _set_active_deck(self, deck: list[str]) -> None:
        """Record the deck the running bot is using. Called from _run()."""
        with self._config_lock:
            self._active_deck = list(deck)

    @property
    def is_external(self) -> bool:
        """Whether the running bot plays what clients ask for."""
        with self._lock:
            bot = self._bot
        return bot is not None and bot.is_external

    @property
    def screen_capture(self) -> ScreenCapture | None:
        """The shared screen capture source, or None if no bot is running."""
        return self._screen_capture

    @property
    def active_actions(self) -> Sequence[type[Action]]:
        """The running bot's actions, or the next bot's if stopped."""
        with self._lock:
            bot = self._bot
        if bot is not None:
            actions = getattr(bot, "actions", None)
            if actions is not None:
                return actions
        return self.actions

    @property
    def active_policy(self) -> Literal["builtin", "external"]:
        """The running bot's policy, or the configured one if stopped."""
        with self._lock:
            bot = self._bot
        if bot is not None:
            return "external" if bot.is_external else "builtin"
        with self._config_lock:
            return self.config.bot.policy

    @property
    def active_intelligence_mode(self) -> IntelligenceMode:
        """The running bot's intelligence mode, or the configured one."""
        with self._lock:
            bot = self._bot
        if bot is not None:
            mode = getattr(bot, "intelligence_mode", "off")
            if mode == "shadow":
                return "shadow"
            if mode == "active":
                return "active"
            return "off"
        with self._config_lock:
            if self.config.bot.policy != "builtin":
                return "off"
            return self.config.intelligence.mode

    @property
    def capture_fps(self) -> float:
        """Measured capture frames per second from the shared ScreenCapture,
        or 0.0 if no capture is running."""
        cap = self._screen_capture
        if cap is not None:
            return cap.capture_fps()
        return 0.0

    @property
    def inference_fps(self) -> float:
        """Measured perception inference frames per second from the running
        bot, or 0.0 if no bot is running."""
        with self._lock:
            bot = self._bot
        if bot is not None:
            return getattr(bot, "inference_fps", 0.0)
        return 0.0

    @property
    def last_inference_duration(self) -> float | None:
        """Seconds spent in the last StateReader.run() call, or None."""
        with self._lock:
            bot = self._bot
        if bot is not None:
            return getattr(bot, "last_inference_duration", None)
        return None

    def intelligence_snapshot(self) -> dict[str, object]:
        """The running bot's latest intelligence evaluation, or an idle view."""
        with self._lock:
            bot = self._bot
        if bot is not None:
            snapshot = getattr(bot, "intelligence_snapshot", None)
            if callable(snapshot):
                result = snapshot()
                if isinstance(result, dict):
                    return result
        return {
            "mode": self.active_intelligence_mode,
            "available": False,
            "decision": None,
            "error": None,
            "updated_at": None,
        }

    def economy_snapshot(self) -> dict[str, object]:
        """The running bot's latest battle economy tracker status, or an idle view."""
        with self._lock:
            bot = self._bot
        if bot is not None:
            snapshot = getattr(bot, "economy_snapshot", None)
            if callable(snapshot):
                result = snapshot()
                if isinstance(result, dict):
                    return result
        return {
            "battle_id": 0,
            "in_battle": False,
            "timer_known": False,
            "elapsed": None,
            "own": {
                "elixir": None,
                "screen_elixir": None,
                "model_elixir": None,
                "spent": 0.0,
                "regenerated": 0.0,
                "wasted": 0.0,
                "plays": [],
                "cycle": None,
                "corrections": {
                    "screen_raises": 0,
                    "screen_low_reads": 0,
                    "stale_screen_reads": 0,
                    "cycle_mismatches": 0,
                    "unconfirmed_intents": 0,
                },
            },
            "opponent": {
                "deck": [],
                "deck_known_count": 0,
                "deck_complete": False,
                "cards_seen": [],
                "elixir_exact": None,
                "uncertainty_elixir": 0.0,
                "last_event_lag_ms": 0.0,
                "elixir_low": None,
                "elixir_high": None,
                "waste_low": None,
                "waste_high": None,
                "unseen_cost_budget": 0.0,
                "timing_uncertainty": 0.0,
                "availability": [],
                "hand_size_probability": {},
                "plays": [],
                "estimated_from_elapsed": None,
            },
            "commitment": None,
            "assumptions": [],
            "limitations": [
                "Economy tracker is not in a battle; no elixir or cycle is currently tracked.",
            ],
        }

    def _running_bot(self) -> Bot:
        """The running or paused bot, or raise NOT_RUNNING."""
        with self._lock:
            bot = self._bot
            stopping = self._stop_requested
        if bot is None or stopping:
            raise PlayRejected(Reason.NOT_RUNNING, "The bot isn't running.")
        return bot

    def tap(self, x: float, y: float) -> None:
        """Tap the device screen at normalised coordinates (x, y) in [0, 1],
        where (0, 0) is top-left and (1, 1) is bottom-right. Works while the
        bot is running or paused."""
        bot = self._running_bot()
        bot.emulator.click(x * DISPLAY_WIDTH, y * DISPLAY_HEIGHT)

    def swipe(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration_ms: int = 300,
    ) -> None:
        """Swipe from (x1, y1) to (x2, y2) over duration_ms milliseconds, in
        device display coordinates."""
        bot = self._running_bot()
        bot.emulator.swipe(
            x1 * DISPLAY_WIDTH,
            y1 * DISPLAY_HEIGHT,
            x2 * DISPLAY_WIDTH,
            y2 * DISPLAY_HEIGHT,
            duration_ms,
        )

    def submit_play(
        self,
        play: Play,
        *,
        frame: int | None = None,
        max_age: float = 1.0,
        timeout: float = 2.0,
    ) -> PlayResult:
        """Ask the running bot to make play, on its next battle frame, and
        wait until it has. Raises PlayRejected with the reason it wasn't
        made, including TIMEOUT if the bot didn't get to it in timeout
        seconds (it then never will)."""
        with self._lock:
            bot = self._bot
            stopping = self._stop_requested
        if bot is None or stopping:
            raise PlayRejected(Reason.NOT_RUNNING, "The bot isn't running.")
        if not bot.is_external:
            raise PlayRejected(
                Reason.BUILTIN_POLICY,
                "The bot is playing with its built-in policy. Set "
                "bot.policy to external, then restart it.",
            )
        if bot.is_paused:
            raise PlayRejected(Reason.PAUSED, "The bot is paused.")
        request = PlayRequest(play=play, frame=frame, max_age=max_age)
        future = bot.requests.submit(request)
        try:
            return future.result(timeout=timeout)
        except FutureTimeout:
            if future.cancel():
                raise PlayRejected(
                    Reason.TIMEOUT,
                    f"The bot didn't get to the play in {timeout} seconds.",
                ) from None
            # The bot took it just in time.
            return future.result()

    def add_config_listener(self, listener: Callable[[Config], None]) -> None:
        """Called with the config after every update_config(), on the
        thread that made the change."""
        with self._listeners_lock:
            self._config_listeners.append(listener)

    def remove_config_listener(
        self, listener: Callable[[Config], None]
    ) -> None:
        """Stop calling listener on config updates."""
        with self._listeners_lock, contextlib.suppress(ValueError):
            self._config_listeners.remove(listener)

    def update_config(self, changes: dict) -> None:
        """Apply some settings, e.g. ``{"bot": {"load_deck": True}}``. A
        running bot keeps the settings it started with. Raises pydantic's
        ValidationError, changing nothing, if any setting is invalid."""
        with self._config_lock:
            apply_changes(self.config, changes)
            with self._listeners_lock:
                listeners = list(self._config_listeners)
            for listener in listeners:
                listener(self.config)

    def add_status_listener(
        self, listener: Callable[[BotStatus], None]
    ) -> None:
        """Called with the new status after every change, including when
        the bot shuts down on its own after a crash."""
        with self._listeners_lock:
            self._status_listeners.append(listener)

    def remove_status_listener(
        self, listener: Callable[[BotStatus], None]
    ) -> None:
        """Stop calling listener on status changes."""
        with self._listeners_lock:
            self._status_listeners.remove(listener)

    @property
    def is_running(self) -> bool:
        """True from start() until the bot has fully shut down."""
        with self._lock:
            return self._thread is not None

    @property
    def is_paused(self) -> bool:
        with self._lock:
            bot = self._bot
        return bot is not None and bot.is_paused

    @property
    def status(self) -> BotStatus:
        with self._lock:
            running = self._thread is not None
            stopping = self._stop_requested
            bot = self._bot
        if not running:
            return BotStatus.STOPPED
        if stopping:
            return BotStatus.STOPPING
        if bot is not None and bot.is_paused:
            return BotStatus.PAUSED
        return BotStatus.RUNNING

    def start(self, mode: BotMode | None = None) -> bool:
        """Start a bot with the current config. False if one is already
        running or still shutting down, so two never run at once.

        ``mode`` is what the bot may do: ``observe`` (the default), ``battle``
        or ``teach``. Without it, the last mode requested is kept (observe
        at first)."""
        if mode is not None and mode not in ("observe", "battle", "teach"):
            raise ValueError(f"Unknown bot mode: {mode!r}")
        with self._lock:
            if self._thread is not None:
                return False
            self._stop_requested = False
            if mode is not None:
                self._mode = mode
            # A copy, so changes made while it runs can't reach it halfway.
            with self._config_lock:
                config = self.config.model_copy(deep=True)
            self._thread = threading.Thread(
                target=self._run, args=(config, self._mode), daemon=True
            )
            self._thread.start()
        logger.info("Starting bot")
        self._emit_status()
        return True

    def stop(self) -> bool:
        """Ask the bot to stop. Returns at once, with the status STOPPING
        until it has. False if there was nothing to stop."""
        with self._lock:
            if self._thread is None or self._stop_requested:
                return False
            self._stop_requested = True
            bot = self._bot
        # If the bot is still being created, _run sees _stop_requested.
        if bot is not None:
            bot.stop()
        logger.info("Stopping bot")
        self._emit_status()
        return True

    def pause(self) -> bool:
        """False if there's no running bot to pause, or it's paused."""
        with self._lock:
            bot = self._bot
            stopping = self._stop_requested
        if bot is None or stopping or bot.is_paused:
            return False
        bot.pause()
        self._emit_status()
        return True

    def resume(self) -> bool:
        """False if there's no paused bot to resume."""
        with self._lock:
            bot = self._bot
            stopping = self._stop_requested
        if bot is None or stopping or not bot.is_paused:
            return False
        bot.resume()
        self._emit_status()
        return True

    def toggle_pause(self) -> bool:
        """Pause or resume. Returns whether the bot is now paused."""
        if not self.pause():
            self.resume()
        return self.is_paused

    def close(self, timeout: float = 10) -> None:
        """Stop the bot and wait for it. For app shutdown, so the screen
        recording doesn't outlive the app."""
        with self._lock:
            thread = self._thread
        self.stop()
        if thread is not None:
            thread.join(timeout=timeout)

    def _emit_status(self) -> None:
        with self._emit_lock:
            status = self.status
            with self._listeners_lock:
                listeners = list(self._status_listeners)
            for listener in listeners:
                try:
                    listener(status)
                except Exception:
                    logger.exception("Status listener failed")

    def _emit_frame(self, frame: np.ndarray) -> None:
        with self._listeners_lock:
            listeners = list(self._frame_listeners)
        for listener in listeners:
            try:
                listener(frame)
            except Exception:
                logger.exception("Frame listener failed")

    def _emit_observation(self, observation: Observation) -> None:
        self._observation = observation
        with self._listeners_lock:
            listeners = list(self._observation_listeners)
        for listener in listeners:
            try:
                listener(observation)
            except Exception:
                logger.exception("Observation listener failed")

    def _run(self, config: Config, mode: BotMode = "observe") -> None:
        """Runs on the bot's thread, with the config it started with."""
        try:
            actions = (
                self._actions
                if self._actions is not None
                else actions_for_deck(config.bot.deck)
            )
            # Create a shared screen capture source so the dashboard and the
            # bot's perception pipeline both read from one JPEG server
            # connection instead of each opening their own.
            screen_capture = ScreenCapture(
                config.adb.device_serial,
                SCREENSHOT_WIDTH,
                SCREENSHOT_HEIGHT,
            )
            screen_capture.start()
            self._screen_capture = screen_capture
            try:
                try:
                    bot = Bot(
                        actions=actions,
                        config=config,
                        on_frame=self._emit_frame,
                        on_observation=self._emit_observation,
                        policy=self.policy,
                        frame_source=screen_capture,
                    )
                except TypeError:
                    # Test doubles may not accept frame_source in their
                    # constructor; set it after construction instead.
                    bot = Bot(
                        actions=actions,
                        config=config,
                        on_frame=self._emit_frame,
                        on_observation=self._emit_observation,
                        policy=self.policy,
                    )
                    bot.frame_source = screen_capture
                    if getattr(bot, "emulator", None) is not None:
                        bot.emulator.screen_capture = screen_capture
                # Set after construction so test doubles with the old
                # constructor signature keep working.
                bot.mode = mode
                with self._lock:
                    self._bot = bot
                    stop_now = self._stop_requested
                self._set_active_deck(config.bot.deck)
                if stop_now:
                    bot.stop()
                elif bot.is_paused:
                    self._emit_status()
                bot.run()
            finally:
                screen_capture.stop()
        except Exception as e:
            # Raising here would only reach the console, so log instead:
            # that reaches the console, the log file and the API event stream.
            if not isinstance(e, WikifiedError):
                crash = WikifiedError("003", "Bot crashed.")
                crash.__cause__ = e
                e = crash
            logger.opt(exception=e).error(str(e).strip())
        finally:
            # Bot.run has closed the emulator by now, so a new bot can start.
            with self._lock:
                self._bot = None
                self._thread = None
                self._observation = None
                self._stop_requested = False
            self._screen_capture = None
            logger.info("Bot stopped")
            self._emit_status()

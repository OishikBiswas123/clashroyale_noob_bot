import itertools
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

import numpy as np
from loguru import logger

from clashroyale_noob_bot.actions.generic.action import Action
from clashroyale_noob_bot.bot.plays import (
    Play,
    PlayRejected,
    PlayRequest,
    PlayRequests,
    PlayResult,
    Reason,
    check,
)
from clashroyale_noob_bot.bot.policy import Policy, ScoringPolicy
from clashroyale_noob_bot.bot.visualizer import FrameCallback, Visualizer
from clashroyale_noob_bot.capture import ScreenCapture
from clashroyale_noob_bot.config import Config
from clashroyale_noob_bot.constants.device_screen import (
    DISPLAY_HEIGHT,
    DISPLAY_WIDTH,
    HAND_CARD_BOXES,
    TILE_HEIGHT,
    TILE_INIT_X,
    TILE_INIT_Y,
    TILE_WIDTH,
)
from clashroyale_noob_bot.detectors.state_reader import StateReader
from clashroyale_noob_bot.emulator import Emulator
from clashroyale_noob_bot.game import ScreenName, Screens, game_data
from clashroyale_noob_bot.game.cards import Card
from clashroyale_noob_bot.game.state import State

# What the bot is allowed to do while it runs:
# - observe: watch, read state and show the scene; never tap the game.
#   Copy Deck works here. External client plays (POST /api/play) are still
#   served when bot.policy is external, since a client explicitly asked.
# - battle: play cards with the policy, and (when auto_start_game is on)
#   tap through the lobby and end-of-game screens.
# - teach: never tap; record the user's own plays so the bot can learn.
BotMode = Literal["observe", "battle", "teach"]

# Screens the bot just waits through.
WAITING_SCREENS = {ScreenName.UNKNOWN}
# Button name to tap for each menu screen, when detected by ButtonDetector.
_SCREEN_BUTTON: dict[ScreenName, str] = {
    ScreenName.LOBBY: "battle",
    ScreenName.END_OF_GAME: "play_again",
    ScreenName.BYPASS_END_OF_GAME: "ok",
}
# Safe buttons the bot can tap to recover from an UNKNOWN screen when
# auto_start_game is on, in priority order.
_RECOVERY_BUTTONS: tuple[str, ...] = (
    "reload",
    "continue",
    "claim",
    "close_x",
    "battle_tab",
)
# Seconds between looks at a screen outside a battle. Nothing there needs
# an answer faster.
SCREEN_POLL_DELAY = 0.5
# How long to wait before retrying an end-of-game tap that didn't take.
END_OF_GAME_RETRY_DELAY = 10.0
# The most steps a second: the bot reads the screen and decides what to
# play at most this often, on a fixed schedule.
MAX_FPS = 10
STEP_PERIOD = 1 / MAX_FPS
# How many recent frames' times the bot remembers, to tell how old the
# frame a client decided on is.
FRAME_HISTORY = 256

# Frame numbers, unique for the life of the process, so a frame number from
# one run of the bot can't be mistaken for one from the next.
_frame_numbers = itertools.count(1)

# Consecutive frames that must show a played card absent from the hand before
# the play counts as landed. One noisy frame is not enough: the elixir digit
# can read low, a card slot can flicker while it animates, and acting on that
# made the bot re-send the same play and queue taps that spent cards it never
# chose.
PENDING_CONFIRM_FRAMES = 2


class Device(Protocol):
    """The phone, or an emulator: frames from it, and taps on it."""

    def take_screenshot(self) -> np.ndarray | None: ...
    def click(self, x: float, y: float) -> None: ...
    def tap_sequence(self, points: Sequence[tuple[float, float]]) -> None: ...
    def swipe(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration_ms: int = 300,
    ) -> None: ...
    def load_deck(self, cards: Sequence[Card]) -> None: ...
    def close(self) -> None: ...


class StateSource(Protocol):
    """Reads the game's state from a frame."""

    def run(self, image: np.ndarray) -> State | None: ...
    def record_play(
        self, card: Card, tile_x: int, tile_y: int, now: float
    ) -> None: ...
    def close(self) -> None: ...


class FrameViewer(Protocol):
    """Shows or saves each frame with what was read from it."""

    def run(self, image: np.ndarray, state: State) -> None: ...


@dataclass(frozen=True)
class PendingPlay:
    """A card the bot has tapped, which the frames don't yet show played."""

    card: Card
    # Hand position, 0-3.
    index: int
    # Where it was tapped, in tiles.
    tile_x: int
    tile_y: int
    # Elixir just before the play.
    elixir: int
    started: float
    deadline: float
    # How many consecutive battle frames showed the card gone from the hand.
    confirmations: int = 0

    def landed(self, state: State) -> bool:
        """Whether this frame shows the card played.

        The play has landed only when the card is gone from the whole hand
        (the next card, then the four hand slots) on a real battle frame.
        Elixir reading lower and a single slot changing are not proof: the
        elixir reader may read low and the hand animates while the card is
        played, so either alone produced false confirmations and rapid
        duplicate taps that spent cards the bot never chose.
        """
        if len(state.cards) < 1 + 4:
            return False
        return all(card != self.card for card in state.cards[1:5])


@dataclass(frozen=True)
class Observation:
    """One frame's State, as the bot read it."""

    frame: int
    # When it was read: time.time(), for clients, and time.monotonic(), for
    # telling its age.
    time: float
    monotonic: float
    state: State
    # The card the bot last played, while the frames don't yet show it
    # played. The bot won't play again until they do.
    pending: PendingPlay | None
    # The sequence number of the source capture frame this observation was
    # read from. Associates detection results with the exact source frame.
    capture_seq: int = 0
    # The device's reported capture time for the source frame, in seconds.
    capture_ts: float = 0.0


type ObservationCallback = Callable[[Observation], None]


class Bot:
    def __init__(
        self,
        actions: Sequence[type[Action]],
        config: Config,
        on_frame: FrameCallback | None = None,
        *,
        on_observation: ObservationCallback | None = None,
        policy: Policy | None = None,
        device: Device | None = None,
        state_reader: StateSource | None = None,
        visualizer: FrameViewer | None = None,
        frame_source: ScreenCapture | None = None,
        mode: BotMode = "battle",
    ) -> None:
        """Without ``device``, ``state_reader`` or ``visualizer``, the bot makes
        its own from ``config``. Either way it owns them, and closes the
        device and the state reader when it stops.

        Without ``policy``, ``config.bot.policy`` decides: the built-in
        ScoringPolicy, or none (external), so the bot plays what's sent to
        ``requests``. ``on_observation`` is called with every frame read.
        ``mode`` defaults to ``battle`` so direct Bot construction keeps
        playing; the dashboard starts bots in ``observe`` mode through the
        controller instead.
        """
        if mode not in ("observe", "battle", "teach"):
            raise ValueError(f"Unknown bot mode: {mode!r}")
        self._mode: BotMode = mode
        # Optional hook called with every in-battle frame while in teach
        # mode (set by the controller when Teach Mode is active).
        self.on_teach_frame: Callable[[State], None] | None = None
        self.actions = actions
        self.auto_start = config.bot.auto_start_game
        self._end_of_game_clicked_at: float | None = None
        self._bypass_end_of_game_clicked_at: float | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()

        # The StateReader checks the deck size, before the emulator is created.
        cards = [action.CARD for action in actions]
        if policy is None and config.bot.policy == "builtin":
            fallback = ScoringPolicy(actions)
            intelligence_mode = config.intelligence.mode
            if intelligence_mode in ("shadow", "active"):
                # Imported lazily so the intelligence package can use the
                # bot's play rules without a circular package import.
                from clashroyale_noob_bot.intelligence.policy import (
                    IntelligencePolicy,
                )

                policy = IntelligencePolicy.from_config(
                    config, fallback=fallback, mode=intelligence_mode
                )
            else:
                policy = fallback
        # None: external. Plays come from requests.
        self.policy = policy
        self.requests = PlayRequests()
        self.on_observation = on_observation
        self.observation: Observation | None = None
        self._frame_times: deque[tuple[int, float]] = deque(
            maxlen=FRAME_HISTORY
        )
        # Inference performance tracking.
        self._inference_durations: deque[float] = deque(maxlen=FRAME_HISTORY)
        self._inference_fps_start = time.monotonic()
        self._inference_frame_count = 0
        self._inference_fps = 0.0
        self._last_inference_duration: float | None = None

        # The longest the bot waits for a card it played to show as played.
        self.play_action_delay = config.ingame.play_action
        self.pending_play: PendingPlay | None = None
        # Whether _observe already evaluated the pending play on this frame,
        # so the pending check runs once per frame instead of confirming
        # twice on the same image.
        self._pending_evaluated = False
        if visualizer is None:
            visualizer = Visualizer(
                **config.visuals.model_dump(), on_frame=on_frame
            )
        self.visualizer = visualizer
        if state_reader is None:
            state_reader = StateReader(cards=cards)
        self.state_reader = state_reader

        # The emulator owns a screen-recording process and a frame thread,
        # so it is created last and closed again if anything after it fails.
        if device is None:
            device = Emulator(
                device_serial=config.adb.device_serial,
                screen_capture=frame_source,
            )
        self.emulator = device
        self.frame_source = frame_source
        try:
            if config.bot.load_deck:
                self.emulator.load_deck(cards)
                # Pause so the user can finish copying the deck in Clash
                # Royale before the bot taps anything.
                self._pause_event.set()
                logger.info(
                    "Opened the deck link on the device. Copy the deck in "
                    "Clash Royale, then resume the bot."
                )
        except BaseException:
            self.emulator.close()
            raise

    @property
    def mode(self) -> BotMode:
        """What the bot is allowed to do: observe, battle or teach."""
        return self._mode

    @mode.setter
    def mode(self, value: BotMode) -> None:
        if value not in ("observe", "battle", "teach"):
            raise ValueError(f"Unknown bot mode: {value!r}")
        if value != self._mode:
            logger.info(f"Bot mode is now {value}")
            self._mode = value

    @property
    def inference_fps(self) -> float:
        """Measured perception inference frames per second."""
        return self._inference_fps

    @property
    def last_inference_duration(self) -> float | None:
        """Seconds spent in the last StateReader.run() call, or None."""
        return self._last_inference_duration

    def _log_and_wait(self, prefix: str, delay: float) -> None:
        suffix = ""
        if delay > 1:
            suffix = "s"
        message = f"{prefix}. Waiting for {delay} second{suffix}."
        logger.info(message)
        # Returns early if stop() is called, so stopping is never delayed.
        self._stop_event.wait(delay)

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def pause(self) -> None:
        if not self.is_paused:
            self._pause_event.set()
            logger.info("Bot paused.")

    def resume(self) -> None:
        if self.is_paused:
            self._pause_event.clear()
            logger.info("Bot resumed.")

    def toggle_pause(self) -> None:
        if self.is_paused:
            self.resume()
        else:
            self.pause()

    @staticmethod
    def _get_tile_centre(tile_x: int, tile_y: int) -> tuple[float, float]:
        x = TILE_INIT_X + (tile_x + 0.5) * TILE_WIDTH
        y = DISPLAY_HEIGHT - TILE_INIT_Y - (tile_y + 0.5) * TILE_HEIGHT
        return x, y

    @staticmethod
    def _get_card_centre(card_n: int) -> tuple[float, float]:
        left, top, right, bottom = HAND_CARD_BOXES[card_n]
        return (left + right) / 2, (top + bottom) / 2

    @property
    def is_external(self) -> bool:
        """Whether the bot plays what clients ask for, not its own policy."""
        return self.policy is None

    @property
    def intelligence_mode(self) -> Literal["off", "shadow", "active"]:
        """The running intelligence mode of the active policy."""
        mode = getattr(self.policy, "mode", None)
        if mode == "shadow":
            return "shadow"
        if mode == "active":
            return "active"
        return "off"

    def intelligence_snapshot(self) -> dict[str, object]:
        """Latest decision/evaluation status for the API."""
        snapshot = getattr(self.policy, "snapshot", None)
        if callable(snapshot):
            result = snapshot()
            if isinstance(result, dict):
                return result
        return {
            "mode": self.intelligence_mode,
            "available": False,
            "decision": None,
            "error": None,
            "updated_at": None,
        }

    def economy_snapshot(self) -> dict[str, object]:
        """Latest battle economy tracker status for the API."""
        snapshot = getattr(self.policy, "economy_snapshot", None)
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

    def compute_state(self) -> State | None:
        # Get the newest frame from the shared capture source if one is
        # configured. Otherwise fall back to the emulator's own screenshot
        # capture (backward compatibility).
        screenshot = None
        capture_seq = 0
        capture_ts = 0.0
        if self.frame_source is not None:
            frame = self.frame_source.get_latest()
            if frame is not None:
                screenshot = frame.image
                capture_seq = frame.seq
                capture_ts = frame.captured
        if screenshot is None:
            screenshot = self.emulator.take_screenshot()
        if screenshot is None:
            return None
        # Measure perception (StateReader) inference time separately from
        # capture so we can report capture FPS vs. inference FPS.
        inference_start = time.monotonic()
        state = self.state_reader.run(screenshot)
        inference_duration = time.monotonic() - inference_start
        self._last_inference_duration = inference_duration
        self._inference_durations.append(inference_duration)
        self._inference_frame_count += 1
        now = time.monotonic()
        if now - self._inference_fps_start >= 1.0:
            self._inference_fps = self._inference_frame_count / (
                now - self._inference_fps_start
            )
            self._inference_frame_count = 0
            self._inference_fps_start = now
        if state is not None:
            # Associate the state with the exact source frame so detection
            # results are never displayed as newer than the image they came
            # from.
            state.capture_seq = capture_seq
            state.capture_ts = capture_ts
            self.visualizer.run(screenshot, state)
        return state

    def play(self, play: Play) -> None:
        """Tap the card, then the tile."""
        card_centre = self._get_card_centre(play.hand_index)
        tile_centre = self._get_tile_centre(play.tile_x, play.tile_y)
        self.emulator.tap_sequence([card_centre, tile_centre])

    def _observe(self, state: State) -> None:
        if state.screen == ScreenName.IN_GAME:
            # Clears the pending play if this frame shows it landed, so the
            # observation says whether the bot can play now.
            self._pending_evaluated = False
            self._waiting_for_play(state)
            self._pending_evaluated = True
        elif state.screen != ScreenName.UNKNOWN:
            # A transient UNKNOWN frame (UI animation, popup, recognition
            # flicker) does not prove the card wasn't played; dropping the
            # guard there unlocked a blind play on the next battle frame.
            self.pending_play = None
            self._pending_evaluated = False
        frame = next(_frame_numbers)
        now = time.monotonic()
        self._frame_times.append((frame, now))
        self.observation = Observation(
            frame=frame,
            time=time.time(),
            monotonic=now,
            state=state,
            pending=self.pending_play,
            capture_seq=state.capture_seq,
            capture_ts=state.capture_ts,
        )
        if self.on_observation is not None:
            self.on_observation(self.observation)

    def _frame_time(self, frame: int) -> float | None:
        for number, read_at in reversed(self._frame_times):
            if number == frame:
                return read_at
        return None

    def _click_screen(
        self, name: ScreenName, state: State | None = None
    ) -> None:
        button_name = _SCREEN_BUTTON.get(name)
        if state is not None and button_name is not None:
            for button in state.buttons:
                if button.name == button_name:
                    self.emulator.click(
                        button.x * DISPLAY_WIDTH, button.y * DISPLAY_HEIGHT
                    )
                    return
        click_xy = Screens.get(name).click_xy
        if click_xy is None:
            raise ValueError(f"{name} screen has no click coordinates")
        self.emulator.click(*click_xy)

    def _try_recover_unknown(self, state: State) -> bool:
        """When auto_start is on and an UNKNOWN screen shows a safe recovery
        control (e.g. a popup close button or the Battle nav tab), tap it."""
        if not self.auto_start or not state.buttons:
            return False
        if self.mode != "battle":
            return False
        by_name = {b.name: b for b in state.buttons}
        for name in _RECOVERY_BUTTONS:
            button = by_name.get(name)
            if button is not None:
                self.emulator.click(
                    button.x * DISPLAY_WIDTH, button.y * DISPLAY_HEIGHT
                )
                self._log_and_wait(
                    f"Tapped {button.name} on the unknown screen", 2
                )
                return True
        return False

    def step(self, state: State | None) -> State | None:

        old_screen = state.screen if state else None
        state = self.compute_state()
        if state is None:
            return state
        self._observe(state)

        new_screen = state.screen
        if new_screen != old_screen:
            logger.info(f"New screen state: {new_screen}")
        if new_screen != ScreenName.IN_GAME:
            self.requests.reject_waiting(
                Reason.NOT_IN_BATTLE, f"Not in a battle: on {new_screen}."
            )

        # Wait here, before the end-of-game flags below are cleared, so a
        # flicker through one of these screens can't cause a second tap.
        if new_screen in WAITING_SCREENS:
            if self._try_recover_unknown(state):
                return state
            self._log_and_wait(
                f"Waiting on the {new_screen} screen", SCREEN_POLL_DELAY
            )
            return state

        # Observing (and teaching) never taps menus: the bot just watches
        # and reports what screen it sees until a battle is on screen.
        if self.mode != "battle" and new_screen != ScreenName.IN_GAME:
            self._log_and_wait(
                f"Waiting on the {new_screen} screen", SCREEN_POLL_DELAY
            )
            return state

        now = time.monotonic()
        if new_screen == ScreenName.END_OF_GAME:
            if (
                self._end_of_game_clicked_at is None
                or now - self._end_of_game_clicked_at
                >= END_OF_GAME_RETRY_DELAY
            ):
                self._click_screen(ScreenName.END_OF_GAME, state)
                self._end_of_game_clicked_at = now
                self._log_and_wait("Clicked END_OF_GAME screen", 2)
            else:
                self._log_and_wait(
                    f"Waiting on the {new_screen} screen", SCREEN_POLL_DELAY
                )
            return state
        self._end_of_game_clicked_at = None

        if new_screen == ScreenName.BYPASS_END_OF_GAME:
            if (
                self._bypass_end_of_game_clicked_at is None
                or now - self._bypass_end_of_game_clicked_at
                >= END_OF_GAME_RETRY_DELAY
            ):
                self._click_screen(ScreenName.BYPASS_END_OF_GAME, state)
                self._bypass_end_of_game_clicked_at = now
                self._log_and_wait("Clicked BYPASS_END_OF_GAME screen", 2)
            else:
                self._log_and_wait(
                    f"Waiting on the {new_screen} screen", SCREEN_POLL_DELAY
                )
            return state
        self._bypass_end_of_game_clicked_at = None

        if self.auto_start and new_screen == ScreenName.LOBBY:
            self._click_screen(ScreenName.LOBBY, state)
            self._log_and_wait("Starting game", 2)
            return state

        # Only play cards in a battle, never in the lobby.
        if new_screen != ScreenName.IN_GAME:
            self._log_and_wait(
                f"Waiting on the {new_screen} screen", SCREEN_POLL_DELAY
            )
            return state

        self._handle_game_step(state)
        return state

    def _waiting_for_play(self, state: State) -> bool:
        """Whether a card the bot played hasn't yet shown as played. Until
        it does, the frames still show it in hand with the elixir unspent,
        and the bot would play it again.

        The pending play is evaluated once per frame: the observation and the
        game step see the same frame, and two confirmations from one frame
        would defeat the two-frame confirmation rule.
        """
        if self._pending_evaluated:
            self._pending_evaluated = False
            return self.pending_play is not None
        pending = self.pending_play
        if pending is None:
            return False
        now = time.monotonic()
        if pending.landed(state):
            confirmations = pending.confirmations + 1
            if confirmations >= PENDING_CONFIRM_FRAMES:
                logger.debug(
                    f"{pending.card.name} played and confirmed after "
                    f"{now - pending.started:.2f} seconds."
                )
                self.state_reader.record_play(
                    pending.card, pending.tile_x, pending.tile_y, now
                )
                self.pending_play = None
                return False
            # Seen gone once: keep waiting for the next frame to agree.
            self.pending_play = replace(pending, confirmations=confirmations)
            return True
        if pending.confirmations:
            # The card is back in hand on this frame: the earlier frame was a
            # recognition blip, not a play.
            self.pending_play = replace(pending, confirmations=0)
        if now < pending.deadline:
            return True
        logger.warning(
            f"{pending.card.name} tap was not confirmed after "
            f"{self.play_action_delay:g} seconds (missed tap?); resyncing "
            "on the next stable frame."
        )
        self.pending_play = None
        return False

    def _in_countdown(self, state: State) -> bool:
        """Whether the battle timer shows the pre-match countdown.

        The hand and arena are already on screen before the match starts, so
        taps sent then are not accepted by the game. A battle timer that is
        readable at exactly the start (elapsed 0) is the countdown; a timer
        that is not readable yet does not block, so a bot started mid-battle
        still plays immediately.
        """
        elapsed = game_data.seconds_since_start(state.timer)
        return elapsed is not None and elapsed <= 0.0

    def _handle_game_step(self, state: State) -> None:
        # The bot never waits after a step in a battle: it looks again at
        # the next tick (MAX_FPS a second), so it plays as soon as a card
        # is affordable or worth playing, and as soon as the last card it
        # played has landed.
        if self.mode == "teach":
            # Teach mode never taps: record the frame so the user's own
            # plays can be inferred and learned from.
            if self.on_teach_frame is not None:
                self.on_teach_frame(state)
            return
        if self.policy is None:
            # External client: an explicit POST /api/play is honoured in
            # observe mode too; it is the client itself asking.
            self._serve_request(state)
            return
        if self.mode != "battle":
            # Observing with the built-in policy: never play a card.
            return
        if self._waiting_for_play(state):
            return
        if self._in_countdown(state):
            return
        play = self.policy.choose(state)
        if play is None:
            return
        try:
            card = check(state, play)
        except PlayRejected as e:
            logger.warning(f"The policy chose a play it can't make: {e}")
            return
        self._make(play, card, state)

    def _serve_request(self, state: State) -> None:
        """Make the play a client asked for, if it's still allowed."""
        request = self.requests.take()
        if request is None:
            return
        try:
            card = self._check_request(request, state)
        except PlayRejected as e:
            logger.debug(f"Refused {request.play}: {e}")
            request.future.set_exception(e)
            return
        logger.info(
            f"Playing {card.name} at "
            f"({request.play.tile_x}, {request.play.tile_y}) for a client"
        )
        self._make(request.play, card, state)
        frame = self.observation.frame if self.observation else 0
        request.future.set_result(
            PlayResult(card=card, play=request.play, frame=frame)
        )

    def _check_request(self, request: PlayRequest, state: State) -> Card:
        if request.frame is not None:
            read_at = self._frame_time(request.frame)
            if read_at is None:
                raise PlayRejected(
                    Reason.STALE, f"Frame {request.frame} is unknown or old."
                )
            age = time.monotonic() - read_at
            if age > request.max_age:
                raise PlayRejected(
                    Reason.STALE,
                    f"Frame {request.frame} is {age:.2f} seconds old, "
                    f"older than max_age ({request.max_age}).",
                )
        if self._waiting_for_play(state):
            raise PlayRejected(
                Reason.PLAY_PENDING,
                "The last card played hasn't shown as played yet.",
            )
        return check(state, request.play)

    def _make(self, play: Play, card: Card, state: State) -> None:
        self.play(play)
        now = time.monotonic()
        self.pending_play = PendingPlay(
            card=card,
            index=play.hand_index,
            tile_x=play.tile_x,
            tile_y=play.tile_y,
            elixir=state.elixir,
            started=now,
            deadline=now + self.play_action_delay,
        )

    def run(self) -> None:
        """Play until stop() is called. Always closes the emulator on exit."""
        state = None
        next_step = time.monotonic()
        try:
            while not self._stop_event.is_set():
                if self.is_paused:
                    self._stop_event.wait(0.1)
                    continue

                if self._stop_event.wait(next_step - time.monotonic()):
                    break
                # The next tick on the schedule. If the last step ran over
                # by a whole tick or more, the schedule starts again from
                # now, rather than running the missed ticks back to back on
                # frames that are already old.
                now = time.monotonic()
                next_step += STEP_PERIOD
                if next_step <= now:
                    next_step = now + STEP_PERIOD

                state = self.step(state)
        except KeyboardInterrupt:
            pass
        finally:
            self.requests.close(Reason.NOT_RUNNING, "The bot has stopped.")
            self.state_reader.close()
            self.emulator.close()
        logger.info("Thanks for using CRBAB, see you next time!")

    def stop(self) -> None:
        """Ask run() to return. Safe to call from any thread."""
        self._stop_event.set()

# CONTEXT.md — Clash Royale Noob Bot Handoff

> Generated after completing Phases 1–3 + Phase 6 (live video streaming, bug fixes). Git status: clean. Thirteen commits: `0bc20a5` (Phase 3), `b1257af` (Phase 2), `e55d822` (Phase 1), `3d8cd2d` (Phases 1-5 deck sync/evo/champion), `ae0e4bc` (Phase 6 live video streaming), `92f5a9b` (CONTEXT.md update). Full test suite: **864 passed** (833 original + 31 new). Ruff: clean on all touched files. `node --check web/app.js`: passes.

---

## PART 1: ENTIRE PROJECT ARCHITECTURE & COMPLETED WORK

### Project Overview

**clashroyale_noob_bot** v2.0.0 — a Clash Royale bot platform. Real-time local
computer vision drives every frame (CV never waits on a VLM); a calculation
engine scores every affordable play from a deterministic simulator; a plain
English narrator explains decisions; a localhost dashboard shows scene, decks,
elixir and intelligence; a slow NVIDIA vision model is opt-in and strictly off
the critical path.

- **Tech stack:** Python 3.12, FastAPI + uvicorn, OpenCV/NumPy, OpenVINO,
  Pydantic settings, FastMCP (MCP over `/mcp`), loguru, `requests`, `pytest`,
  `ruff`. Vanilla JS + CSS dashboard (no build step), served from `/`.
- **Entry point:** `clashroyale_noob_bot.cli:main` (console script
  `clashroyale_noob_bot`).
- **Config sections (exact, enforced by tests):** `bot`, `adb`, `visuals`,
  `ingame`, `intelligence`. No `vision` section — vision is configured via env
  vars or untracked `config.secret.yaml` (never returned by `/api/config`).
- **API/WebSocket surface:** `/api` (status, mode, start/stop/pause/resume,
  battle/teach/observe, deck/copy, config, intelligence catalog/decision/economy,
  vision/health, state, actions, play/tap/swipe, screenshot.jpg) plus WS
  `/states`, `/events`, `/frames`, `/video` (continuous live video stream;
  binary per frame: [2-byte header len][JSON header {seq, capture_ts, mono_ts,
  width, height, jpeg_len}][JPEG bytes]).
- **Bot modes:** `observe` (watch, never taps), `battle` (plays + auto-start),
  `teach` (never taps; records user play via `on_teach_frame` hook).
- **Latency contract:** frame capture ~50 ms, unit detector ~12 ms, card
  detector ~2 ms, `MAX_FPS = 10`; p95 ≤ ~150 ms first-frame-seen → tap sent.
  `StrategyEngine.evaluate` ≈145–277 ms (32 candidates). Opponent-response
  prediction bounded to top 2 candidates (~35 ms live defaults).

### Complete Core File Map

| File | Role / key functions & classes |
|------|--------------------------------|
| `clashroyale_noob_bot/cli.py` | Console entry point; `main()` builds config, controller, API app, runs uvicorn. |
| `clashroyale_noob_bot/config.py` | Pydantic settings. `Config` (sections bot/adb/visuals/ingame/intelligence), `BotConfig`, `IntelligenceMode`, `load_config()`, `save_config()`, `apply_changes()`. No vision section. |
| `clashroyale_noob_bot/default_config.yaml` | Shipped defaults for all sections (levels, horizon, weights, macro, defense, opponent, endgame, elixir, tactics). |
| `clashroyale_noob_bot/constants/paths.py` | `SRC_DIR`, `APP_DIR`, `DEFAULT_CONFIG_PATH`, `GAME_DATA_PATH`, `WEB_DIR`, `DATA_DIR`, `DEBUG_DIR`, `SCREENSHOTS_DIR`, `LABELS_DIR`, `ADB_DIR`, `MODELS_DIR`. |
| `clashroyale_noob_bot/constants/device_screen.py` | `DISPLAY_WIDTH`, `DISPLAY_HEIGHT`, `TILE_*`, `HAND_CARD_BOXES`, `TOWER_TILES`, screen coordinates. |
| `clashroyale_noob_bot/constants/screenshot.py` | `SCREENSHOT_WIDTH=368`, `SCREENSHOT_HEIGHT=652` (CSS aspect-ratio must match; test enforces). |
| `clashroyale_noob_bot/constants/__init__.py` | Empty package marker. |
| `clashroyale_noob_bot/utils/__init__.py` | Empty package marker. |
| `clashroyale_noob_bot/utils/error_handling.py` | `WikifiedError(code, message)` — structured error type used by API `ApiError`. |
| `clashroyale_noob_bot/utils/image.py` | `crop()`, `load()`, `resize()` image helpers. |
| `clashroyale_noob_bot/utils/logger.py` | Loguru sink / log file setup for the API event stream. |
| `clashroyale_noob_bot/__init__.py` | Package marker. |
| `clashroyale_noob_bot/game/__init__.py` | Package marker. |
| `clashroyale_noob_bot/game/cards.py` | `Cards` catalog (all playable cards), `Card` dataclass (name, cost, target_anywhere, units), `DECK_SIZE=8`, `HAND_SIZE=4`. |
| `clashroyale_noob_bot/game/units.py` | `Units` — unit name constants (knight, archers, etc.). |
| `clashroyale_noob_bot/game/timers.py` | `Timer` dataclass (time_left, overtime). |
| `clashroyale_noob_bot/game/towers.py` | `Tower`, `Towers`, `UNKNOWN_HP`, `UNKNOWN_LEVEL`. |
| `clashroyale_noob_bot/game/screen.py` / `screens.py` | `ScreenName` StrEnum (lobby, in_game, end_of_game, unknown, …); `Screen` with click_xy. |
| `clashroyale_noob_bot/game/state.py` | `State` — elixir, timer, towers, hand, cards, allies, enemies, screen, buttons, opponent_cards, **`capture_seq`** (source frame sequence number), **`capture_ts`** (device capture time). |
| `clashroyale_noob_bot/game/game_data.py` | `elixir()` regen phases, `unit_stats()`, `card_stats()`, `card_names()`, `max_level()`, `DEFAULT_LEVEL`, `seconds_since_start()`. |
| `clashroyale_noob_bot/game/card_reference.py` | Card reference data (pre-existing ruff error at line 48, out of scope). |
| `clashroyale_noob_bot/game/combat.py` | Combat math (pre-existing ruff error at line 211, out of scope). |
| `clashroyale_noob_bot/game/events.py` | `SpellCast`, `State.events` — spell/event model used by spell detector. |
| `clashroyale_noob_bot/detectors/__init__.py` | Package marker. |
| `clashroyale_noob_bot/detectors/state_reader.py` | `StateReader(cards=…)` — reads frames, battle reset hook, screen detection. |
| `clashroyale_noob_bot/detectors/screen_detector.py` | Detects which Clash Royale screen is showing. |
| `clashroyale_noob_bot/detectors/card_detector.py` | `match_card_crops()` open-set card matcher; `CardMatcher` type. |
| `clashroyale_noob_bot/detectors/deck_screen.py` | `DeckScreenReader(vlm=, matcher=)` — reads 8 deck cards from screenshot; `find_card_boxes()`, `_select_deck_boxes()`, `DeckReadError`, `DeckReadResult(cards, source, confidence, note)`. VLM tried first, CV fallback. |
| `clashroyale_noob_bot/detectors/unit_detector.py` | `UnitDetector` — per-frame unit detection; `SWARM_MERGE_RADIUS=0.3`, `SWARM_OFFSET_CONF=0.2` per channel in `_feet`. |
| `clashroyale_noob_bot/detectors/unit_tracker.py` | `UnitTracker` — tracks units across frames. |
| `clashroyale_noob_bot/detectors/spell_detector.py` | `SpellDetector` — frame-diff tile blobs over `UNIT_VIEW_BOX`; bases vfx+tower_damage, vfx+tower_damage_ambiguous, vfx+tower_damage_unknown, vfx+unit_deaths, vfx_only; `CONFIRM_FRAMES=3`, `COOLDOWN_FRAMES=6`. |
| `clashroyale_noob_bot/detectors/elixir_reader.py` | Reads own elixir from screen. |
| `clashroyale_noob_bot/detectors/tower_hp_reader.py` | Reads tower HP from screen. |
| `clashroyale_noob_bot/detectors/timer_reader.py` | Reads battle timer. |
| `clashroyale_noob_bot/detectors/digit_model.py` | Digit OCR model (OpenVINO). |
| `clashroyale_noob_bot/detectors/opponent_deck.py` | `OpponentDeck` — `saw_card()` tracking of confirmed opponent cards. |
| `clashroyale_noob_bot/detectors/button_detector.py` | Detects UI buttons outside battle. |
| `clashroyale_noob_bot/detectors/openvino_model.py` | OpenVINO model wrapper. |
| `clashroyale_noob_bot/vision/__init__.py` | **NEW (Phase 3).** Exports `VlmClient`, `VlmConfig`, `VlmMode`, `load_vlm_config`. |
| `clashroyale_noob_bot/vision/config.py` | **NEW.** `VlmConfig(mode, model, base_url, api_key, configured)` + `key_masked` property; `load_vlm_config()` from env (`NVIDIA_API_KEY`, `VLM_MODE`, `VLM_MODEL`, `VLM_BASE_URL`) + untracked `config.secret.yaml`; defaults `off`/`nvidia/nemotron-3.5-super-vl-120b-a12b`. |
| `clashroyale_noob_bot/vision/client.py` | **NEW.** `VlmClient` — `available()`, `scene_reader(image_bytes) -> list[str]\|None` (never raises), `health(force=)` cached 60 s; urllib POST to NVIDIA `/v1/chat/completions` with base64 data-URL image; retries/backoff; key never logged/returned. |
| `clashroyale_noob_bot/vision/merge.py` | **NEW.** `VlmExtra(source, value, confidence, ttl_seconds)` + `merge_into(extras, key, extra)` — VLM opinions never override hard CV numbers. |
| `clashroyale_noob_bot/capture/__init__.py` | **NEW (Phase 6).** `ScreenCapture` — dedicated daemon thread continuously pulling JPEG frames from device JPEG server (adb forward `tcp:0` → `localabstract:jpeg_server`), bounded latest-frame buffer (size=1), auto-reconnect, monotonically increasing sequence numbers, `server_received` timestamp (epoch seconds), ADB forward cleanup on stop. `Frame` dataclass (image, captured, server_received, seq, width, height, display_width, display_height, status). |
| `clashroyale_noob_bot/capture/frame_source.py` | **NEW (Phase 6).** `FrameSource` singleton wrapping `ScreenCapture`; `start()`/`stop()`/`get_latest()`/`subscribe(callback)`/`unsubscribe()`. Fans out each new frame to subscribers on the capture thread. Module-level `frame_source()` / `start_frame_source()` / `stop_frame_source()` / `latest_frame()` helpers. One shared JPEG server connection for dashboard + bot perception. |
| `clashroyale_noob_bot/capture/__init__.py` | **NEW (Phase 6).** `ScreenCapture(device_serial, width, height)` — dedicated daemon thread continuously pulling JPEG frames from device JPEG server (adb forward `tcp:0` → `localabstract:jpeg_server`), bounded latest-frame buffer (size=1), auto-reconnect on disconnect, `latest()`/`get_latest()`; `Frame` dataclass (image, captured, seq, width, height, display_width, display_height). |
| `clashroyale_noob_bot/capture/frame_source.py` | **NEW (Phase 6).** `FrameSource` singleton wrapping `ScreenCapture`; `start()`/`stop()`/`get_latest()`/`subscribe(callback)`/`unsubscribe()`. Module-level `frame_source()` / `start_frame_source()` / `stop_frame_source()` / `latest_frame()` helpers. One shared JPEG server connection for dashboard + bot perception. |
| `clashroyale_noob_bot/bot/__init__.py` | Package marker. |
| `clashroyale_noob_bot/bot/bot.py` | `Bot` — `__init__(…, frame_source=None, mode="battle", on_teach_frame=…)`; `mode`, `is_paused`, `pause/resume`, `intelligence_mode`, `intelligence_snapshot()`, `economy_snapshot()`, `step(state)`, `compute_state()` (reads from `frame_source.get_latest()` if set, else `emulator.take_screenshot()`), `inference_fps`, `last_inference_duration` properties, `_handle_game_step(state)` (teach → `on_teach_frame`, never taps; observe → never plays; battle → policy.choose + check + make), `_serve_request()`, `_try_recover_unknown()` (battle only). |
| `clashroyale_noob_bot/bot/controller.py` | `BotController` — `start(mode)`, `stop()`, `pause()`, `resume()`, `set_mode()`, `copy_deck()` (**injects `VlmClient` into `DeckScreenReader(vlm=…)` when available; CV fallback**), `tap()`, `swipe()`, `submit_play()`, `update_config()`, `intelligence_snapshot()`, `economy_snapshot()`, `active_mode`, `active_actions`, `active_policy`, `screen_capture` property, `capture_fps`, `inference_fps`, `last_inference_duration` properties, `_run(config, mode)` on daemon thread (creates shared `ScreenCapture`, passes to `Emulator` and `Bot`). |
| `clashroyale_noob_bot/bot/plays.py` | `Play`, `PlayRejected`, `Reason`, `PlayRequest`, `PlayResult`, `PlayRequests`, `check(state, play)`. |
| `clashroyale_noob_bot/bot/policy.py` | `Policy` base + `ScoringPolicy` fallback. |
| `clashroyale_noob_bot/bot/visualizer.py` | `Visualizer` — annotates frames (`show_images`/`save_images`/`save_labels`). |
| `clashroyale_noob_bot/actions/__init__.py` | `actions_for_deck(deck)`. |
| `clashroyale_noob_bot/actions/generic/action.py` | `Action` base — `CARD`, `check()`, `make()`. |
| `clashroyale_noob_bot/actions/generic/*.py` | `bridge_action`, `defense_action`, `overhead_action`, `spell_action`, `king_action` — generic fallbacks by card type. |
| `clashroyale_noob_bot/actions/*_action.py` | Dedicated actions: archers, arrows, bats, baby_dragon, cannon, fireball, giant, goblin_barrel, knight, minipekka, musketeer, witch, zap. |
| `clashroyale_noob_bot/api/__init__.py` | Package marker. |
| `clashroyale_noob_bot/api/app.py` | `create_app(controller, hub, host)` — FastAPI app, registers operations routes, WS `/states`/`/events`/`/frames`/`/video`, serves `/`, `/style.css`, `/app.js`, `/logo.svg`; MCP at `/mcp`; `SameOriginOnly` loopback middleware. WS `/video` streams binary frames from `controller.screen_capture` (JSON header: `seq`, `capture_ts`, `server_received_ts`, `width`, `height`, `jpeg_len` + JPEG payload). `/frames` still serves annotated frames when `visuals.show_images` is on. |
| `clashroyale_noob_bot/api/events.py` | `EventHub` — pub/sub for status/config/logs/frames. |
| `clashroyale_noob_bot/api/mcp.py` | `create_mcp(ops)` — exposes operations as MCP tools. |
| `clashroyale_noob_bot/api/operations.py` | `operations(controller, latest_frame)` — list of `Operation(fn, method, path, read_only, responses)`; routes GET `/status`/`/mode`/`/vision/health`/`/config`/`/meta`/`/intelligence/*`/`/units/*`/`/cards/*`/`/state`/`/actions`/`/screenshot.jpg`; POST `/start`/`/battle`/`/teach`/`/observe`/`/deck/copy`/`/stop`/`/pause`/`/resume`/`/config/save`/`/intelligence/simulate`/`/play`/`/tap`/`/swipe`; PATCH `/config`. `vision_health()` returns `VlmClient().health()` (no key). |
| `clashroyale_noob_bot/api/schemas.py` | Pydantic response models: `StateOut`, `BattleOut`, `ModeOut`, `DeckCopyOut`, `MetaOut`, `ElixirOut`, `TowerStatsOut`, `CardOut`, `UnitOut`, `CardStatsOut`, `SimulationIn`, `IntelligenceDecisionOut`, etc. |
| `clashroyale_noob_bot/api/security.py` | `SameOriginOnly`, `is_loopback(host)`. |
| `clashroyale_noob_bot/intelligence/__init__.py` | Package marker. |
| `clashroyale_noob_bot/intelligence/strategy.py` | **Core engine.** `StrategyEngine.evaluate(state, economy=, catalog=)` → `DecisionRecord`; `StrategySettings` (weights, horizon, dt, max_candidates_per_card, tactical, planning, macro, defense, opponent, endgame, elixir, tactics, **`opponent_response`**, **`response_risk_weight`**, **`response_max_candidates`**); `from_dict`/`to_dict` for all settings; `_live_response_settings()` (horizon=8, max_responses=3, max_placements_per_card=1); **`DecisionRecord.chosen_score` prefers `chosen_macro_plan.score`** then `chosen_plan.score` then `chosen.score`; **opponent-response pricing** (top raw-positive candidates, subtract `response_risk_weight * threat * confidence` as `opponent_response_risk` term, `response_summary` payload, explanation lines); `_evaluate_plans`, macro plans, defense gate, endgame, elixir conservation. |
| `clashroyale_noob_bot/intelligence/narrator.py` | **NEW (Phase 2).** `narrate(decision) -> {headline, details, caveats, provenance}`; `plain_sentences(decision)`. Built only from `DecisionRecord` numbers: held-elixir threshold, exact vs. estimated opponent elixir, defense reason, opponent-reply risk, endgame. Never invents stats; labels projections/estimates. |
| `clashroyale_noob_bot/intelligence/opponent_response.py` | `OpponentResponseSettings` (**`from_dict`/`to_dict`**, validated), `OurPlay`, `OpponentResponse`, `OpponentResponseResult`, `predict_opponent_responses(state, assessment, our_play, catalog, settings, economy)` — bounded replies the opponent could afford; `DEFAULT_REACTION_DELAY=1.0`. |
| `clashroyale_noob_bot/intelligence/policy.py` | `IntelligencePolicy(settings, mode, fallback, engine)` — shadow/active; **`_record_decision()` calls `narrate(payload)` and stores `payload["narration"]`**; `snapshot()` returns mode/available/decision/error/updated_at with narration; `economy_snapshot()`. |
| `clashroyale_noob_bot/intelligence/economy.py` | `BattleEconomy`, `ElixirModel.from_game_data()`, `OpponentRead(elapsed, elixir_low/high, waste, deck, confidence, elixir_exact, uncertainty_elixir, last_event_lag_ms, …)`, `OpponentBelief.elixir_exact(elapsed)`, `PlanCommitment`. Exact ledger: start 6, cap 10, 2.8s/elixir (0–120s), 1.4s (120–240s), 0.93s (240–300s). |
| `clashroyale_noob_bot/intelligence/simulator.py` | `run_simulation(scenario, catalog)` — deterministic battle simulation; `Scenario`, `Side`, `SpawnRequest`, `SpellCast`, `TowerSetup`, `SimulationResult`. |
| `clashroyale_noob_bot/intelligence/tactics.py` | `assess_tactics()`, `TacticalAssessment`, `EnemyThreat`, `TacticalSettings`, defensive/tactical placements, spell clusters, pushes. |
| `clashroyale_noob_bot/intelligence/arena.py` | `WIDTH`, `HEIGHT`, `TOWER_CENTRES`, `TOWER_SIDES`, `ENEMY_HALF_BOTTOM`, `all_tiles()`, `tile_centre()`, `candidate_placements()`, `default_arena()`, `PlacementCandidate`, `Point`. |
| `clashroyale_noob_bot/intelligence/catalog.py` | `Catalog`, `CardInfo`, `default_catalog()`, `CatalogError` — card/unit knowledge, field coverage, provenance sources, balance overrides. |
| `clashroyale_noob_bot/intelligence/mechanics.py` | `distance_between()` and shared physics helpers. |
| `clashroyale_noob_bot/intelligence/validation.py` | `scenario_view()`, `scenario_from_dict()`, `ScenarioError`. |
| `clashroyale_noob_bot/intelligence/calibration.py` | Calibration profiles (teach-mode support). |
| `clashroyale_noob_bot/intelligence/scenarios.py` | Built-in simulation scenarios. |
| `clashroyale_noob_bot/intelligence/arena.py` | Arena geometry (see above). |
| `clashroyale_noob_bot/web/index.html` | **REWRITTEN (Phase 2+3).** Header: logo, name, GitHub/docs, status pill, **mode pill** (`mode-pill`), **VLM pill** (`vlm-pill`), pause button, Start/Stop button, **mode-switch group** (Observe / Start Battling / Teach Mode). Left: `#view` scene card (`#scene-screen`, `#shot`). Right column: `#my-deck-card` (8 slots + `#deck-copy` + `#deck-copy-note`), `#opp-deck-card` (fills as confirmed + `#opp-deck-count`), `#elixir-card` (`#elixir-mine` spent/wasted, `#elixir-opp` exact ± note). `#intelligence`: `#nar-headline`, `#nar-details`, `#nar-meta`, `#nar-feed`; `<details id="advanced">` with catalog/decision/economy/simulate panels. `#settings-card` (no deck fieldset). `#logs` at very bottom. |
| `clashroyale_noob_bot/web/style.css` | **REWRITTEN.** Grid: `view side` / `intel intel` / `settings settings` / `logs logs`; mobile 1-col. Variables `--elixir`, `--ally`, `--enemy`. `.shot img { aspect-ratio: 368 / 652; }` (test-enforced). `.deck-grid` 4-col slots (filled/unknown). `.elixir-grid` two boxes (mine/opp, uncertain state). `.narration`, `.nar-feed`, `.advanced`, `.vlm-pill`/`.mode-pill` dot colors. |
| `clashroyale_noob_bot/web/app.js` | **REWRITTEN.** `api()`, `stream()` WS reconnect; `showStatus()`/`showMode()`/`updateModeButtons()` (Observe/Battle/Teach); `showVlmHealth()` + `refreshVlmHealth()` (`GET /api/vision/health`, polled 30s + on open); `copyDeck()` (`POST /api/deck/copy`); `renderDeckSlots()`/`drawOpponentDeck()` (8 confirmed slots); `updateElixirUI()` (mine spent/wasted; opp exact ± uncertainty); `renderNarration()` (headline + details feed + lastNarrationKey dedupe); `renderIntelligenceDecision()` (incl. `chosen_macro_plan`, `opponent_responses` risk lines); `refreshIntelligence()`/`refreshEconomy()`; logs filter/clear; no inline event handlers (test-enforced). |

### Data Flow & Logic Architecture

1. **Per frame:** `ScreenCapture` continuously pulls JPEG frames → `Bot.compute_state()` reads latest from shared `FrameSource` → `StateReader` detects screen, elixir, towers, units, spells → `Bot.step(state)` → `_handle_game_step()`:
   - Each `State` carries `capture_seq` and `capture_ts` from the source frame, so detections are never shown as newer than the image they came from.
   - `teach`: calls `on_teach_frame(state)`, returns (never taps).
   - `observe` with built-in policy: never plays card; external `POST /api/play` still served.
   - `battle`: `policy.choose(state)` → `IntelligencePolicy` (shadow/active) → `StrategyEngine.evaluate()` → `DecisionRecord` → narrated → play checked & made (or fallback to ScoringPolicy).
2. **Economy ledger:** `BattleEconomy` tracks own elixir/spent/wasted/cycle and `OpponentRead` (exact elixir from observed plays + regen rules; `uncertainty_elixir` for unexplained events; `elixir_exact == elixir_high` when exact).
3. **Opponent-response pricing:** `StrategyEngine.evaluate` prices top N raw-positive candidates via `predict_opponent_responses()` (bounded by opponent elixir upper bound + deck/cycle belief), subtracts weighted threat as `opponent_response_risk`; recorded in `DecisionRecord.opponent_responses` + explanation. Two-card/macro plans reuse adjusted first-card records (not re-priced).
4. **API:** controller exposes snapshots → `operations()` routes → FastAPI `/api` → dashboard polls `/intelligence/decision` (2.5s), `/intelligence/economy` (1s), `/vision/health` (30s), WS `/states`/`/events`/`/frames`/`/video`.
5. **Copy Deck:** user opens Clash Royale deck screen → `POST /api/deck/copy` → `controller.copy_deck()` → `VlmClient` (if available) → `DeckScreenReader(vlm=…)` → `DeckReadResult` → `update_config({bot: {deck}})`. CV always falls back.
6. **VLM:** mode-gated (`off` default); never in the real-time loop; credentials in env or untracked `config.secret.yaml`; `/api/config` never returns key; `/api/vision/health` returns masked key hint only.

### Verified & Working Features (do not rebuild/break)

- All Phase 1: bot modes (observe/battle/teach gating), Copy Deck reader (CV + optional VLM), exact elixir ledger + `OpponentRead`/snapshot fields, spell events + `State.events`/`SpellCast`, `StateReader` hook + battle reset, `OpponentDeck.saw_card()`, open-set `CardDetector`, swarm decode (`SWARM_UNITS`, merge radius/offset conf).
- All Phase 2: `DecisionRecord.chosen_score` macro-plan fix; opponent-response pricing wired into `StrategyEngine.evaluate` (bounded top-N, `opponent_response_risk` term, payload, explanation, limitations); `StrategySettings.response_risk_weight` (0–1) + `response_max_candidates`; `OpponentResponseSettings.from_dict`/`to_dict` + live defaults; `intelligence/narrator.py` (plain-English from numbers only); dashboard rewrite (header mode/VLM pills, Start Battling/Teach/Observe, My Deck + Copy Deck, Opponent Deck, exact elixir panels, Intelligence headline/feed, Advanced math panels, Logs bottom, deck removed from Settings); narration surfaced via `IntelligencePolicy._record_decision()`.
- All Phase 3: `vision/` package (config, client with retries/backoff, merge with TTL/confidence); `controller.copy_deck()` injects `VlmClient`; `GET /api/vision/health` (no key returned); dashboard VLM pill polled via `/api/vision/health`; VLM defaults `off`, never calls model unless opted in.
- **833 tests pass** (`pytest -q`), ruff clean on all touched files, `node --check` passes, `test_web_ui.py` config/data-key sync intact (config sections exactly `{bot,adb,visuals,ingame,intelligence}`).

### Known Limitations / Open Questions (from plan, still valid)

- NVIDIA image requests return HTTP 503 content-safety screening even for blank images → VLM image features cannot be verified server-side; CV path is self-sufficient (acceptable, VLM off critical path).
- No emulator/device attached locally; cannot reproduce live gameplay; need user-provided battle screenshots/recordings (especially deck screen + spell/swarm VFX) to calibrate detectors.
- Unanswered: should "Start Battling" also auto-tap Battle in lobby?; `nvidia/nemotron-3.5-super-vl-120b-a12b` "High" variant not visible in model list (confirm intended model).
- Pre-existing ruff errors out of scope: `game/card_reference.py:48`, `game/combat.py:211`, `bot/policy.py:64`, `tools/build_card_knowledge.py`; `tests/test_bot_lifecycle.py::test_paused_bot_does_not_step` timing-flaky in full runs.
- Teach-mode recorder not yet implemented (see Phase 4 in PART 2 next step).
- Opponent-response integration uses live defaults (horizon=8/3/1) while class defaults (20/6/4) kept intact for offline reports.

---

## PART 2: TODAY'S WORK & EXACT HANDOFF STATE

### Built & Changed Today (Phase 6 — Continuous Live Video Streaming, commit `ae0e4bc`)

**Phase 6 commit `ae0e4bc`:**
- `clashroyale_noob_bot/capture/__init__.py` — **REWRITTEN**: `ScreenCapture` dedicated daemon thread continuously pulling JPEG frames from device JPEG server, bounded latest-frame buffer (size=1), auto-reconnect, monotonically increasing sequence numbers, `server_received` timestamp, ADB forward cleanup on stop. `Frame` dataclass with `status` field (valid image=length>0, NO_NEW_IMAGE=0, DISPLAY_OFF=-1).
- `clashroyale_noob_bot/capture/frame_source.py` — **REWRITTEN**: `FrameSource` singleton wrapping `ScreenCapture`; `subscribe()`/`unsubscribe()` fan out frames to consumers on the capture thread. Single canonical instance shared by `frame_source()` module helper and `FrameSource.instance()` classmethod.
- `clashroyale_noob_bot/bot/bot.py`: `compute_state()` reads from shared `frame_source` instead of `emulator.take_screenshot()` per frame. `State` and `Observation` carry `capture_seq` and `capture_ts`. Inference FPS and duration tracked.
- `clashroyale_noob_bot/bot/controller.py`: Creates `ScreenCapture` in `_run()`, passes `frame_source=` directly to `Bot` constructor (Emulator receives same source during init). Exposes `screen_capture`, `capture_fps`, `inference_fps`, `last_inference_duration` properties. Fixed `remove_config_listener` idempotency.
- `clashroyale_noob_bot/emulator.py`: `__init__` accepts optional `screen_capture`; `take_screenshot()` reads from shared capture instead of opening second device connection.
- `clashroyale_noob_bot/api/app.py`: New WS `/api/video` endpoint — binary stream per frame (JSON header + JPEG). Uses `server_received_ts` (epoch seconds, browser-compatible) not `mono_ts`. Raw video; `/frames` still serves annotated frames.
- `clashroyale_noob_bot/game/state.py`: `State` gained `capture_seq` and `capture_ts` fields.
- **Bug fixes:** (1) Frame seq now assigned by `_next_seq()` in `ScreenCapture._run()`, not hardcoded 0. (2) BotController passes `frame_source` to Bot constructor directly; no post-construction reassignment. (3) `Frame` has `status` field; `_run()` checks `status > 0`/`== 0`/`== -1` correctly. (4) `FrameSource._dispatch()` → `_publish_with_listeners()` called by capture publish path. (5) Timestamps use `server_received_ts` (epoch seconds) for browser-compatible latency. (6) Frame ID propagated into `State.capture_seq`/`capture_ts` and `Observation.capture_seq`/`capture_ts`. (7) `/api/video` = raw live video; `/frames` = annotated frames (both preserved). (8) `stop()` closes socket, removes ADB forward, resets `_started`; repeated start/stop safe.

**Verification:** Full suite **864 passed** (833 original + 31 new regression tests). Ruff clean. `node --check` pass.

### New Test Files
- `tests/test_capture_sequence.py` — Frame sequence numbers, valid JPEG, NO_NEW_IMAGE, DISPLAY_OFF, server_received timestamp, capture thread shutdown, restart, FrameSource subscribers, get_latest, singleton unification, capture FPS.
- `tests/test_frame_id_propagation.py` — Observation carries capture_seq/capture_ts, stale frame not shown as current, slow inference without stale backlog.
- `tests/test_video_websocket.py` — WebSocket transmits multiple frames, no-capture error, capture/inference FPS metrics, no mono_ts header.
- `tests/test_shared_connection.py` — One shared capture, ADB forward cleanup on stop, reconnection recreates forward, subscriber not blocked by slow callback, dashboard video reconnect.
- `tests/test_mode_compatibility.py` — Observe/battle/teach compatibility, ADB tap/swipe preserved, take_screenshot uses shared capture.



### Built & Changed Today (Phases 2 + 3, all committed)

**Phase 2 commit `b1257af`:**
- `clashroyale_noob_bot/intelligence/strategy.py`:
  - `DecisionRecord.chosen_score` now returns `chosen_macro_plan.score` when a macro plan drove the choice (fixes logged "-5.00" score bug).
  - Wired `predict_opponent_responses` into `StrategyEngine.evaluate`: bounded top-N raw-positive candidates (default 2) priced against worst affordable opponent reply; weighted threat subtracted as `opponent_response_risk`; `terms`, `explanation`, `DecisionRecord.opponent_responses` payload, and limitations recorded; two-card/macro plans reuse adjusted first-card records without re-pricing.
  - `StrategySettings` gained `response_risk_weight` (0–1) and `response_max_candidates` knobs with validation; `opponent_response: OpponentResponseSettings` field with `_live_response_settings()` default (horizon=8, max_responses=3, max_placements_per_card=1); `from_dict` merges live defaults with provided mapping.
- `clashroyale_noob_bot/intelligence/opponent_response.py`: added `from_dict()`/`to_dict()`; imported `Mapping` under TYPE_CHECKING.
- `clashroyale_noob_bot/intelligence/policy.py`: `_record_decision()` now calls `narrate(payload)` and stores `payload["narration"]`; imports `narrate`, `BattleEconomy`, `PlanCommitment`.
- `clashroyale_noob_bot/intelligence/narrator.py` — **NEW**: `narrate()` / `plain_sentences()` plain-English from `DecisionRecord` numbers only (held-elixir, exact/estimated opp elixir, defense reason, opp-reply risk, endgame).
- `clashroyale_noob_bot/web/index.html` — **REWRITTEN**: header status + mode pill + VLM pill + Start Battling/Teach/Observe mode-switch; left scene window; right column My Deck (8 slots + Copy Deck) + Opponent Deck (fills as confirmed) + exact elixir panels; Intelligence headline + details feed; Advanced math panel; Logs bottom; deck removed from Settings.
- `clashroyale_noob_bot/web/style.css` — **REWRITTEN**: 3-col grid (mobile 1-col), deck/elixir/narration/advanced/logs styling, `aspect-ratio: 368 / 652`, pill dot colors.
- `clashroyale_noob_bot/web/app.js` — **REWRITTEN**: `showVlmHealth()`/`refreshVlmHealth()` (`GET /api/vision/health`), `copyDeck()` (`POST /api/deck/copy`), mode buttons, `drawOpponentDeck()` 8 confirmed slots, `updateElixirUI()`, `renderNarration()` dedupe feed, `renderIntelligenceDecision()` macro+risk lines, `refreshIntelligence()`/`refreshEconomy()` intervals.
- `tests/test_intelligence_narrator.py` — **NEW** (6 tests).
- `tests/test_intelligence_opponent_response.py` + `tests/test_intelligence_strategy.py` — added risk-lowering + macro-chosen_score tests.

**Phase 3 commit `0bc20a5`:**
- `clashroyale_noob_bot/vision/__init__.py`, `vision/config.py`, `vision/client.py`, `vision/merge.py` — **NEW** VLM package (config from env + untracked secret, client w/ retries/backoff + scene_reader + cached health, merge w/ TTL/confidence; mode off default).
- `clashroyale_noob_bot/bot/controller.py`: `copy_deck()` now builds `VlmClient` and injects `DeckScreenReader(vlm=lambda …)` when `vlm.available()`; CV fallback otherwise.
- `clashroyale_noob_bot/api/operations.py`: added `Operation(vision_health, "GET", "/vision/health", read_only=True)` + `vision_health()` returning `VlmClient().health()` (no key).
- `clashroyale_noob_bot/web/index.html`: added `#vlm-pill` after mode pill.
- `clashroyale_noob_bot/web/style.css`: `.vlm-pill`/`.vlm-dot` styles (healthy/configured colors).
- `clashroyale_noob_bot/web/app.js`: `vlmHealth` state, `showVlmHealth()`, `refreshVlmHealth()` (called on events open + polled 30s).
- `tests/test_vision_client.py` — **NEW** (8 tests: defaults off, key masked, no-key unavailable, scene_reader never raises when off, env reads).

**Verification:** Full suite `833 passed`; ruff clean; `node --check` pass; `test_web_ui.py` 9 passed.

**Phase 6 commit `ae0e4bc`:**
- `clashroyale_noob_bot/capture/__init__.py` — **NEW**: `ScreenCapture` dedicated daemon thread continuously pulling JPEG frames from device JPEG server (adb forward `tcp:0` → `localabstract:jpeg_server`), bounded latest-frame buffer (size=1), auto-reconnect on disconnect, `latest()`/`get_latest()`; `Frame` dataclass (image, captured, seq, width, height, display_width, display_height).
- `clashroyale_noob_bot/capture/frame_source.py` — **NEW**: `FrameSource` singleton wrapping `ScreenCapture`; `start()`/`stop()`/`get_latest()`/`subscribe(callback)`/`unsubscribe()`. Module-level `frame_source()` / `start_frame_source()` / `stop_frame_source()` / `latest_frame()` helpers. One shared JPEG server connection for dashboard + bot perception.
- `clashroyale_noob_bot/bot/bot.py`: `compute_state()` reads from `frame_source.get_latest()` instead of `emulator.take_screenshot()` per frame; `Emulator` kept for ADB taps only. Constructor accepts `frame_source=None`.
- `clashroyale_noob_bot/bot/controller.py`: creates `ScreenCapture` in `_run()`, shares it with `Emulator` (via `screen_capture=`) and `Bot` (via `frame_source=`); exposes `screen_capture` property for API.
- `clashroyale_noob_bot/emulator.py`: `__init__` accepts optional `screen_capture`; `take_screenshot()` reads from shared capture instead of opening second device connection. Class attrs `COMMAND_TIMEOUT`, `FRAME_TIMEOUT`, `FIRST_FRAME_TIMEOUT`, `SCREEN_OFF_RETRY_DELAY`, `JPEG_RETRY_DELAY`.
- `clashroyale_noob_bot/api/app.py`: new WS `/api/video` endpoint — binary stream per frame: [2-byte header len][JSON header {seq, capture_ts, mono_ts, width, height, jpeg_len}][JPEG bytes], reading from `controller.screen_capture`.
- `clashroyale_noob_bot/web/app.js`: SCENE panel replaced `/frames` polling with `/api/video` WebSocket; shows connection status dot, FPS, and latency; `showVideoStatus()`, `syncVideo()`, `clearShot()`.
- `clashroyale_noob_bot/web/index.html`: added `.video-status` indicator (dot + text) in shot panel.
- `clashroyale_noob_bot/web/style.css`: `.video-status`, `.video-dot.connected/disconnected` styles.
- Fix: `BotController.remove_config_listener()` made idempotent (was raising `ValueError` on double-remove).

**Verification:** Full suite `833 passed`; ruff clean; `node --check` pass; `test_web_ui.py` 9 passed.

### Mid-Switch Audit Findings

**No half-written, duplicated, or broken code found.** Every modified file was read top to bottom:

- `strategy.py`: imports, `chosen_score` property (lines 1145–1150), response-pricing block (lines 3766–3883), `opponent_responses=response_summary` (line 4283) — all present, consistent, tests pass.
- `opponent_response.py`: complete `from_dict`/`to_dict`, full `predict_opponent_responses` — no truncation.
- `policy.py`: `narrate` imported (line 31), `_record_decision` calls it (line 117) — complete.
- `narrator.py`: complete `narrate()`/`plain_sentences()` — no truncation.
- `controller.py`: `copy_deck()` complete — imports `VlmClient`, checks `vlm.available()`, builds reader with/without VLM, reads screenshot, updates config, returns result — no truncation.
- `operations.py`: `vision_health` operation + function complete (lines 584–599).
- `client.py`/`config.py`/`merge.py`: complete, no half-written blocks.
- `app.js`/`index.html`/`style.css`: VLM pill, mode buttons, Copy Deck, elixir panels, narration feed all wired; `node --check` passes; web UI tests pass.
- Git status is clean (no uncommitted changes); last commit `ae0e4bc` (Phase 6) is HEAD.

**One minor note:** `vision/client.py` `health()` calls `self.scene_reader(b"")` as a real probe when mode != off and configured — this may hit the NVIDIA content-screening 503 (known limitation, cached 60s, never raises, falls back gracefully). This is intentional and documented.

### Exact Next Step (Updated Plan: Phase 4 — Perception Intelligence)

Based on the friend's review, **Phase 4 is now Perception Intelligence (fix the eyes before teaching the brain)**, not Teach Mode recorder. Teach Mode moves to Phase 5.

**Immediate first action (before any code):**

Test current bot in **Observe Mode** on a real match — check 5 things:
1. Card recognition — all 4 hand cards correct every frame?
2. Unit recognition — every troop on both sides detected?
3. Position tracking — positions follow actual movement?
4. Elixir tracking — consistent with spending + regeneration?
5. Tower health — changes correctly after attacks?

**Don't judge by wins. Judge by eyes only.**

---

**Phase 4: Perception Intelligence (6 Modules)**

| Module | Goal |
|--------|------|
| **1. Observation Validation** | Test cards, elixir, units, towers, timer, spells against manually verified recordings |
| **2. Continuous Tracking** | Track each troop's identity, position, movement, health, disappearance across frames |
| **3. Knowledge & Confidence** | Separate observed vs. estimated vs. predicted; never pretend a guess is a fact |
| **4. Game Mechanics Verification** | Validate spell effects, movement, attack timing, range, abilities against real gameplay |
| **5. Live Understanding Dashboard** | Show what bot sees, believes, can't determine, and confidence levels |
| **6. Replay Accuracy Testing** | Frame-by-frame replay vs. manually labeled ground truth |

**Module 1 deliverables (start here):**
- Test scripts to measure card/unit/elixir/tower/timer accuracy against labeled frames
- Dashboard panel showing per-detector accuracy metrics
- Automated comparison tool: bot output vs. human-labeled ground truth

**Then wire:**
- API endpoints for validation results
- Dashboard "Perception" tab showing confidence per field
- Config to enable/disable validation mode

---

**Future Phase 5: Three-System Learning Architecture (After Perception Is Solid)**

| System | Role |
|--------|------|
| **1. Human Demonstration Recorder** | Records your plays (state, card, tile, time, context) — no judgment |
| **2. Decision Evaluation & Replay** | Replays your moves in simulator, compares vs. bot alternatives, keeps only good ones |
| **3. Strategy Improvement** | Uses verified examples to adjust weights, learn patterns, improve macro planning |

---

**Do not** rebuild Phases 1–3 (all verified, 833 tests passing). Do not add `vision` to `config.Config` sections (test-enforced exact set `{bot,adb,visuals,ingame,intelligence}`). Keep VLM off the critical path; teach mode must never tap.

**Test command:** `.venv\Scripts\python.exe -m pytest -q` (full suite) after each change; lint with `.venv\Scripts\ruff.exe check`; JS with `node --check web/app.js`.

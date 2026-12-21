"use strict";

const $ = (id) => document.getElementById(id);
const WS_BASE = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api`;
const DECK_SIZE = 8;
const MAX_LOG_LINES = 2000;
const STATUS_TEXT = {
  stopped: "Stopped", running: "Running", paused: "Paused",
  stopping: "Stopping…", offline: "Disconnected",
};

let status = "offline";
let config = null;

$("logo")?.addEventListener("error", (e) => e.currentTarget.remove());
$("settings").addEventListener("submit", (e) => e.preventDefault());

// ---- Helpers ----------------------------------------------------------

function pretty(name) {
  return name ? name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()) : "?";
}

let toastTimer;
function toast(message, isError = false) {
  const el = $("toast");
  el.textContent = message;
  el.classList.toggle("error", isError);
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), isError ? 5000 : 2500);
}

async function api(method, path, body) {
  const response = await fetch(`/api${path}`, {
    method,
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    let message = data?.message ?? data?.detail ?? response.statusText;
    if (typeof message !== "string") message = JSON.stringify(message);
    throw new Error(message);
  }
  return data;
}

/** A WebSocket that reconnects, with backoff, until the page closes or the
 *  returned function is called. */
function stream(path, { binary = false, onMessage, onOpen, onClose }) {
  let delay = 500;
  let ws = null;
  let retry = null;
  let stopped = false;
  const connect = () => {
    ws = new WebSocket(WS_BASE + path);
    if (binary) ws.binaryType = "blob";
    ws.onopen = () => { delay = 500; onOpen?.(); };
    ws.onmessage = (event) => {
      if (binary) {
        onMessage(event.data);
        return;
      }
      try {
        onMessage(JSON.parse(event.data));
      } catch {
        // Ignore malformed JSON frames rather than breaking the socket.
      }
    };
    ws.onerror = () => ws?.close();
    ws.onclose = () => {
      if (stopped) return;
      onClose?.();
      retry = setTimeout(connect, delay);
      delay = Math.min(delay * 2, 5000);
    };
  };
  connect();
  return () => {
    stopped = true;
    clearTimeout(retry);
    ws?.close();
  };
}

// ---- Status and controls ------------------------------------------------

function showStatus(next) {
  status = next;
  const pill = $("status");
  pill.dataset.status = next;
  $("status-text").textContent = STATUS_TEXT[next] ?? next;

  const active = next === "running" || next === "paused";
  const startStop = $("startstop");
  startStop.disabled = next === "stopping" || next === "offline";
  startStop.textContent = next === "stopping" ? "Stopping…" : active ? "Stop" : "Start";
  startStop.classList.toggle("primary", !active);
  startStop.classList.toggle("danger", active);

  const pause = $("pause");
  pause.hidden = !active;
  pause.firstChild.textContent = next === "paused" ? "Resume " : "Pause ";

  $("banner").classList.toggle("show", next === "offline");
  showSettingsNote();
  if (!active) {
    drawOpponentDeck(null);
  }
  syncFrames();
}

async function control(action) {
  try {
    showStatus((await api("POST", `/${action}`)).status);
  } catch (e) {
    toast(e.message, true);
  }
}

$("startstop").onclick = () => {
  if (status === "running" || status === "paused") control("stop");
  else if (status === "stopped") control("start");
};
function togglePause() {
  if (status === "running") control("pause");
  else if (status === "paused") control("resume");
}
$("pause").onclick = togglePause;

document.addEventListener("keydown", (e) => {
  if (e.key.toLowerCase() !== "p" || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.closest("input, select, textarea")) return;
  e.preventDefault();
  togglePause();
});

// ---- Settings -----------------------------------------------------------

const fields = [...document.querySelectorAll("[data-key]")].filter(
  (el) => el.dataset.key !== "bot.deck"
);
const deckBox = $("deck");
let allCards = [];

function getPath(obj, key) {
  return key.split(".").reduce((o, k) => o?.[k], obj);
}

function valueOf(el) {
  if (el.type === "checkbox") return el.checked;
  if (el.type === "number") return Math.round(parseFloat(el.value) * 100) / 100;
  return el.value;
}

function buildDeckSelects(cards) {
  deckBox.replaceChildren();
  for (let i = 0; i < DECK_SIZE; i++) {
    const select = document.createElement("select");
    select.setAttribute("aria-label", `Deck card ${i + 1}`);
    for (const name of cards) {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = pretty(name);
      select.append(opt);
    }
    select.addEventListener("change", () => pushDeckSlot(i, select.value));
    deckBox.append(select);
  }
}

function showDeck(deck) {
  if (!Array.isArray(deck)) return;
  if (deckBox.childElementCount !== DECK_SIZE) {
    buildDeckSelects(allCards.length ? allCards : deck);
  }
  for (let i = 0; i < DECK_SIZE; i++) {
    const select = deckBox.children[i];
    if (select && deck[i] !== undefined) select.value = deck[i];
  }
}

async function pushDeckSlot(index, chosen) {
  if (!config?.bot?.deck) return;
  const next = [...config.bot.deck];
  if (next[index] === chosen) return;
  const existing = next.indexOf(chosen);
  if (existing !== -1) next[existing] = next[index];
  next[index] = chosen;
  try {
    showConfig(await api("PATCH", "/config", { bot: { deck: next } }));
  } catch (e) {
    toast(e.message, true);
    try {
      showConfig(await api("GET", "/config"));
    } catch {
      // Server unreachable; keep current UI state until reconnect.
    }
  }
}

async function copyDeckFromHand() {
  const note = $("deck-copy-note");
  try {
    const state = await api("GET", "/state");
    const battle = state?.battle;
    if (!battle) {
      note.textContent = "No battle state yet – start a battle first.";
      note.classList.add("error");
      return;
    }
    const cards = [];
    if (battle.next_card) cards.push(battle.next_card);
    for (const slot of battle.hand ?? []) {
      if (slot.card) cards.push(slot.card);
    }
    // Deduplicate while preserving order.
    const seen = new Set();
    const unique = [];
    for (const c of cards) {
      if (!seen.has(c)) {
        seen.add(c);
        unique.push(c);
      }
    }
    if (unique.length === 0) {
      note.textContent = "No cards visible in hand yet.";
      note.classList.add("error");
      return;
    }
    const deck = [...config.bot.deck];
    let filled = 0;
    for (let i = 0; i < DECK_SIZE && filled < unique.length; i++) {
      deck[i] = unique[filled];
      const select = deckBox.children[i];
      if (select) select.value = unique[filled];
      filled++;
    }
    note.textContent = `Copied ${filled} card(s) from current hand.`;
    note.classList.remove("error");
    await api("PATCH", "/config", { bot: { deck } });
  } catch (e) {
    note.textContent = `Copy failed: ${e.message}`;
    note.classList.add("error");
  }
}

$("deck-copy")?.addEventListener("click", () => {
  void copyDeckFromHand();
});

function showConfig(next) {
  config = next;
  for (const el of fields) {
    // Leave the field being typed in alone.
    if (el === document.activeElement && el.type !== "checkbox") continue;
    const value = getPath(config, el.dataset.key);
    if (el.type === "checkbox") el.checked = Boolean(value);
    else el.value = value;
  }
  showDeck(config?.bot?.deck);
  showShotMessage();
}

function showSettingsNote() {
  const note = $("settings-note");
  const active = status === "running" || status === "paused";
  note.classList.toggle("warn", active);
  note.textContent = active
    ? "The running bot keeps its settings, apart from the log level. Stop and start it to use the rest."
    : "Changes apply straight away, and last until the bot is closed unless saved.";
}

function changeFor(key, value) {
  const parts = key.split(".");
  const root = {};
  let target = root;
  for (let i = 0; i < parts.length - 1; i++) {
    target[parts[i]] = {};
    target = target[parts[i]];
  }
  target[parts[parts.length - 1]] = value;
  return root;
}

async function pushSetting(el) {
  const value = valueOf(el);
  if (Number.isNaN(value)) { showConfig(config); return; }
  if (value === getPath(config, el.dataset.key)) return;
  try {
    showConfig(await api("PATCH", "/config", changeFor(el.dataset.key, value)));
  } catch (e) {
    toast(e.message, true);
    // Back to the value still in use.
    if (document.activeElement === el) el.blur();
    try {
      showConfig(await api("GET", "/config"));
    } catch {
      // Server unreachable; keep current UI state until reconnect.
    }
  }
}

for (const el of fields) {
  el.addEventListener("change", () => pushSetting(el));
  if (el.type === "text") {
    el.addEventListener("keydown", (e) => { if (e.key === "Enter") el.blur(); });
  }
}

$("save").onclick = async () => {
  try {
    await api("POST", "/config/save");
    toast("Saved to config.yaml");
  } catch (e) {
    toast(e.message, true);
  }
};

// ---- Opponent's deck -----------------------------------------------------

const SPELLS_NOTE = "Worked out from the units they put down, so spells never show up.";

/** Their cards seen so far this battle, in the order they were seen, then
 *  a "?" for each card not seen yet. */
function drawOpponentDeck(battle) {
  $("opp-deck").hidden = !battle;
  if (!battle) return;
  const known = battle.opponent_cards;
  const items = known.map((name) => {
    const li = el("li", "", pretty(name));
    li.title = pretty(name);
    return li;
  });
  for (let i = known.length; i < DECK_SIZE; i++) {
    const li = el("li", "unknown", "?");
    li.title = `Not seen yet. ${SPELLS_NOTE}`;
    items.push(li);
  }
  $("opp-deck-cards").replaceChildren(...items);
  const count = $("opp-deck-count");
  count.textContent = `${known.length} of ${DECK_SIZE} seen`;
  count.title = SPELLS_NOTE;
}

// ---- Battle ---------------------------------------------------------------

const SCREENS = {
  lobby: "In the lobby.",
  end_of_game: "The battle is over.",
  unknown: "On a screen the bot doesn't recognise.",
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// States come every frame; draw at most once per animation frame.
let latestState = null;
let drawQueued = false;
stream("/states", {
  onMessage(state) {
    latestState = state;
    if (drawQueued) return;
    drawQueued = true;
    requestAnimationFrame(() => {
      drawQueued = false;
      if (status !== "running" && status !== "paused") return;
      drawOpponentDeck(latestState?.battle);
      if (!$("shot").classList.contains("live")) showShotMessage();
    });
  },
});

// ---- Screenshot ------------------------------------------------------
// The emulator's screen with the bot's detections drawn on it, from
// /api/frames. The bot only encodes frames while someone subscribes, so the
// socket is open only while the bot is running.

let stopFrames = null;
let shotUrl = null;
let pendingUrl = null;
let lastShotAt = 0;

function clearShot() {
  $("shot").classList.remove("live");
  $("shot-img").removeAttribute("src");
  if (pendingUrl) URL.revokeObjectURL(pendingUrl);
  pendingUrl = null;
  if (shotUrl) URL.revokeObjectURL(shotUrl);
  shotUrl = null;
}

/** Open the frame socket while it's wanted, close it otherwise. */
function syncFrames() {
  const want = status === "running" || status === "paused";
  if (want && !stopFrames) {
    stopFrames = stream("/frames", {
      binary: true,
      onMessage(blob) {
        const url = URL.createObjectURL(blob);
        const img = $("shot-img");
        if (pendingUrl) URL.revokeObjectURL(pendingUrl);
        pendingUrl = url;
        img.onload = () => {
          if (pendingUrl === url) pendingUrl = null;
          if (shotUrl && shotUrl !== url) URL.revokeObjectURL(shotUrl);
          shotUrl = url;
        };
        img.onerror = () => {
          if (pendingUrl === url) pendingUrl = null;
          URL.revokeObjectURL(url);
        };
        img.src = url;
        lastShotAt = Date.now();
        $("shot").classList.add("live");
      },
    });
  } else if (!want && stopFrames) {
    stopFrames();
    stopFrames = null;
  }
  if (!want) clearShot();
  showShotMessage();
}

function showShotMessage() {
  const active = status === "running" || status === "paused";
  const annotating = Boolean(config?.visuals?.show_images);
  let message;
  if (!active) message = "Start the bot to see what it sees.";
  else if (!annotating) message = "Annotated frames are off.";
  else if (latestState && !latestState.battle) message = SCREENS[latestState.screen] ?? latestState.screen;
  else message = "Waiting for the first frame… Screenshots show during battles. If none come, restart the bot: it only reads this setting when it starts.";
  $("shot-msg").textContent = message;
  $("shot-enable").hidden = !active || annotating;
}

$("shot-enable").onclick = async () => {
  try {
    showConfig(await api("PATCH", "/config", { visuals: { show_images: true } }));
    toast("Annotated frames on. Stop and start the bot to see them.");
  } catch (e) {
    toast(e.message, true);
  }
};

// Out of battle the last screenshot goes stale; show why instead.
setInterval(() => {
  if (!$("shot").classList.contains("live")) return;
  if (Date.now() - lastShotAt > 3000 && latestState && !latestState.battle) {
    clearShot();
    showShotMessage();
  }
}, 1000);

// ---- Logs -----------------------------------------------------------------

const logBox = $("log");
const filterBox = $("log-filter");

function matchesFilter(line, query = filterBox.value.trim().toLowerCase()) {
  return !query || line.textContent.toLowerCase().includes(query);
}

function appendLog(event) {
  const atBottom = logBox.scrollHeight - logBox.scrollTop - logBox.clientHeight < 30;
  const line = el("div", event.level);
  const time = new Date(event.time).toLocaleTimeString([], { hour12: false });
  line.append(el("span", "t", time), " ",
              el("span", "l", event.level.padEnd(8)), " ",
              el("span", "s", event.source), " ",
              el("span", "m", event.message));
  line.classList.toggle("hidden", !matchesFilter(line));
  logBox.append(line);
  while (logBox.childElementCount > MAX_LOG_LINES) logBox.firstElementChild.remove();
  if (atBottom) logBox.scrollTop = logBox.scrollHeight;
}

let filterTimer;
filterBox.addEventListener("input", () => {
  clearTimeout(filterTimer);
  filterTimer = setTimeout(() => {
    const query = filterBox.value.trim().toLowerCase();
    for (const line of logBox.children) {
      line.classList.toggle("hidden", !matchesFilter(line, query));
    }
  }, 100);
});
$("log-clear").onclick = () => logBox.replaceChildren();

// ---- Intelligence -------------------------------------------------------

const INTEL_MODE_TEXT = {
  off: "Off — the original built-in scoring policy plays.",
  shadow: "Shadow — calculations run and are recorded; the built-in scoring policy still plays.",
  active: "Active — the calculated choice plays, with a checked fallback to the built-in policy.",
};

const DEFAULT_SCENARIO = {
  enemies: [{
    card: "archers",
    unit: "archer",
    tile: [8, 22],
    count: 1,
    already_deployed: true,
  }],
  towers: [
    { name: "left_enemy_princess", level: 11 },
    { name: "right_enemy_princess", level: 11 },
  ],
  duration: 4.0,
  dt: 0.1,
};

function catalogRows(data) {
  const statuses = Object.entries(data.knowledge_status ?? {})
    .map(([name, count]) => `${name}: ${count}`)
    .join(", ") || "none";
  const gaps = Object.keys(data.missing_primary_fields ?? {});
  const coverage = data.field_coverage ?? {};
  const unknownFieldCount = (fields) =>
    Object.values(fields ?? {}).reduce(
      (total, entry) => total + (entry.unknown ?? 0), 0);
  return [
    ["Cards loaded", data.cards],
    ["Units loaded", data.units],
    ["Reference cards", data.reference_cards],
    ["Reference-only cards", (data.reference_only_cards ?? []).length],
    ["Knowledge records", data.knowledge_records],
    ["Knowledge field statuses", statuses],
    ["Balance overrides", data.balance_override_count ?? 0],
    ["Missing primary fields", `${gaps.length} (${gaps.slice(0, 6).join(", ")}${gaps.length > 6 ? ", …" : ""})`],
    ["Unknown unit/spell fields", `${unknownFieldCount(coverage.unit_fields)} / ${unknownFieldCount(coverage.spell_fields)}`],
    ["Unmodelled spells", Object.keys(data.unmodelled_spell_effects ?? {}).length],
    ["Unmodelled card effects", Object.keys(data.unmodelled_card_effects ?? {}).length],
  ];
}

function renderIntelligenceCatalog(data) {
  const summary = $("intel-catalog-summary");
  const rows = catalogRows(data).map(([key, value]) => {
    const row = el("div", "kv-row");
    row.append(el("span", "k", String(key)), el("span", "v", String(value)));
    return row;
  });
  summary.replaceChildren(...rows);
  $("intel-catalog-sources").textContent = JSON.stringify({
    provenance_sources: data.provenance_sources,
    knowledge_sources: data.knowledge_sources,
    knowledge_coverage: data.knowledge_coverage,
    reference_only_cards: data.reference_only_cards,
    missing_primary_fields: data.missing_primary_fields,
    not_applicable_primary_fields: data.not_applicable_primary_fields,
    field_coverage: data.field_coverage,
    field_gap_policy: data.field_gap_policy,
    unknown_value_guard: data.unknown_value_guard,
    balance_override_examples: data.balance_override_examples,
    unmodelled_spell_effects: data.unmodelled_spell_effects,
    unmodelled_card_effects: data.unmodelled_card_effects,
  }, null, 2);
}

function renderIntelligenceDecision(snapshot) {
  const mode = snapshot?.mode ?? "off";
  $("intel-decision-mode").textContent = INTEL_MODE_TEXT[mode] ?? `Mode: ${mode}`;
  $("intel-decision-error").textContent = snapshot?.error
    ? `Last evaluation error: ${snapshot.error}` : "";
  const chosenEl = $("intel-decision-chosen");
  const candidatesEl = $("intel-decision-candidates");
  const explanationEl = $("intel-decision-explanation");
  if (!snapshot?.available || !snapshot.decision) {
    chosenEl.textContent = "No decision yet. Run the bot with bot.policy builtin and intelligence.mode shadow or active.";
    candidatesEl.replaceChildren();
    explanationEl.replaceChildren();
    return;
  }
  const decision = snapshot.decision;
  const chosen = decision.chosen;
  const chosenPlan = decision.chosen_plan;
  if (chosenPlan) {
    const first = chosenPlan.first;
    const followUp = chosenPlan.follow_up;
    chosenEl.textContent = `Plan ${chosenPlan.label} — playing ${pretty(first.card_key)} at (${first.tile_x}, ${first.tile_y}) — plan score ${Number(chosenPlan.score).toFixed(2)}, total cost ${chosenPlan.total_cost}`;
    chosenEl.title = [
      ...(chosen?.explanation ?? []),
      ...(chosenPlan.explanation ?? []),
      `Follow-up: ${pretty(followUp.card_key)} at (${followUp.tile_x}, ${followUp.tile_y}) after ${Number(followUp.delay).toFixed(2)}s`,
    ].join("\n");
  } else if (chosen) {
    chosenEl.textContent = `${pretty(chosen.card_key)} at (${chosen.tile_x}, ${chosen.tile_y}) — score ${Number(chosen.score).toFixed(2)}, cost ${chosen.cost}`;
    chosenEl.title = (chosen.explanation ?? []).join("\n");
  } else {
    chosenEl.textContent = "Do nothing — no candidate beat the baseline";
  }
  const candidates = Array.isArray(decision.candidates) ? decision.candidates : [];
  candidatesEl.replaceChildren(...candidates.slice(0, 12).map((candidate) => {
    const delta = candidate.delta_vs_do_nothing ?? {};
    const reason = candidate.placement_reason ? ` [${candidate.placement_reason}]` : "";
    const text = `${candidate.label}${reason} — score ${Number(candidate.score).toFixed(2)}, cost ${candidate.cost}, enemy tower ${Number(delta.enemy_tower_damage ?? 0).toFixed(0)}, enemy units ${Number(delta.enemy_unit_damage ?? 0).toFixed(0)}`;
    const item = el("li", candidate.score > 0 ? "positive" : "negative", text);
    item.title = (candidate.explanation ?? []).join("\n");
    return item;
  }));
  const lines = [...(decision.explanation ?? [])];
  const tactics = decision.tactics ?? {};
  if (tactics.situation) {
    const threats = Array.isArray(tactics.threats) ? tactics.threats.length : 0;
    const pushes = Array.isArray(tactics.pushes) ? tactics.pushes.length : 0;
    const clusters = Array.isArray(tactics.spell_clusters) ? tactics.spell_clusters.length : 0;
    lines.push(`Tactical assessment: ${tactics.situation} — ${threats} resolved threat(s), ${pushes} push(es), ${clusters} spell cluster(s).`);
  }
  const defense = decision.defense ?? {};
  if (defense.enabled) {
    lines.push(
      `Defense-first gate: ${defense.action} — ${defense.reason ?? ""} (lookahead ${Number(defense.horizon ?? 0).toFixed(1)}s, threshold ${Number(defense.effective_threshold_damage_per_elixir ?? 0).toFixed(0)} HP/elixir).`
    );
    if (defense.urgent && Array.isArray(defense.urgent_reasons)) {
      lines.push(`Urgent reasons: ${defense.urgent_reasons.join(", ")}.`);
    }
    if (defense.best) {
      const b = defense.best;
      lines.push(
        `Best defense: ${pretty(b.card_key)} at (${b.tile_x}, ${b.tile_y}) — prevents ${Number(b.prevented_damage ?? 0).toFixed(0)} tower HP (${Number(b.prevented_per_elixir ?? 0).toFixed(1)} HP/elixir, net ${Number(b.net_hp_value ?? 0).toFixed(0)}) for ${b.cost} elixir.`
      );
    }
    if (defense.accepted_damage != null) {
      lines.push(
        `Chip: ${Number(defense.accepted_damage).toFixed(0)} HP accepted; baseline ${Number(defense.baseline_ally_tower_damage ?? 0).toFixed(0)} HP over ${Number(defense.horizon ?? 0).toFixed(1)}s (${defense.evaluated_candidates} placements tested).`
      );
    }
  }
  const opponent = decision.opponent ?? {};
  if (opponent.enabled) {
    lines.push(
      `Opponent belief: available ${opponent.available === true}, confidence ${Number(opponent.confidence ?? 0).toFixed(2)} ${opponent.confidence_meets_threshold === true ? "(meets threshold)" : "(below threshold)"}.`
    );
    if (opponent.support_urgency === true) {
      lines.push("Opponent support urgency: threats treated as urgent (opponent can afford support elixir).");
    }
    if (opponent.risk_factor != null) {
      lines.push(
        `Offensive commitment risk factor: ${Number(opponent.risk_factor).toFixed(2)} (max discount ${Number((opponent.commitment_risk ?? 0) * 100).toFixed(0)}%).`
      );
    }
  }
  const endgame = decision.endgame ?? {};
  if (endgame.enabled) {
    const endgameEl = $("intel-decision-endgame");
    const phase = endgame.in_overtime === true ? "overtime" : `${Number(endgame.time_left ?? 0).toFixed(0)}s left`;
    endgameEl.replaceChildren(
      el("li", "", `Endgame: ${phase} (${endgame.elixir_phase ?? "—"}), our tower HP ${Number(endgame.tower_hp_lead).toFixed(0)} HP (${Number(endgame.tower_hp_lead_fraction * 100).toFixed(0)}% of a princess tower), ${endgame.behind === true ? "behind" : endgame.ahead === true ? "ahead" : "level"}.`),
      el("li", "", `Tower-damage terms scaled by ${Number(endgame.damage_multiplier ?? 1).toFixed(2)}, defense threshold scaled by ${Number(endgame.defense_factor ?? 1).toFixed(2)}.`),
    );
  } else {
    $("intel-decision-endgame").replaceChildren();
  }
  const sacrifice = decision.sacrifice ?? {};
  if (sacrifice.enabled) {
    const sacrificeEl = $("intel-decision-sacrifice");
    if (sacrifice.considered === true) {
      const cp = sacrifice.counter_play ?? {};
      sacrificeEl.replaceChildren(
        el("li", "", `Tower sacrifice considered: letting ${sacrifice.tower ?? "—"} die (${Number(sacrifice.hp_sacrificed ?? 0).toFixed(0)} HP), keeping ${Number(sacrifice.elixir_kept ?? 0).toFixed(0)} elixir.`),
        el("li", "", `Counter-play ${cp.label ?? "—"} — enemy tower damage ${Number(cp.enemy_tower_damage ?? 0).toFixed(0)}, king trade ${sacrifice.enemy_king_destroyed === true}, ally tower HP saved elsewhere ${Number(sacrifice.ally_tower_saved_elsewhere ?? 0).toFixed(0)}.`),
        el("li", "", `Sacrifice ${sacrifice.accepted === true ? "accepted" : "rejected"}: ${sacrifice.reason ?? ""}`),
      );
    } else {
      sacrificeEl.replaceChildren(
        el("li", "", `Tower sacrifice: ${sacrifice.reason ?? "not considered."}`),
      );
    }
  } else {
    $("intel-decision-sacrifice").replaceChildren();
  }
  const elixirInfo = decision.elixir_record ?? {};
  if (elixirInfo.enabled) {
    const cons = elixirInfo.conserving === true ? " (conserving)" : "";
    lines.push(
      `Elixir: ${elixirInfo.current_elixir}; play score threshold ${Number(elixirInfo.effective_threshold).toFixed(2)}${cons} (base ${Number(elixirInfo.min_score_threshold).toFixed(2)}).`
    );
  }
  const plans = Array.isArray(decision.plans) ? decision.plans : [];
  if (plans.length) {
    const best = plans[0];
    lines.push(`Best simulated two-card plan: ${best.label} — score ${Number(best.score).toFixed(2)}, total cost ${best.total_cost}, follow-up after ${Number(best.follow_up?.delay ?? 0).toFixed(2)}s.`);
  }
  for (const assumption of decision.assumptions ?? []) {
    if (!lines.includes(assumption)) lines.push(`Assumption: ${assumption}`);
  }
  for (const limitation of decision.limitations ?? []) {
    lines.push(`Limitation: ${limitation}`);
  }
  explanationEl.replaceChildren(...lines.map((line) => el("li", "", String(line))));
}

function renderIntelligenceEconomy(economy) {
  const modeEl = $("intel-economy-mode");
  const summaryEl = $("intel-economy-summary");
  const playsEl = $("intel-economy-plays");
  const cycleEl = $("intel-economy-cycle");
  const opponentEl = $("intel-economy-opponent");
  const commitmentEl = $("intel-economy-commitment");
  const assumptionsEl = $("intel-economy-assumptions");
  const limitationsEl = $("intel-economy-limitations");

  if (!economy) {
    modeEl.textContent = "No economy data yet.";
    summaryEl.replaceChildren();
    playsEl.replaceChildren();
    cycleEl.replaceChildren();
    opponentEl.replaceChildren();
    commitmentEl.replaceChildren();
    assumptionsEl.replaceChildren();
    limitationsEl.replaceChildren();
    return;
  }

  const inBattle = economy.in_battle === true;
  modeEl.textContent = inBattle
    ? `Battle economy (battle ${economy.battle_id ?? 0})`
    : "Not in battle — economy tracker idle.";

  const own = economy.own ?? {};
  summaryEl.replaceChildren(
    el("li", "", `Own elixir: ${own.elixir ?? "—"}`),
    el("li", "", `Screen elixir: ${own.screen_elixir ?? "—"}`),
    el("li", "", `Model elixir: ${own.model_elixir ?? "—"}`),
    el("li", "", `Spent: ${Number(own.spent ?? 0).toFixed(1)}`),
    el("li", "", `Regenerated: ${Number(own.regenerated ?? 0).toFixed(1)}`),
    el("li", "", `Wasted: ${Number(own.wasted ?? 0).toFixed(1)}`),
    el("li", "", `Timer known: ${economy.timer_known === true}`),
    el("li", "", `Elapsed: ${economy.elapsed ?? "—"}s`)
  );

  const plays = Array.isArray(own.plays) ? own.plays : [];
  playsEl.replaceChildren(
    el("li", "", `Own plays (${plays.length}):`),
    ...plays.map((p) =>
      el(
        "li",
        "",
        `${p.source ?? "?"}: ${p.card ?? "?"} at hand ${p.hand_index ?? "?"}, cost ${p.cost}, elapsed ${p.elapsed ?? "—"}`
      )
    )
  );

  const cycle = own.cycle ?? {};
  const unknown = Array.isArray(cycle.unknown_slots) ? cycle.unknown_slots : [];
  cycleEl.replaceChildren(
    el("li", "", `Cycle queue known: ${cycle.known === true}`),
    el("li", "", `Hand: ${Array.isArray(cycle.hand) ? cycle.hand.join(", ") : "—"}`),
    el("li", "", `Next: ${cycle.next ?? "—"}`),
    el("li", "", `Rest: ${Array.isArray(cycle.rest) ? cycle.rest.join(", ") : "—"}`),
    el("li", "", `Unknown slots: ${unknown.length}`)
  );

  const opponent = economy.opponent ?? {};
  opponentEl.replaceChildren(
    el("li", "", `Opponent deck known: ${opponent.deck_known_count ?? 0} of ${opponent.deck_complete === true ? "complete" : "incomplete"}`),
    el("li", "", `Cards seen: ${Array.isArray(opponent.cards_seen) ? opponent.cards_seen.join(", ") : "—"}`),
    el("li", "", `Elixir: [${opponent.elixir_low ?? "—"}, ${opponent.elixir_high ?? "—"}]`),
    el("li", "", `Waste: [${opponent.waste_low ?? "—"}, ${opponent.waste_high ?? "—"}]`),
    el("li", "", `Unseen budget: ${Number(opponent.unseen_cost_budget ?? 0).toFixed(1)}`),
    el("li", "", `Timing uncertainty: ${Number(opponent.timing_uncertainty ?? 0).toFixed(1)}s`),
    el("li", "", `Plays observed: ${Array.isArray(opponent.plays) ? opponent.plays.length : 0}`)
  );

  const commitment = economy.commitment;
  if (commitment) {
    commitmentEl.replaceChildren(
      el("li", "", `Commitment: ${commitment.label ?? "—"}`),
      el("li", "", `First: ${commitment.first_card ?? "?"} cost ${commitment.first_cost ?? "—"}`),
      el("li", "", `Follow-up: ${commitment.follow_up_card ?? "—"} cost ${commitment.follow_up_cost ?? "—"}`),
      el("li", "", `Tile: ${JSON.stringify(commitment.follow_up_tile ?? null)}`),
      el("li", "", `Due: ${commitment.due_elapsed ?? "—"}s, reserve ${commitment.reserve ?? "—"}`),
      el("li", "", `Emergency override: ${commitment.emergency_override === true}`)
    );
  } else {
    commitmentEl.replaceChildren(el("li", "", "No active commitment."));
  }

  assumptionsEl.replaceChildren(
    ...(Array.isArray(economy.assumptions) ? economy.assumptions : []).map(
      (a) => el("li", "", `Assumption: ${a}`)
    )
  );
  limitationsEl.replaceChildren(
    ...(Array.isArray(economy.limitations) ? economy.limitations : []).map(
      (l) => el("li", "", `Limitation: ${l}`)
    )
  );
}

async function refreshIntelligence() {
  try {
    const [catalog, decision, economy] = await Promise.all([
      api("GET", "/intelligence/catalog"),
      api("GET", "/intelligence/decision"),
      api("GET", "/intelligence/economy"),
    ]);
    renderIntelligenceCatalog(catalog);
    renderIntelligenceDecision(decision);
    renderIntelligenceEconomy(economy);
  } catch (e) {
    $("intel-decision-error").textContent = e.message;
    $("intel-economy-mode").textContent = `Economy unavailable: ${e.message}`;
  }
}

$("intel-refresh").onclick = refreshIntelligence;
$("intel-simulate").onclick = async () => {
  let scenario;
  try {
    scenario = JSON.parse($("intel-scenario").value);
  } catch (e) {
    toast(`Scenario JSON: ${e.message}`, true);
    return;
  }
  const elixir = Number($("intel-elixir").value);
  const elixirSpent = Number.isFinite(elixir) && elixir >= 0 ? elixir : 0;
  $("intel-sim-result").textContent = "Simulating…";
  try {
    const result = await api("POST", "/intelligence/simulate", {
      scenario,
      elixir_spent: elixirSpent,
    });
    $("intel-sim-result").textContent = JSON.stringify(result, null, 2);
  } catch (e) {
    $("intel-sim-result").textContent = `Simulation failed: ${e.message}`;
    toast(e.message, true);
  }
};

$("intel-scenario").value = JSON.stringify(DEFAULT_SCENARIO, null, 2);
refreshIntelligence();
setInterval(() => {
  if (status === "running" || status === "paused") refreshIntelligence();
}, 3000);

// ---- Events: status, config and logs --------------------------------------

stream("/events", {
  async onOpen() {
    try {
      const [cfg, meta] = await Promise.all([
        api("GET", "/config"),
        api("GET", "/meta"),
      ]);
      if (Array.isArray(meta?.cards)) {
        const nextCards = meta.cards.map((c) => c.name);
        const changed =
          nextCards.length !== allCards.length ||
          nextCards.some((name, i) => name !== allCards[i]);
        if (changed || deckBox.childElementCount !== DECK_SIZE) {
          allCards = nextCards;
          buildDeckSelects(allCards);
        }
      }
      showConfig(cfg);
      refreshIntelligence();
    } catch (e) {
      toast(e.message, true);
    }
  },
  onMessage(event) {
    if (event.type === "status") showStatus(event.status);
    else if (event.type === "config") showConfig(event.config);
    else if (event.type === "log") appendLog(event);
  },
  onClose() { showStatus("offline"); },
});

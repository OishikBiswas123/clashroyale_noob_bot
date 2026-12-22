"use strict";

const $ = (id) => document.getElementById(id);
const WS_BASE = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api`;
const DECK_SIZE = 8;
const MAX_LOG_LINES = 2000;
const STATUS_TEXT = {
  stopped: "Stopped", running: "Running", paused: "Paused",
  stopping: "Stopping…", offline: "Disconnected",
};
const MODE_TEXT = {
  observe: "Observe", battle: "Battling", teach: "Teach",
};

let status = "offline";
let mode = "observe";
let vlmHealth = null;
let config = null;
let latestState = null;
let latestEconomy = null;
let lastNarrationKey = "";
let cardList = []; // All cards from /api/meta, for deck slot dropdown

$("logo")?.addEventListener("error", (e) => e.currentTarget.remove());
$("settings").addEventListener("submit", (e) => e.preventDefault());

// ---- Helpers ----------------------------------------------------------

function pretty(name) {
  return name ? name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()) : "?";
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

let toastTimer;
function toast(message, isError = false) {
  const box = $("toast");
  box.textContent = message;
  box.classList.toggle("error", isError);
  box.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => box.classList.remove("show"), isError ? 5000 : 2500);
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

// ---- Status, mode and controls -------------------------------------------

function isActive() {
  return status === "running" || status === "paused";
}

function showStatus(next) {
  status = next;
  const pill = $("status");
  pill.dataset.status = next;
  $("status-text").textContent = STATUS_TEXT[next] ?? next;

  const active = isActive();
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
  updateModeButtons();
  if (!active) {
    drawOpponentDeck([]);
    clearShot();
  }
  syncVideo();
}

function showMode(next) {
  if (next?.mode) mode = next.mode;
  if (next?.status) showStatus(next.status);
  updateModeButtons();
}

function updateModeButtons() {
  const active = isActive();
  $("mode-pill").dataset.mode = mode;
  $("mode-text").textContent = MODE_TEXT[mode] ?? mode;
  for (const name of ["observe", "battle", "teach"]) {
    const button = $(`mode-${name}`);
    if (!button) continue;
    button.disabled = !active;
    button.classList.toggle("active", mode === name);
    button.setAttribute("aria-pressed", String(mode === name));
  }
  $("deck-copy").disabled = !active || $("deck-copy").dataset.busy === "1";
}

function showVlmHealth(health) {
  vlmHealth = health;
  const pill = $("vlm-pill");
  const text = $("vlm-text");
  if (!health) {
    pill.hidden = true;
    return;
  }
  pill.hidden = false;
  const configured = Boolean(health.configured);
  const healthy = Boolean(health.healthy);
  pill.dataset.configured = configured ? "true" : "false";
  pill.dataset.healthy = healthy ? "true" : "false";
  let label;
  if (health.mode === "off") label = "Vision: off";
  else if (!configured) label = "Vision: no API key";
  else if (healthy) label = `Vision: ${pretty(health.model)}`;
  else label = `Vision: unreachable (${(health.last_error || "unknown").slice(0, 40)})`;
  text.textContent = label;
}

async function refreshVlmHealth() {
  try {
    showVlmHealth(await api("GET", "/vision/health"));
  } catch {
    // Transient; the next poll retries.
  }
}

async function refreshMode() {
  try {
    showMode(await api("GET", "/mode"));
  } catch {
    // Status stream will report the offline state.
  }
}

async function control(action) {
  try {
    const result = await api("POST", `/${action}`);
    if (result?.status) showStatus(result.status);
    if (result?.mode) showMode(result);
    if (action === "start") await refreshMode();
    if (action === "stop") await refreshMode();
  } catch (e) {
    toast(e.message, true);
  }
}

$("startstop").onclick = () => {
  if (isActive()) control("stop");
  else if (status === "stopped") control("start");
};
$("mode-observe").onclick = () => control("observe");
$("mode-battle").onclick = () => control("battle");
$("mode-teach").onclick = () => control("teach");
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

function getPath(obj, key) {
  return key.split(".").reduce((o, k) => o?.[k], obj);
}

function valueOf(node) {
  if (node.type === "checkbox") return node.checked;
  if (node.type === "number") return Math.round(parseFloat(node.value) * 100) / 100;
  return node.value;
}

function showSettingsNote() {
  const note = $("settings-note");
  const active = isActive();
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

async function pushSetting(node) {
  const value = valueOf(node);
  if (Number.isNaN(value)) { showConfig(config); return; }
  if (value === getPath(config, node.dataset.key)) return;
  try {
    showConfig(await api("PATCH", "/config", changeFor(node.dataset.key, value)));
  } catch (e) {
    toast(e.message, true);
    // Back to the value still in use.
    if (document.activeElement === node) node.blur();
    try {
      showConfig(await api("GET", "/config"));
    } catch {
      // Server unreachable; keep current UI state until reconnect.
    }
  }
}

for (const node of fields) {
  node.addEventListener("change", () => pushSetting(node));
  if (node.type === "text") {
    node.addEventListener("keydown", (e) => { if (e.key === "Enter") node.blur(); });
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

// ---- Decks ---------------------------------------------------------------

function renderDeckSlots(container, cards, tag = "div", editable = false) {
  const known = Array.isArray(cards) ? cards : [];
  const evoFlags = Array.isArray(config?.bot?.deck_evo)
    ? config.bot.deck_evo
    : new Array(DECK_SIZE).fill(false);
  const slot1Champion = config?.bot?.deck_champion === true;
  const slot2Type = config?.bot?.deck_slot3_type ?? "normal";
  const nodes = [];
  for (let i = 0; i < DECK_SIZE; i++) {
    const name = known[i];
    const filled = Boolean(name);
    const cls = "deck-slot " + (filled ? "filled" : "unknown");
    const cardInfo = cardList.find(c => c.name === name);
    const isChampion = cardInfo && cardInfo.is_champion;
    const abilityCost = cardInfo ? cardInfo.ability_elixir_cost : 0;
    const isEvo = evoFlags[i] === true;
    if (editable) {
      const wrapper = el("div", "deck-slot-selector");
      const input = el("input");
      input.type = "text";
      input.value = name ? pretty(name) : "";
      input.placeholder = filled ? "" : "pick a card…";
      input.title = filled ? pretty(name) : "Select a card";
      input.dataset.slot = i;
      input.className = "deck-slot-input";
      input.spellcheck = false;
      input.autocomplete = "off";

      const arrow = el("div", "deck-slot-arrow");
      const dropdown = el("div", "deck-slot-dropdown");
      dropdown.dataset.slot = i;

      // Show dropdown on focus/click.
      input.addEventListener("click", (e) => {
        e.stopPropagation();
        openDeckDropdown(i, input.value);
      });
      input.addEventListener("focus", (e) => {
        e.stopPropagation();
        openDeckDropdown(i, input.value);
      });
      // Filter as you type.
      input.addEventListener("input", (e) => {
        openDeckDropdown(i, input.value);
      });
      input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          const first = dropdown.querySelector(".deck-slot-option");
          if (first) selectDeckCard(i, first.dataset.card);
        } else if (e.key === "Escape") {
          closeAllDropdowns();
        }
      });
      // Save on blur (but let dropdown clicks fire first).
      input.addEventListener("blur", () => {
        setTimeout(() => { closeAllDropdowns(); saveDeckSlot(i, input.value); }, 150);
      });

      // Slot 1 (index 0): Evo on/off toggle only. Champions can't go here.
      if (i === 0) {
        if (isChampion) {
          // Champion in slot 1 is invalid — show locked badge.
          const lockBadge = el("span", "deck-lock-badge");
          lockBadge.textContent = "Locked";
          lockBadge.title = "Champion cards can only go in slots 2 and 3";
          wrapper.append(input, arrow, dropdown, lockBadge);
        } else {
          const evoBtn = el("button", "deck-evo-toggle " + (isEvo ? "active" : ""));
          evoBtn.title = isEvo ? "Evo: on — click to turn off" : "Evo: off — click to turn on";
          evoBtn.textContent = "Evo";
          evoBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            const now = !isEvo;
            evoBtn.classList.toggle("active", now);
            evoBtn.title = now ? "Evo: on — click to turn off" : "Evo: off — click to turn on";
            saveDeckEvo(0, now);
          });
          wrapper.append(input, arrow, dropdown, evoBtn);
        }
      }
      // Slot 2 (index 1): Champion locked ON if champion card, else hero toggle.
      else if (i === 1) {
        if (isChampion) {
          // Champion locked on — can't toggle off.
          const champLocked = el("button", "deck-champ-toggle active");
          champLocked.title = "Champion locked on — champion abilities always active";
          champLocked.textContent = "Champion (locked)";
          wrapper.append(input, arrow, dropdown, champLocked);
        } else {
          const champBtn = el("button", "deck-champ-toggle " + (slot1Champion ? "active" : ""));
          champBtn.title = slot1Champion ? "Champion: on — click to turn off" : "Champion: off — click to turn on";
          champBtn.textContent = "Champion";
          champBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            const now = !slot1Champion;
            champBtn.classList.toggle("active", now);
            champBtn.title = now ? "Champion: on — click to turn off" : "Champion: off — click to turn on";
            saveDeckChampion(now);
          });
          wrapper.append(input, arrow, dropdown, champBtn);
        }
      }
      // Slot 3 (index 2): Dropdown Normal / Evo / Champion. Champion locks to "champion".
      else if (i === 2) {
        const typeSelect = el("select", "deck-slot3-type");
        typeSelect.title = "Slot 3: normal / evo / champion";
        const normalOpt = el("option", "", "Normal");
        normalOpt.value = "normal";
        const evoOpt = el("option", "", "Evo");
        evoOpt.value = "evo";
        const champOpt = el("option", "", "Champion");
        champOpt.value = "champion";
        // If champion card, force "champion" and disable select.
        if (isChampion) {
          champOpt.selected = true;
          typeSelect.disabled = true;
          typeSelect.title = "Champion locked — abilities always active";
        } else if (slot2Type) {
          const opt = typeSelect.querySelector('option[value="' + slot2Type + '"]');
          if (opt) opt.selected = true;
        }
        [normalOpt, evoOpt, champOpt].forEach(o => typeSelect.appendChild(o));
        if (!isChampion) {
          typeSelect.addEventListener("change", (ev) => {
            ev.stopPropagation();
            saveDeckSlot3Type(typeSelect.value);
          });
        }
        wrapper.append(input, arrow, dropdown, typeSelect);
      }
      // Slots 4-8 (indices 3-7): no toggles at all.
      else {
        wrapper.append(input, arrow, dropdown);
      }
      nodes.push(wrapper);
    } else {
      const slot = el(tag, cls, name ? pretty(name) : "?");
      slot.title = name ? pretty(name) : "Not confirmed yet";
      if (isChampion) {
        const badge = el("span", "deck-champ-badge");
        badge.textContent = "C+" + abilityCost;
        badge.title = "Champion — ability costs " + abilityCost + " elixir";
        slot.appendChild(badge);
      }
      nodes.push(slot);
    }
  }
  container.replaceChildren(...nodes);
}

function closeAllDropdowns() {
  for (const d of document.querySelectorAll(".deck-slot-dropdown")) {
    d.classList.remove("open");
  }
}

// Close dropdowns when clicking anywhere else.
document.addEventListener("click", (e) => {
  if (!e.target.closest(".deck-slot-selector")) closeAllDropdowns();
});

function openDeckDropdown(slot, currentText) {
  const dropdown = document.querySelector(`.deck-slot-dropdown[data-slot="${slot}"]`);
  if (!dropdown) return;
  const query = currentText.toLowerCase().trim();
  dropdown.replaceChildren();

  if (!cardList.length) {
    const empty = el("div", "deck-slot-empty");
    empty.textContent = "Loading card list…";
    dropdown.append(empty);
    dropdown.classList.add("open");
    return;
  }

  const filtered = cardList.filter(c => c.name.toLowerCase().includes(query));

  if (!filtered.length) {
    const none = el("div", "deck-slot-noresults");
    none.textContent = "No cards match.";
    dropdown.append(none);
    dropdown.classList.add("open");
    return;
  }

  for (const card of filtered) {
    const option = el("div", "deck-slot-option");
    option.dataset.card = card.name;
    option.textContent = pretty(card.name);
    const cost = el("span", "cost", card.cost != null ? String(card.cost) : "?");
    option.append(cost);
    // Highlight if this slot already has this card.
    if (card.name === (config?.bot?.deck?.[slot] ?? "")) {
      option.classList.add("selected");
    }
    option.addEventListener("click", (ev) => {
      ev.stopPropagation();
      selectDeckCard(slot, card.name);
    });
    dropdown.append(option);
  }
  dropdown.classList.add("open");
}

function selectDeckCard(slot, cardName) {
  const input = document.querySelector(`.deck-slot-input[data-slot="${slot}"]`);
  if (input) input.value = pretty(cardName);
  closeAllDropdowns();
  saveDeckSlot(slot, cardName);
}

/** Persist the in-memory config to config.yaml on disk so it survives restart. */
async function saveConfigToDisk() {
  await api("POST", "/config/save");
}

async function saveDeckSlot(slot, value) {
  const note = $("deck-edit-note");
  const trimmed = value.trim();
  try {
    // Read current deck, replace one slot, send the whole deck back.
    const current = await api("GET", "/config");
    const deck = Array.isArray(current.bot?.deck) ? [...current.bot.deck] : [];
    // Normalize: if the value matches a known card name (pretty or raw), use it.
    let normalized = "";
    if (trimmed) {
      const match = cardList.find(c => pretty(c.name).toLowerCase() === trimmed.toLowerCase()
                                || c.name.toLowerCase() === trimmed.toLowerCase()
                                || c.name.toLowerCase().replace(/ /g, "_") === trimmed.toLowerCase());
      if (match) {
        normalized = match.name;
      } else {
        // Fallback: normalize as before.
        normalized = trimmed.toLowerCase().replace(/[^a-z0-9]/g, "_");
      }
    }
    deck[slot] = normalized;
    // Champion cards can only go in slots 2 and 3 (indices 1 and 2).
    if (normalized && cardList) {
      const match = cardList.find(c => c.name === normalized);
      if (match && match.is_champion && slot !== 1 && slot !== 2) {
        note.classList.add("error");
        note.textContent = "Champion cards can only go in slots 2 and 3.";
        showConfig(await api("GET", "/config"));
        return;
      }
    }
    await api("PATCH", "/config", { bot: { deck } });
    await saveConfigToDisk();
    note.classList.remove("error");
    note.textContent = `Slot ${slot + 1} updated and saved.`;
    setTimeout(() => { note.textContent = ""; }, 2000);
    // Refresh to show validated value.
    showConfig(await api("GET", "/config"));
  } catch (e) {
    note.classList.add("error");
    note.textContent = e.message;
    // Re-render to revert the input.
    showConfig(await api("GET", "/config"));
  }
}

async function saveDeckEvo(slot, isEvo) {
  const note = $("deck-edit-note");
  try {
    const current = await api("GET", "/config");
    const evo = Array.isArray(current.bot?.deck_evo)
      ? [...current.bot.deck_evo]
      : new Array(DECK_SIZE).fill(false);
    evo[slot] = isEvo;
    await api("PATCH", "/config", { bot: { deck_evo: evo } });
    await saveConfigToDisk();
    note.classList.remove("error");
    note.textContent = `Slot ${slot + 1} evo: ${isEvo ? "on" : "off"} saved.`;
    setTimeout(() => { note.textContent = ""; }, 2000);
    // Refresh to show validated value.
    showConfig(await api("GET", "/config"));
  } catch (e) {
    note.classList.add("error");
    note.textContent = e.message;
    showConfig(await api("GET", "/config"));
  }
}

async function saveDeckChampion(isChampion) {
  const note = $("deck-edit-note");
  try {
    await api("PATCH", "/config", { bot: { deck_champion: isChampion } });
    await saveConfigToDisk();
    note.classList.remove("error");
    note.textContent = `Slot 2 champion: ${isChampion ? "on" : "off"} saved.`;
    setTimeout(() => { note.textContent = ""; }, 2000);
    showConfig(await api("GET", "/config"));
  } catch (e) {
    note.classList.add("error");
    note.textContent = e.message;
    showConfig(await api("GET", "/config"));
  }
}

async function saveDeckSlot3Type(type) {
  const note = $("deck-edit-note");
  try {
    await api("PATCH", "/config", { bot: { deck_slot3_type: type } });
    await saveConfigToDisk();
    note.classList.remove("error");
    note.textContent = `Slot 3 type: ${type} saved.`;
    setTimeout(() => { note.textContent = ""; }, 2000);
    showConfig(await api("GET", "/config"));
  } catch (e) {
    note.classList.add("error");
    note.textContent = e.message;
    showConfig(await api("GET", "/config"));
  }
}

async function loadCardList() {
  try {
    const meta = await api("GET", "/meta");
    cardList = Array.isArray(meta?.cards) ? meta.cards : [];
    // Re-render deck slots so dropdowns are populated.
    if (config?.bot?.deck) renderMyDeck(config.bot.deck);
  } catch (e) {
    // Non-fatal; dropdowns will show "Loading card list…" until it works.
    console.warn("Could not load card list:", e.message);
  }
}

function renderMyDeck(deck) {
  renderDeckSlots($("deck"), deck, "div", true);
  const known = Array.isArray(deck) ? deck.filter(Boolean) : [];
  $("my-deck-count").textContent = `${known.length} of ${DECK_SIZE}`;
}

function drawOpponentDeck(cards) {
  const seen = [];
  for (const name of Array.isArray(cards) ? cards : []) {
    if (name && !seen.includes(name)) seen.push(name);
  }
  renderDeckSlots($("opp-deck-cards"), seen, "li");
  $("opp-deck-count").textContent = `${seen.length} of ${DECK_SIZE} confirmed`;
}

async function copyDeck() {
  const note = $("deck-copy-note");
  const button = $("deck-copy");
  if (button.dataset.busy === "1") return;
  button.dataset.busy = "1";
  button.disabled = true;
  note.classList.remove("error");
  note.textContent = "Reading the deck screen…";
  try {
    const result = await api("POST", "/deck/copy");
    showConfig(await api("GET", "/config"));
    const confidence = typeof result.confidence === "number"
      ? ` (${Math.round(result.confidence * 100)}% confidence, ${result.source})` : "";
    const recognized = typeof result.recognized === "number"
      ? ` ${result.recognized}/${result.total || DECK_SIZE} recognized` : "";
    note.textContent = `${result.note || "Deck copied."}${recognized}${confidence}`;
    toast("Deck copied into the bot");
  } catch (e) {
    note.textContent = e.message;
    note.classList.add("error");
    toast(e.message, true);
  } finally {
    button.dataset.busy = "";
    updateModeButtons();
  }
}

$("deck-copy").addEventListener("click", () => { void copyDeck(); });
$("deck-save").addEventListener("click", async () => {
  try {
    await saveConfigToDisk();
    const note = $("deck-edit-note");
    note.classList.remove("error");
    note.textContent = "All changes saved to config.yaml.";
    setTimeout(() => { note.textContent = ""; }, 2000);
  } catch (e) {
    const note = $("deck-edit-note");
    note.classList.add("error");
    note.textContent = e.message;
  }
});

function showConfig(next) {
  config = next;
  for (const node of fields) {
    // Leave the field being typed in alone.
    if (node === document.activeElement && node.type !== "checkbox") continue;
    const value = getPath(config, node.dataset.key);
    if (node.type === "checkbox") node.checked = Boolean(value);
    else node.value = value;
  }
  renderMyDeck(config?.bot?.deck);
  showShotMessage();
}

// ---- Elixir --------------------------------------------------------------

function formatElixir(value, fixed = 1) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return fixed === 0 ? String(Math.round(value)) : value.toFixed(fixed);
}

function updateElixirUI() {
  const battle = latestState?.battle;
  const own = latestEconomy?.own ?? {};
  const opp = latestEconomy?.opponent ?? {};
  const mine = battle ? battle.elixir : own.elixir;
  $("elixir-mine").textContent = formatElixir(mine, battle ? 0 : 1);
  $("elixir-spent").textContent = Number(own.spent ?? 0).toFixed(1);
  $("elixir-wasted").textContent = Number(own.wasted ?? 0).toFixed(1);

  const oppBig = $("elixir-opp");
  const oppNote = $("elixir-opp-note");
  const box = oppBig.closest(".elixir-box");
  box.classList.remove("uncertain");
  const exact = opp.elixir_exact;
  const uncertainty = Number(opp.uncertainty_elixir ?? 0);
  if (typeof exact === "number" && Number.isFinite(exact)) {
    oppBig.textContent = exact.toFixed(1);
    if (uncertainty > 0.001) {
      box.classList.add("uncertain");
      oppNote.textContent = `Give or take ${uncertainty.toFixed(2)} from unconfirmed plays.`;
    } else {
      oppNote.textContent = "Exact — every observed play is accounted for.";
    }
  } else if (typeof opp.elixir_high === "number" && Number.isFinite(opp.elixir_high)) {
    box.classList.add("uncertain");
    oppBig.textContent = `≤ ${opp.elixir_high.toFixed(1)}`;
    oppNote.textContent = "Only bounded until a play is read.";
  } else {
    oppBig.textContent = "—";
    oppNote.textContent = "No opponent elixir read yet.";
  }
}

// ---- Battle / scene -------------------------------------------------------

const SCREENS = {
  lobby: "In the lobby.",
  end_of_game: "The battle is over.",
  unknown: "On a screen the bot doesn't recognise.",
};

// States come every frame; draw at most once per animation frame.
let drawQueued = false;
stream("/states", {
  onMessage(state) {
    latestState = state;
    if (drawQueued) return;
    drawQueued = true;
    requestAnimationFrame(() => {
      drawQueued = false;
      const battle = latestState?.battle;
      const label = battle ? "In battle" : (SCREENS[latestState?.screen] ?? latestState?.screen ?? "");
      $("scene-screen").textContent = isActive() ? label : "";
      if (!isActive()) return;
      const known = battle?.opponent_cards ?? latestEconomy?.opponent?.cards_seen ?? [];
      drawOpponentDeck(known);
      updateElixirUI();
      if (!$("shot").classList.contains("live")) showShotMessage();
    });
  },
});

// ---- Screenshot ------------------------------------------------------
// The emulator's screen with the bot's detections drawn on it, from
// /api/video. A continuous WebSocket video stream: one binary message per
// frame, each with a JSON header and JPEG payload. Independent of vision
// inference — the dashboard shows video at capture FPS while the bot
// processes frames at its own rate.

let stopVideo = null;
let videoConnected = false;
let videoFps = 0;
let videoLatency = 0;
let videoFrameCount = 0;
let videoFpsStart = 0;

function clearShot() {
  $("shot").classList.remove("live");
  $("shot-img").removeAttribute("src");
  if (pendingUrl) URL.revokeObjectURL(pendingUrl);
  pendingUrl = null;
  if (shotUrl) URL.revokeObjectURL(shotUrl);
  shotUrl = null;
}

function showVideoStatus(connected) {
  videoConnected = connected;
  const dot = $("video-dot");
  const text = $("video-text");
  if (!dot || !text) return;
  dot.classList.toggle("connected", connected);
  dot.classList.toggle("disconnected", !connected);
  text.textContent = connected
    ? `Video: live (${videoFps} FPS, ~${Math.round(videoLatency)} ms)`
    : "Video: disconnected";
}

function showShotMessage() {
  const active = isActive();
  const annotating = Boolean(config?.visuals?.show_images);
  let message;
  if (!active) message = "Start the bot to see what it sees.";
  else if (!annotating) message = "Annotated frames are off.";
  else if (latestState && !latestState.battle) message = SCREENS[latestState.screen] ?? latestState.screen;
  else message = "Waiting for the first frame… Screenshots show during battles. If none come, restart the bot: it only reads this setting when it starts.";
  $("shot-msg").textContent = message;
  $("shot-enable").hidden = !active || annotating;
}

/** Open the video socket while the bot is active, close it otherwise. */
function syncVideo() {
  const want = isActive();
  if (want && !stopVideo) {
    stopVideo = stream("/video", {
      binary: true,
      onOpen() {
        showVideoStatus(true);
        videoFrameCount = 0;
        videoFpsStart = performance.now();
      },
      onMessage(blob) {
        // Binary frame: [2 bytes: header length][JSON header][JPEG bytes]
        const reader = new FileReader();
        reader.onload = () => {
          const bytes = new Uint8Array(reader.result);
          if (bytes.length < 2) return;
          const headerLen = (bytes[0] << 8) | bytes[1];
          if (bytes.length < 2 + headerLen) return;
          const headerText = new TextDecoder().decode(bytes.slice(2, 2 + headerLen));
          let header;
          try {
            header = JSON.parse(headerText);
          } catch {
            return;
          }
          const jpegBytes = bytes.slice(2 + headerLen);
          const blob = new Blob([jpegBytes], { type: "image/jpeg" });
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
          lastShotAt = performance.now();
          $("shot").classList.add("live");

          // FPS and latency tracking.
          videoFrameCount++;
          const now = performance.now();
          if (now - videoFpsStart >= 1000) {
            videoFps = videoFrameCount;
            videoFrameCount = 0;
            videoFpsStart = now;
          }
          if (header.mono_ts != null) {
            videoLatency = (now - header.mono_ts * 1000);
          }
          showVideoStatus(true);
        };
        reader.readAsArrayBuffer(blob);
      },
      onClose() {
        showVideoStatus(false);
      },
    });
  } else if (!want && stopVideo) {
    stopVideo();
    stopVideo = null;
  }
  if (!want) {
    clearShot();
    showVideoStatus(false);
  }
  showShotMessage();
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

function renderNarration(snapshot) {
  const decision = snapshot?.decision;
  const narration = decision?.narration;
  const headlineEl = $("nar-headline");
  const detailsEl = $("nar-details");
  const metaEl = $("nar-meta");
  if (!snapshot?.available || !decision) {
    headlineEl.textContent = "Waiting for a calculated decision…";
    detailsEl.replaceChildren();
    metaEl.textContent = snapshot?.error ? `Last evaluation error: ${snapshot.error}` : "";
    return;
  }
  let headline;
  let details = [];
  if (narration && typeof narration === "object") {
    headline = String(narration.headline || "Calculated a decision.");
    details = Array.isArray(narration.details) ? narration.details.map(String) : [];
    const caveats = Array.isArray(narration.caveats) ? narration.caveats : [];
    metaEl.textContent = [
      narration.provenance,
      caveats.length ? `Caveats: ${caveats.join(" ")}` : "",
    ].filter(Boolean).join(" ");
  } else {
    headline = decision.chosen ? "Calculated a play." : "I'm holding elixir this frame.";
    metaEl.textContent = "";
  }
  headlineEl.textContent = headline;
  detailsEl.replaceChildren(...details.map((line) => el("li", "", line)));

  const key = [headline, ...details].join("\n");
  if (key === lastNarrationKey) return;
  lastNarrationKey = key;
  const at = snapshot.updated_at ? new Date(snapshot.updated_at * 1000) : new Date();
  const item = el("li", "nar-item");
  const head = el("div", "nar-item-head");
  head.append(el("span", "nar-time", at.toLocaleTimeString([], { hour12: false })), " ", headline);
  item.append(head);
  if (details.length) item.append(el("div", "nar-item-detail", details.join(" ")));
  const feed = $("nar-feed");
  feed.prepend(item);
  while (feed.childElementCount > 40) feed.lastElementChild.remove();
}

function catalogRows(data) {
  const statuses = Object.entries(data.knowledge_status ?? {})
    .map(([name, count]) => `${name}: ${count}`)
    .join(", ") || "none";
  const gaps = Object.keys(data.missing_primary_fields ?? {});
  const coverage = data.field_coverage ?? {};
  const unknownFieldCount = (fieldsObj) =>
    Object.values(fieldsObj ?? {}).reduce(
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
  renderNarration(snapshot);
  const nextMode = snapshot?.mode ?? "off";
  $("intel-decision-mode").textContent = INTEL_MODE_TEXT[nextMode] ?? `Mode: ${nextMode}`;
  $("intel-decision-error").textContent = snapshot?.error
    ? `Last evaluation error: ${snapshot.error}` : "";
  const chosenEl = $("intel-decision-chosen");
  const candidatesEl = $("intel-decision-candidates");
  const explanationEl = $("intel-decision-explanation");
  if (!snapshot?.available || !snapshot.decision) {
    chosenEl.textContent = "No decision yet. Run the bot with bot.policy builtin and intelligence.mode shadow or active.";
    candidatesEl.replaceChildren();
    explanationEl.replaceChildren();
    $("intel-decision-endgame").replaceChildren();
    $("intel-decision-sacrifice").replaceChildren();
    return;
  }
  const decision = snapshot.decision;
  const chosen = decision.chosen;
  const chosenPlan = decision.chosen_plan;
  const chosenMacro = decision.chosen_macro_plan;
  if (chosenMacro) {
    const steps = Array.isArray(chosenMacro.steps) ? chosenMacro.steps : [];
    const first = steps[0] ?? chosen ?? {};
    chosenEl.textContent = `Plan ${chosenMacro.label ?? "macro"} — starting ${pretty(first.card_key)} at (${first.tile_x}, ${first.tile_y}) — plan score ${Number(chosenMacro.score ?? 0).toFixed(2)}, total cost ${chosenMacro.total_cost ?? "?"} (${steps.length} step(s))`;
    chosenEl.title = [
      ...(chosen?.explanation ?? []),
      ...(chosenMacro.explanation ?? []),
    ].join("\n");
  } else if (chosenPlan) {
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
      const best = defense.best;
      lines.push(
        `Best defense: ${pretty(best.card_key)} at (${best.tile_x}, ${best.tile_y}) — prevents ${Number(best.prevented_damage ?? 0).toFixed(0)} tower HP (${Number(best.prevented_per_elixir ?? 0).toFixed(1)} HP/elixir, net ${Number(best.net_hp_value ?? 0).toFixed(0)}) for ${best.cost} elixir.`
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
  const responses = decision.opponent_responses ?? {};
  const responseEntries = Object.entries(responses).filter(
    ([, value]) => value && typeof value === "object" && value.best_response
  );
  if (responseEntries.length) {
    lines.push(
      `Opponent-response risk: ${responseEntries.length} candidate(s) priced against the worst affordable reply (weight ${Number(responses.risk_weight ?? 0).toFixed(2)}).`
    );
  }
  const endgame = decision.endgame ?? {};
  if (endgame.enabled) {
    const endgameEl = $("intel-decision-endgame");
    const phase = endgame.in_overtime === true ? "overtime" : `${Number(endgame.time_left ?? 0).toFixed(0)}s left`;
    endgameEl.replaceChildren(
      el("li", "", `Endgame: ${phase} (${endgame.elixir_phase ?? "—"}), our tower HP ${Number(endgame.ally_total_hp ?? 0).toFixed(0)} HP, their tower HP ${Number(endgame.enemy_total_hp ?? 0).toFixed(0)} HP, ${endgame.behind === true ? "behind" : endgame.ahead === true ? "ahead" : "level"}.`),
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
    el("li", "", `Exact elixir: ${opponent.elixir_exact ?? "—"} (±${Number(opponent.uncertainty_elixir ?? 0).toFixed(2)})`),
    el("li", "", `Elixir bounds: [${opponent.elixir_low ?? "—"}, ${opponent.elixir_high ?? "—"}]`),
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

async function refreshEconomy() {
  try {
    latestEconomy = await api("GET", "/intelligence/economy");
    renderIntelligenceEconomy(latestEconomy);
    updateElixirUI();
    const battle = latestState?.battle;
    if (!battle && isActive() && Array.isArray(latestEconomy?.opponent?.cards_seen)) {
      drawOpponentDeck(latestEconomy.opponent.cards_seen);
    }
  } catch {
    // Transient failure; the next poll tries again.
  }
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
    latestEconomy = economy;
    renderIntelligenceEconomy(economy);
    updateElixirUI();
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
  if (isActive()) refreshIntelligence();
}, 2500);
setInterval(() => {
  if (isActive()) refreshEconomy();
}, 1000);
setInterval(() => {
  refreshVlmHealth();
}, 30000);

// ---- Events: status, config and logs --------------------------------------

stream("/events", {
  async onOpen() {
    try {
      const [cfg, currentMode] = await Promise.all([
        api("GET", "/config"),
        api("GET", "/mode"),
      ]);
      showConfig(cfg);
      showMode(currentMode);
      await refreshVlmHealth();
      await loadCardList();
      refreshIntelligence();
    } catch (e) {
      toast(e.message, true);
    }
  },
  onMessage(event) {
    if (event.type === "status") {
      showStatus(event.status);
      if (event.status === "running" || event.status === "paused") refreshMode();
    } else if (event.type === "config") {
      showConfig(event.config);
    } else if (event.type === "log") {
      appendLog(event);
    }
  },
  onClose() { showStatus("offline"); },
});

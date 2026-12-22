# Intelligence layer

The calculation-driven intelligence layer (`clashroyale_noob_bot/intelligence/`) replaces the old fixed scoring policy with a simulator-first engine: every candidate card placement (and doing nothing) is run through a deterministic tick simulator over a lookahead horizon, and the resulting outcome is scored against doing nothing with explicit, configurable weights. Every decision carries the simulated numbers, its assumptions, and its known modelling gaps so it can be explained from calculations rather than a fixed counter table.

## Modes

`intelligence.mode` in `config.yaml` (default `active`):

* `off` — use the original built-in scoring policy only.
* `shadow` — score every decision with calculations and show it in the dashboard, but keep playing the built-in policy.
* `active` (default) — play the calculated choice. If evaluation fails, or the chosen play is refused by the play checker, fall back to the built-in scoring policy.

## Assumptions and provenance

Defaults assume Level 11 for own cards, opponent cards and towers (`intelligence.own_level`, `opponent_level`, `tower_level`). These are assumptions, reported with every decision, not facts. Card and unit statistics come from the shipped game-data reference (`game/game_data.py`) with level scaling; values that cannot be sourced from the reference files stay marked `unknown` rather than invented (for example `x_bow.first_hit`). Catalog field gaps are reported per card/spell with a `verified`/`secondary_unverified`/`derived`/`unknown` provenance level.

See the Catalog panel in the Web UI for per-card field coverage, missing primary fields, and unmodelled effects.

## Defense-first gate

Checked every frame over a longer defense horizon (`intelligence.defense.horizon`, default 12s) **before** any offensive play is considered:

* Lethal tower damage, a threatened tower at or below `critical_tower_fraction` (25%) HP, tanks and pushes are always defended (urgent).
* Other chip damage is answered only when the best defensive play prevents at least `min_damage_per_elixir` (30) tower HP per elixir spent, and prevented HP exceeds elixir cost valued at `elixir_value_hp` (30) HP per elixir.
* In overtime, or when an allied tower is at or below `low_tower_fraction` (50%) HP, the threshold is multiplied by `urgent_threshold_factor` (0.5), so chip matters more.
* Opponent belief can make a present threat urgent when the opponent's elixir upper bound can still afford a support card (`opponent.support_elixir`, 4).

If no defensive play clears the threshold, chip damage is accepted and elixir is kept, with a reason logged.

## Endgame and tower sacrifice

Endgame begins when the battle timer shows `endgame_start_seconds` (60s) or less left, or whenever the battle is in overtime (`intelligence.endgame.*`):

* Tower-damage terms (finishing an enemy tower and saving one of our own) are scaled by `endgame_damage_multiplier` (1.5×).
* The defense threshold is scaled down when behind on tower HP (`behind_defense_factor`, 0.75) and up when ahead (`ahead_defense_factor`, 1.25).
* Tower sacrifice is never evaluated before `sacrifice_min_elapsed_seconds` (60s) — never in the opening. In endgame, letting a threatened princess tower die is accepted only when the counter-play, bought with the elixir kept by not defending, either secures a king-tower trade or saves more ally tower HP elsewhere than the sacrificed princess is worth (`sacrifice_min_net_hp`, 1000).

When defense fires, the full offensive candidate set is still returned so rejected offensive plays remain visible in the dashboard and decision payload.

## Opponent belief (opt-in)

`intelligence.opponent.*` is opt-in and heuristic, not game data. The belief confidence is an observability score (0..1), not a win probability:

* Present threats become urgent when the opponent elixir upper bound can still afford a support card.
* A positive macro-plan score is discounted by up to `commitment_risk` (25%), scaled linearly by elixir upper bound (capped at `threat_elixir`, 7) and by belief confidence.

## Planning

* Two-card plans (`planning`, default on): simulate bounded two-card sequences; a plan drives the choice only when no single card scores positive.
* Macro plans (`macro`, default on): extended 3+ card sequences with elixir regeneration over `macro.horizon` (20s). A macro plan drives the choice only when its same-horizon score beats the best re-simulated single/two-card play by `macro.override_margin` (0.15).

## Mechanics coverage

The simulator does not apply every card effect (charge, spawn damage, jump, dash, heal, reflect, combo, bonus damage). Effects the tick simulator does not apply are declared as modelling gaps, reported in each decision's `limitations` and in the Catalog panel, and never silently defaulted to zero.

## Validation harness

A validation document is a JSON file with a `scenarios` list. Each scenario describes a battle state (allies, enemies, towers, spells, duration, dt) plus assertions about the simulated outcome. Every scenario is rerun to catch non-determinism.

The same scenario JSON is accepted by the API's `POST /intelligence/simulate` endpoint, so a behaviour can be captured as a regression test and replayed from a file.

### Scenario fields

| Field | Required | Description |
|---|---|---|
| `name` | no | Display name for the report. |
| `description` | no | Human-readable summary. |
| `scenario` | yes | The battle state to simulate (allies, enemies, towers, spells, duration, dt). |
| `elixir_spent` | no | Elixir spent for the outcome view (default 0). |
| `assertions` | no | List of assertion objects. |
| `deterministic` | no | Rerun to confirm identical results (default true). |

The `scenario` object uses the same shape as the API simulate endpoint:

```json
{
  "allies": [
    { "card": "cannon", "x": 6, "y": 10 }
  ],
  "enemies": [
    { "card": "giant", "x": 6, "y": 17 }
  ],
  "towers": {
    "left_ally_princess": 3000.0,
    "left_enemy_princess": 3000.0
  },
  "duration": 6.0,
  "dt": 0.1
}
```

Towers use level-11 full HP by default; set HP explicitly (e.g. `3000.0`) for low-tower or endgame probes.

### Assertion fields

Each assertion resolves a dotted path in the simulation view and applies one operator:

| Operator | Meaning |
|---|---|
| `equals` | Actual equals expected. |
| `approx` | Actual within absolute `tolerance` of expected (default `1e-6`). |
| `min` / `max` | Actual is at least / at most expected. |
| `gt` / `lt` | Actual strictly greater / less than expected. |
| `contains` | String/list/mapping contains expected. |
| `not_contains` | Opposite of contains. |
| `length` | Length of a string/list/mapping equals expected. |
| `one_of` | Actual is one of the expected list. |
| `exists` | The path is present (expected `true`/`false`). |
| `tolerance` | Absolute tolerance for `approx` (default `1e-6`). |

Example assertion:

```json
{
  "path": "outcome.ally_tower_damage",
  "max": 200,
  "name": "ally tower takes limited chip"
}
```

Paths resolve into keys such as `status`, `damage_to_towers`, `towers_destroyed`, `outcome.ally_tower_damage`, `surviving_counts.ally`, `tower_hp_after.left_ally_princess`, etc.

### Running validation

From Python:

```python
from clashroyale_noob_bot.intelligence.validation import validate_file

reports = validate_file("my_validation.json")
for report in reports:
    print(report.name, report.passed, len(report.failures))
```

There is no dedicated CLI command yet; validation is exercised through `tests/` scenario fixtures and can be added as a regression step.

## Calibration harness

`intelligence/calibration.py` parses existing `debug/bot.log` lines (`Intelligence plays ...`), matches each logged decision to a scenario fixture with the same card, recomputes the choice/score, and reports agreement rate plus score drift. It is read-only: it does not change the logging pipeline.

## Dashboard

The Web UI intelligence panel shows:

* Catalog & provenance: field coverage, missing fields, unmodelled effects.
* Latest decision: chosen play, all candidates with scores, explanation lines, endgame assessment, tower-sacrifice consideration, defense gate result, opponent payload.
* Battle economy: elixir timeline, cycle queue, opponent belief, active commitments.
* Simulate scenario: run an arbitrary scenario JSON and view its simulated outcome and modelling gaps.

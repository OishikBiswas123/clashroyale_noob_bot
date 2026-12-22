"""Plain-English narration of a calculated decision.

Every sentence here is built from numbers already present in a
:class:`~clashroyale_noob_bot.intelligence.strategy.DecisionRecord` (or its
JSON payload). Nothing is invented: simulations are labelled as projections,
opponent elixir values from the ledger are exact only when uncertainty is
zero, and anything inferred is worded as an estimate.

The narrator never decides anything and never changes a score. It exists so
the dashboard can explain the calculated decision in ordinary language
without the user having to read the full maths payload.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from clashroyale_noob_bot.intelligence.strategy import DecisionRecord

_PROVENANCE = (
    "Calculated from the deterministic simulator and the elixir ledger; "
    "projections and estimates are labelled as such."
)

_TERM_PHRASES: dict[str, str] = {
    "enemy_tower_damage": "enemy tower damage",
    "enemy_unit_damage": "enemy unit damage",
    "enemy_towers_destroyed": "enemy towers destroyed",
    "ally_tower_damage": "our tower damage",
    "ally_towers_destroyed": "our towers lost",
    "ally_unit_damage": "our unit damage",
    "elixir_spent": "elixir spent",
    "opponent_response_risk": "opponent reply risk",
}


def _number(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value)


def _pretty(name: object) -> str:
    if not isinstance(name, str) or not name:
        return "unknown"
    return name.replace("_", " ").title()


def _tile(x: object, y: object) -> str:
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return f"({int(x)}, {int(y)})"
    return "(unknown tile)"


def _payload(
    decision: DecisionRecord | Mapping[str, object],
) -> Mapping[str, object]:
    if isinstance(decision, Mapping):
        return decision
    return decision.to_dict()


def _elixir_sentence(payload: Mapping[str, object]) -> str:
    elixir = payload.get("elixir")
    own = f"I have {elixir} elixir." if isinstance(elixir, int) else ""
    opponent = payload.get("opponent")
    if not isinstance(opponent, Mapping):
        return own
    exact = opponent.get("elixir_exact")
    uncertainty = _number(opponent.get("uncertainty_elixir"))
    exact_number = _number(exact, float("nan"))
    if exact is not None and exact_number == exact_number:
        if uncertainty <= 0.001:
            opp = f"Opponent has exactly {exact_number:.2f} elixir."
        else:
            opp = (
                f"Opponent is estimated at {exact_number:.2f} elixir, "
                f"give or take {uncertainty:.2f} from unconfirmed plays."
            )
        known = opponent.get("deck_known_count")
        if isinstance(known, int) and known > 0:
            opp += f" I've seen {known} of their 8 cards."
        return f"{own} {opp}".strip()
    high = opponent.get("elixir_high")
    if isinstance(high, (int, float)):
        return (
            f"{own} Opponent elixir is only bounded: at most {float(high):.1f}."
        ).strip()
    return own


def _chosen_sentence(payload: Mapping[str, object]) -> str:
    basis = payload.get("decision_basis", "none")
    chosen = payload.get("chosen")
    elixir_record = payload.get("elixir_record")
    defense = payload.get("defense")
    if not isinstance(chosen, Mapping):
        threshold = None
        if isinstance(elixir_record, Mapping):
            threshold = elixir_record.get("effective_threshold")
        reason = ""
        if isinstance(defense, Mapping) and defense.get("reason"):
            reason = f" Defense check: {defense['reason']}"
        if isinstance(threshold, (int, float)):
            return (
                "I'm holding elixir: no play projected enough gain to clear "
                f"the {float(threshold):g}-point bar.{reason}"
            ).strip()
        return f"I'm holding elixir this frame.{reason}".strip()

    card = _pretty(chosen.get("card_key"))
    tile = _tile(chosen.get("tile_x"), chosen.get("tile_y"))
    cost = _number(chosen.get("cost"))
    score = _number(chosen.get("score"))
    if basis == "defense":
        detail = ""
        if isinstance(defense, Mapping) and defense.get("reason"):
            detail = f" {defense['reason']}"
        return (
            f"Defending with {card} at {tile} for {cost:g} elixir; the "
            "defense-first simulation projected this to stop more tower "
            f"damage than it costs ({score:+.1f} standard-horizon score)."
            f"{detail}"
        )
    if basis == "macro_plan":
        plan = payload.get("chosen_macro_plan")
        if isinstance(plan, Mapping):
            steps = plan.get("steps")
            count = len(steps) if isinstance(steps, list) else 1
            plan_score = _number(plan.get("score"), score)
            total_cost = _number(plan.get("total_cost"), cost)
            return (
                f"Starting a {count}-card plan with {card} at {tile} "
                f"({total_cost:g} elixir in total). The simulated plan gain "
                f"is {plan_score:+.1f}."
            )
    if basis == "plan":
        plan = payload.get("chosen_plan")
        if isinstance(plan, Mapping):
            follow = plan.get("follow_up")
            plan_score = _number(plan.get("score"), score)
            if isinstance(follow, Mapping):
                delay = _number(plan.get("follow_up_delay"))
                return (
                    f"Playing {card} at {tile}, then {_pretty(follow.get('card_key'))} "
                    f"about {delay:.1f}s later. The simulated two-card plan gain "
                    f"is {plan_score:+.1f}."
                )
    delta = chosen.get("delta_vs_do_nothing")
    terms = chosen.get("terms")
    highlights: list[str] = []
    if isinstance(terms, Mapping):
        ranked = sorted(
            (
                (key, _number(value))
                for key, value in terms.items()
                if abs(_number(value)) >= 1e-9 and key in _TERM_PHRASES
            ),
            key=lambda item: -abs(item[1]),
        )
        for key, value in ranked[:3]:
            highlights.append(f"{_TERM_PHRASES[key]} {value:+.1f}")
    extra = ""
    if highlights:
        extra = " Score terms: " + ", ".join(highlights) + "."
    elif isinstance(delta, Mapping) and delta:
        extra = ""
    return (
        f"Playing {card} at {tile} for {cost:g} elixir. The simulation "
        f"projects a {score:+.1f} gain versus doing nothing.{extra}"
    )


def _threat_sentence(payload: Mapping[str, object]) -> str:
    tactics = payload.get("tactics")
    if not isinstance(tactics, Mapping):
        return ""
    threats = tactics.get("threats")
    if not isinstance(threats, list) or not threats:
        clusters = tactics.get("clusters")
        if isinstance(clusters, list) and clusters:
            return f"I count {len(clusters)} spell-worthy cluster(s) on the field."
        return ""
    parts: list[str] = []
    for threat in threats[:2]:
        if not isinstance(threat, Mapping):
            continue
        name = _pretty(threat.get("name") or threat.get("card_key"))
        tile = threat.get("tile")
        where = ""
        if isinstance(tile, list) and len(tile) == 2:
            where = f" at ({tile[0]}, {tile[1]})"
        target = _pretty(threat.get("target_tower"))
        dmg = threat.get("estimated_tower_damage")
        dmg_text = (
            f", projected up to {float(dmg):.0f} tower damage"
            if isinstance(dmg, (int, float))
            else ""
        )
        parts.append(f"{name}{where} heading for our {target}{dmg_text}")
    prefix = (
        f"I see {len(threats)} enemy threat(s). " if len(threats) > 1 else ""
    )
    return f"{prefix}Biggest concern: " + "; ".join(parts) + "."


def _response_sentence(payload: Mapping[str, object]) -> str:
    responses = payload.get("opponent_responses")
    if not isinstance(responses, Mapping):
        return ""
    chosen = payload.get("chosen")
    chosen_label = chosen.get("label") if isinstance(chosen, Mapping) else None
    priced = [
        (label, data)
        for label, data in responses.items()
        if isinstance(data, Mapping)
        and isinstance(data.get("best_response"), Mapping)
    ]
    if not priced:
        return ""
    selected = dict(priced).get(chosen_label) if chosen_label else None
    label, data = (
        (chosen_label, selected)
        if isinstance(selected, Mapping)
        else priced[0]
    )
    reply = data["best_response"]
    card = _pretty(reply.get("card_key"))
    threat = _number(reply.get("threat_score"))
    confidence = _number(reply.get("confidence"))
    penalty = _number(data.get("risk_penalty"))
    target = _pretty(label)
    return (
        f"The worst reply the opponent could afford to {target} is projected "
        f"to be {card} (threat {threat:.1f} at {confidence:.0%} confidence); "
        f"I've already allowed {penalty:.1f} points for that reply in the score."
    )


def _endgame_sentence(payload: Mapping[str, object]) -> str:
    endgame = payload.get("endgame")
    if not isinstance(endgame, Mapping) or not endgame.get("in_endgame"):
        return ""
    time_left = endgame.get("time_left")
    phase = endgame.get("elixir_phase")
    if endgame.get("in_overtime"):
        lead = (
            f"Overtime: our towers have {_number(endgame.get('ally_total_hp')):.0f} HP "
            f"to their {_number(endgame.get('enemy_total_hp')):.0f} HP."
        )
    elif isinstance(time_left, (int, float)):
        lead = (
            f"Endgame: {float(time_left):.0f}s left ({phase or 'elixir phase unknown'}); "
            f"our towers have {_number(endgame.get('ally_total_hp')):.0f} HP "
            f"to their {_number(endgame.get('enemy_total_hp')):.0f} HP."
        )
    else:
        lead = ""
    multiplier = endgame.get("damage_multiplier")
    if lead and isinstance(multiplier, (int, float)):
        lead += f" Tower-damage value is scaled x{float(multiplier):g}."
    return lead


def narrate(
    decision: DecisionRecord | Mapping[str, object],
) -> dict[str, object]:
    """Return a JSON-friendly plain-English narration of ``decision``."""
    payload = _payload(decision)
    headline = _chosen_sentence(payload)
    details = [
        sentence
        for sentence in (
            _elixir_sentence(payload),
            _threat_sentence(payload),
            _response_sentence(payload),
            _endgame_sentence(payload),
        )
        if sentence
    ]
    limitations = payload.get("limitations")
    caveats = (
        [str(item) for item in limitations[:3] if item]
        if isinstance(limitations, list)
        else []
    )
    return {
        "headline": headline,
        "details": details,
        "caveats": caveats,
        "provenance": _PROVENANCE,
    }


def plain_sentences(
    decision: DecisionRecord | Mapping[str, object],
) -> list[str]:
    """The narration as a flat list of sentences (headline first)."""
    narration = narrate(decision)
    lines = [str(narration["headline"])]
    details = narration.get("details")
    if isinstance(details, list):
        lines.extend(str(item) for item in details)
    return [line for line in lines if line]


__all__ = ["narrate", "plain_sentences"]

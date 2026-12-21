"""Response Planner — how to speak: answer, abstain, clarify."""
from __future__ import annotations
from typing import Optional


def plan_response(validator: dict, reasoner_result: Optional[dict], sm: dict) -> dict:
    outcome = validator.get("outcome")
    if outcome == "clarify":
        return {
            "act": "clarify",
            "answer": None,
            "confidence": 0.0,
            "clarify_target": validator.get("clarify_target") or "which reading",
            "rationale": validator.get("reason"),
        }
    if outcome == "abstain":
        return {
            "act": "abstain",
            "answer": None,
            "confidence": 0.0,
            "clarify_target": None,
            "rationale": validator.get("reason"),
            "unknowns": validator.get("unknowns") or [],
        }
    if outcome == "reject_parse":
        return {
            "act": "abstain",
            "answer": None,
            "confidence": 0.0,
            "clarify_target": None,
            "rationale": "reject_parse",
        }
    # handoff_ready → use reasoner
    if not reasoner_result:
        return {
            "act": "abstain",
            "answer": None,
            "confidence": 0.0,
            "clarify_target": None,
            "rationale": "no_reasoner_result",
        }
    ans = reasoner_result.get("answer")
    conf = float(reasoner_result.get("confidence") or 0.0)
    if ans is None or (isinstance(ans, str) and not ans.strip()):
        # reasoner abstained
        # If SM has a unique known definition statement, surface it (licensed by evidence)
        interps = sm.get("interpretations") or []
        active_ids = set(validator.get("active") or [])
        for ip in interps:
            if active_ids and ip["id"] not in active_ids:
                continue
            defs = [
                k["statement"]
                for k in ip.get("known", [])
                if k.get("source_kind") == "retrieved_card" and len(k.get("statement", "")) > 8
            ]
            # only for definition-shaped asks with exactly one known def and no rivals
            if (
                primary_is_definition(sm)
                and len(defs) == 1
                and len([x for x in interps if x.get("status", "active") == "active"]) == 1
            ):
                return {
                    "act": "answer",
                    "answer": defs[0],
                    "confidence": min(0.9, 0.5 + ip.get("confidence", 0.3)),
                    "clarify_target": None,
                    "rationale": "sm_unique_definition",
                }
        return {
            "act": "abstain",
            "answer": None,
            "confidence": conf,
            "clarify_target": None,
            "rationale": reasoner_result.get("decision") or "reasoner_abstain",
        }
    return {
        "act": "answer",
        "answer": str(ans),
        "confidence": conf if conf > 0 else 1.0,
        "clarify_target": None,
        "rationale": reasoner_result.get("decision") or "reasoner_answer",
    }


def primary_is_definition(sm: dict) -> bool:
    intents = sm.get("intents") or []
    if not intents:
        return False
    top = sorted(intents, key=lambda x: (-x.get("confidence", 0), x.get("intent", "")))[0]
    return top.get("intent") == "ask_definition"

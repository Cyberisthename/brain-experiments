"""Intent Detector — distribution over intents (heuristic, training-free)."""
from __future__ import annotations
import re
from typing import List


INTENTS = [
    "ask_fact",
    "ask_definition",
    "ask_compare",
    "ask_cause",
    "ask_count",
    "ask_constraint",
    "ask_update",
    "ask_clarify",
    "unknown",
]


def detect_intents(raw: str, context_turns: list | None = None) -> List[dict]:
    t = (raw or "").strip()
    low = t.lower()
    scores = {i: 0.0 for i in INTENTS}
    evidence = {i: [] for i in INTENTS}

    def bump(name, w, span):
        scores[name] += w
        evidence[name].append(span)

    if re.search(r"\b(what does|define|definition|meaning of|what is a |what is an )\b", low):
        bump("ask_definition", 3.0, "define_cue")
    if re.search(r"\bwhat does\b.+\bmean\b", low):
        bump("ask_definition", 2.0, "mean_cue")
    if re.search(r"\b(how many|count|number of)\b", low):
        bump("ask_count", 3.0, "count_cue")
    if re.search(r"\b(lower than|higher than|greater than|more accurate|beat|versus| vs\.? )\b", low):
        bump("ask_compare", 3.0, "compare_cue")
    if re.search(r"\b(before|after|only|both|must|must not)\b", low) and re.search(
        r"\b(which|began|launch|happened|conflict)\b", low
    ):
        bump("ask_constraint", 3.0, "constraint_cue")
    if re.search(r"\b(who|what|when|where|which)\b", low):
        bump("ask_fact", 1.5, "wh_cue")
    if re.search(r"\b(who wrote|who invented|who is the|capital of|author of)\b", low):
        bump("ask_fact", 2.5, "fact_pattern")
    if re.search(r"\b(did |was |were ).+\b(write|beat|lower|higher)\b", low):
        bump("ask_fact", 1.0, "yn_cue")
        if "lower" in low or "higher" in low or "accurate" in low:
            bump("ask_compare", 1.5, "yn_compare")
    if re.search(r"\b(i don't mean|not the|not a |do not|did not|doesn't mean)\b", low):
        bump("ask_fact", 0.5, "denial_in_ask")
    if re.search(r"\b(why|because|cause)\b", low):
        bump("ask_cause", 2.0, "cause_cue")
    if context_turns:
        # pronoun-heavy short asks with context → still ask_fact but note context
        if re.search(r"\b(it|that|this|those)\b", low) or len(low.split()) <= 5:
            bump("ask_fact", 1.0, "context_dependent_shape")

    if max(scores.values()) < 0.5:
        scores["unknown"] = 1.0
        evidence["unknown"].append("fallback")

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    out = []
    for name, sc in ranked:
        if sc <= 0 and name != ranked[0][0]:
            continue
        out.append(
            {
                "intent": name,
                "confidence": min(1.0, sc / 5.0),
                "evidence_spans": evidence[name],
                "rationale": f"heuristic:{','.join(evidence[name][:3])}",
            }
        )
    # keep near-ties alive
    if len(out) >= 2 and abs(out[0]["confidence"] - out[1]["confidence"]) < 0.08:
        pass
    else:
        # still return top 3 for inspection
        out = [x for x in out if x["confidence"] > 0][:4]
    if not out:
        out = [{"intent": "unknown", "confidence": 0.1, "evidence_spans": [], "rationale": "empty"}]
    return out


def primary_intent(intents: list) -> str:
    if not intents:
        return "unknown"
    return sorted(intents, key=lambda x: (-x["confidence"], x["intent"]))[0]["intent"]

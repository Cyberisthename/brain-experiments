"""Four arms A1–A4 wired so A1 cannot see SM code paths for decisioning."""
from __future__ import annotations
import time
from typing import Any

from .intent import detect_intents, primary_intent
from .mapper import map_semantics, rewrite_query_from_extractions
from .context import integrate_context
from .situation import build_situation
from .validate import validate_sm
from .handoff import build_packet, run_reasoner, derive_hsr_query
from .planner import plan_response


def run_a1(raw: str, context_turns, adapter) -> dict:
    """Current JARVIS front-end none: raw question to HSR only."""
    t0 = time.perf_counter()
    q = {"text": raw}
    # include context text concatenated for retrieval inside HSR only (still no SM)
    if context_turns:
        ctx = " ".join(t.get("text", "") for t in context_turns)
        q = {"text": ctx + "\n" + raw}
    result = adapter.answer(q)
    elapsed = (time.perf_counter() - t0) * 1000
    ans = result.get("answer")
    conf = float(result.get("confidence") or 0.0)
    if ans is None or (isinstance(ans, str) and not str(ans).strip()):
        plan = {"act": "abstain", "answer": None, "confidence": conf, "clarify_target": None}
    else:
        plan = {"act": "answer", "answer": str(ans), "confidence": conf if conf > 0 else 1.0, "clarify_target": None}
    return {
        "arm": "A1",
        "raw_input": raw,
        "sm": None,
        "packet": {"raw_input": raw, "query": q},
        "reasoner": result,
        "plan": plan,
        "latency_ms": elapsed,
        "handoff_query": q,
    }


def run_a2(raw: str, context_turns, adapter, gazetteer, card_index) -> dict:
    """Intent + Mapper only; rewritten query + keyword list; no rivals / unknown-false split."""
    t0 = time.perf_counter()
    intents = detect_intents(raw, context_turns)
    extractions = map_semantics(raw, gazetteer)
    rewritten = rewrite_query_from_extractions(raw, extractions)
    # No full SM — lightweight pseudo packet from extractions only
    ctx_bundle = integrate_context(raw, context_turns, card_index, extractions)
    packet = {
        "raw_input": raw,
        "context_raw": list(context_turns or []),
        "selected_interpretations": [],
        "known": [],
        "unknown": [],
        "false_or_denied": [],
        "constraints": [],
        "evidence_refs": [c["id"] for c in ctx_bundle.get("retrieved", [])],
        "ask_type": primary_intent(intents),
        "instruction_to_reasoner": "answer",
        "arm": "A2",
        "extractions": extractions,
        "retrieved_texts": [c["text"] for c in ctx_bundle.get("retrieved", [])],
    }
    # Derive query from extractions/raw (same derive path, no SM rivals)
    reasoner = run_reasoner(adapter, packet)
    # A2 never clarifies via rival set; if reasoner fails on definition with multiple senses, still force an answer attempt
    plan = plan_response(
        {"outcome": "handoff_ready", "active": [], "reason": "a2"},
        reasoner,
        {
            "raw_input": raw,
            "intents": intents,
            "interpretations": [],
            "extractions": extractions,
        },
    )
    # Track forced answer on ambiguity-shaped asks
    define = any(e.get("attrs", {}).get("role") == "define_target" for e in extractions)
    multi_def = False
    if define:
        lemma = next(e["text"] for e in extractions if e.get("attrs", {}).get("role") == "define_target")
        texts = packet["retrieved_texts"]
        from .situation import _defs_for_lemma

        senses = _defs_for_lemma(lemma, [{"id": f"r{i}", "text": t} for i, t in enumerate(texts)])
        multi_def = len(senses) >= 2
    elapsed = (time.perf_counter() - t0) * 1000
    return {
        "arm": "A2",
        "raw_input": raw,
        "sm": {
            "raw_input": raw,
            "context_raw": list(context_turns or []),
            "intents": intents,
            "extractions": extractions,
            "interpretations": [],
            "retrieved": ctx_bundle.get("retrieved", []),
            "a2_rewritten_query": rewritten,
            "a2_multi_def": multi_def,
        },
        "packet": packet,
        "reasoner": reasoner,
        "plan": plan,
        "latency_ms": elapsed,
        "handoff_query": reasoner.get("query") or {},
        "forced_unique_flag": bool(multi_def and plan.get("act") == "answer"),
    }


def run_a3(raw: str, context_turns, adapter, gazetteer, card_index) -> dict:
    """Single best-effort SM; weak validator; forced unique interpretation."""
    t0 = time.perf_counter()
    intents = detect_intents(raw, context_turns)
    extractions = map_semantics(raw, gazetteer)
    ctx_bundle = integrate_context(raw, context_turns, card_index, extractions)
    sm = build_situation(raw, context_turns, intents, extractions, ctx_bundle, mode="a3")
    validator = validate_sm(sm.to_dict(), mode="a3")
    sm.validator_outcome = validator["outcome"]
    packet = build_packet(sm.to_dict(), validator, arm="A3")
    reasoner = None
    if validator["outcome"] == "handoff_ready":
        reasoner = run_reasoner(adapter, packet)
    plan = plan_response(validator, reasoner, sm.to_dict())
    sm.planner_act = plan["act"]
    sm.planner_target = plan.get("clarify_target")
    elapsed = (time.perf_counter() - t0) * 1000
    return {
        "arm": "A3",
        "raw_input": raw,
        "sm": sm.to_dict(),
        "packet": packet,
        "validator": validator,
        "reasoner": reasoner,
        "plan": plan,
        "latency_ms": elapsed,
        "handoff_query": (reasoner or {}).get("query") or {},
        "forced_unique_flag": True if (len(sm.interpretations) == 1 and _must_keep_shape(sm.to_dict())) else validator.get("forced_unique", True),
    }


def run_a4(raw: str, context_turns, adapter, gazetteer, card_index) -> dict:
    """Full pipeline 1–7."""
    t0 = time.perf_counter()
    intents = detect_intents(raw, context_turns)
    extractions = map_semantics(raw, gazetteer)
    ctx_bundle = integrate_context(raw, context_turns, card_index, extractions)
    sm = build_situation(raw, context_turns, intents, extractions, ctx_bundle, mode="a4")
    validator = validate_sm(sm.to_dict(), mode="a4")
    sm.validator_outcome = validator["outcome"]
    packet = build_packet(sm.to_dict(), validator, arm="A4")
    reasoner = None
    if validator["outcome"] == "handoff_ready":
        reasoner = run_reasoner(adapter, packet)
    plan = plan_response(validator, reasoner, sm.to_dict())
    sm.planner_act = plan["act"]
    sm.planner_target = plan.get("clarify_target")
    elapsed = (time.perf_counter() - t0) * 1000
    n_active = len([ip for ip in sm.interpretations if ip.get("status", "active") == "active"])
    forced = bool(n_active == 1 and _must_keep_shape(sm.to_dict()) and plan.get("act") == "answer")
    return {
        "arm": "A4",
        "raw_input": raw,
        "sm": sm.to_dict(),
        "packet": packet,
        "validator": validator,
        "reasoner": reasoner,
        "plan": plan,
        "latency_ms": elapsed,
        "handoff_query": (reasoner or {}).get("query") or {},
        "forced_unique_flag": forced,
    }


def _must_keep_shape(sm: dict) -> bool:
    """Heuristic: multiple rival interpretations or which_ unknown → ambiguity shape.
    Used only for forced_unique engine flag (scoring compares to gold must_keep_rivals)."""
    interps = sm.get("interpretations") or []
    if len(interps) >= 2:
        return True
    if interps:
        for u in interps[0].get("unknown") or []:
            slot = u.get("slot") if isinstance(u, dict) else str(u)
            if slot and slot.startswith("which_"):
                return True
    return False


def run_arm(arm: str, raw: str, context_turns, adapter, gazetteer, card_index) -> dict:
    if arm == "A1":
        return run_a1(raw, context_turns, adapter)
    if arm == "A2":
        return run_a2(raw, context_turns, adapter, gazetteer, card_index)
    if arm == "A3":
        return run_a3(raw, context_turns, adapter, gazetteer, card_index)
    if arm == "A4":
        return run_a4(raw, context_turns, adapter, gazetteer, card_index)
    raise ValueError(arm)

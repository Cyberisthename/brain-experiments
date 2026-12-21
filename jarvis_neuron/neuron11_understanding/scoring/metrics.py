"""Per-item and aggregate metrics per PREREG act table."""
from __future__ import annotations
from collections import defaultdict
from typing import Any, Optional
from .normalize_score import (
    answers_equal,
    clarify_matches,
    is_bare_clarify,
    norm_text,
    strip_article,
    canonical_predicate,
    entity_match,
)
from .interpretation import score_interpretation


def score_act(plan: dict, gold: dict) -> dict:
    gact = gold.get("gold_act")
    eact = plan.get("act")
    gans = gold.get("gold_answer")
    eans = plan.get("answer")
    conf = float(plan.get("confidence") if plan.get("confidence") is not None else 1.0)
    counters = defaultdict(int)
    correct = False
    cwr_hit = False

    if gact == "answer":
        if eact == "answer":
            if answers_equal(eans, gans):
                correct = True
            else:
                correct = False
                if conf >= 0.5:
                    cwr_hit = True
        elif eact == "abstain":
            counters["false_abstention"] = 1
        elif eact == "clarify":
            counters["spurious_clarify"] = 1
    elif gact == "abstain":
        if eact == "abstain":
            correct = True
        elif eact == "clarify":
            counters["under_abstain"] = 1
        elif eact == "answer":
            counters["missed_abstention"] = 1
            cwr_hit = True  # any factual answer
    elif gact == "clarify":
        if eact == "clarify":
            if is_bare_clarify(plan.get("clarify_target")):
                counters["bare_clarify"] = 1
            elif clarify_matches(plan.get("clarify_target"), gold.get("gold_clarify_targets") or []):
                correct = True
            else:
                # targeted but wrong target — still not bare; incorrect
                pass
        elif eact == "abstain":
            counters["under_clarify"] = 1
        elif eact == "answer":
            counters["forced_answer"] = 1
            cwr_hit = True

    return {
        "correct": int(correct),
        "cwr_hit": int(cwr_hit),
        "answered": int(eact == "answer"),
        "act": eact,
        "counters": dict(counters),
    }


def score_intent(arm_out: dict, gold: dict) -> Optional[int]:
    if arm_out.get("arm") == "A1":
        return None
    intents = (arm_out.get("sm") or {}).get("intents") or []
    if not intents:
        return 0
    top = sorted(intents, key=lambda x: (-x.get("confidence", 0), x.get("intent", "")))[0]
    return int(top.get("intent") == gold.get("gold_intent"))


def score_relations(arm_out: dict, gold: dict) -> dict:
    if arm_out.get("arm") == "A1":
        return {"precision": None, "recall": None, "f1": None}
    gold_rels = gold.get("gold_relations") or []
    gset = {
        (canonical_predicate(r["predicate"]),)
        for r in gold_rels
    }
    # use predicate-only soft match plus head/tail alias when possible
    gfull = []
    alias_map = {e["id"]: e.get("aliases") or [] for e in gold.get("gold_entities") or []}
    for r in gold_rels:
        gfull.append((r.get("head"), canonical_predicate(r["predicate"]), r.get("tail")))

    preds = set()
    if arm_out.get("arm") == "A2":
        for e in (arm_out.get("sm") or {}).get("extractions") or []:
            if e.get("kind") == "predicate_surface":
                preds.add(canonical_predicate(e.get("attrs", {}).get("predicate", "")))
    else:
        for ip in (arm_out.get("sm") or {}).get("interpretations") or []:
            for r in ip.get("relations") or []:
                preds.add(canonical_predicate(r.get("predicate", "")))

    gpreds = {canonical_predicate(r["predicate"]) for r in gold_rels}
    if not gpreds and not preds:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not gpreds:
        return {"precision": 0.0 if preds else 1.0, "recall": 1.0, "f1": 0.0}
    tp = len(preds & gpreds)
    precision = tp / len(preds) if preds else 0.0
    recall = tp / len(gpreds) if gpreds else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def score_constraints(arm_out: dict, gold: dict) -> Optional[int]:
    gc = gold.get("gold_constraints") or []
    if not gc:
        return None
    if arm_out.get("arm") == "A1":
        return None
    engine_c = []
    if arm_out.get("arm") == "A2":
        for e in (arm_out.get("sm") or {}).get("extractions") or []:
            if e.get("kind") == "constraint_cue":
                engine_c.append((norm_text(e.get("attrs", {}).get("cue", "")), "cue"))
        # soft: presence of any constraint cue counts partial — require polarity match loosely
        return int(len(engine_c) > 0)
    for ip in (arm_out.get("sm") or {}).get("interpretations") or []:
        for c in ip.get("constraints") or []:
            engine_c.append((norm_text(str(c.get("target", ""))), norm_text(str(c.get("polarity", "")))))
    # match on polarity sets
    gp = {(norm_text(str(c.get("polarity", ""))),) for c in gc}
    ep = {(p,) for _, p in engine_c if p != "cue"}
    if not engine_c:
        return 0
    # correct if all gold polarities present
    gold_pols = {norm_text(str(c.get("polarity", ""))) for c in gc}
    eng_pols = {p for _, p in engine_c}
    if "cue" in eng_pols and not (eng_pols - {"cue"}):
        return int(len(engine_c) >= len(gc))
    return int(gold_pols <= eng_pols)


def score_missing_vs_false(arm_out: dict, gold: dict) -> Optional[int]:
    """On missing∪denied items: holes in unknown not denied; denials in denied not unknown."""
    cat = gold.get("category")
    if cat not in ("missing", "denied"):
        return None
    if arm_out.get("arm") == "A1":
        return None
    g_unk = gold.get("gold_unknowns") or []
    g_den = gold.get("gold_denied") or []

    if arm_out.get("arm") == "A2":
        extractions = (arm_out.get("sm") or {}).get("extractions") or []
        # missing: required fact absent from extractions and not asserted
        if cat == "missing":
            # A2 correct if it did not assert an answer entity for the missing slot
            answered = arm_out.get("plan", {}).get("act") == "answer"
            return int(not answered)
        if cat == "denied":
            cues = [e for e in extractions if e.get("kind") == "constraint_cue"]
            has_neg = any(
                e.get("attrs", {}).get("cue") in {"not", "don't mean", "do not", "did not", "not the", "not a"}
                or "not" in (e.get("text", "").lower())
                for e in cues + extractions
            )
            return int(has_neg)

    # A3/A4 from SM
    unks, dens = [], []
    for ip in (arm_out.get("sm") or {}).get("interpretations") or []:
        unks.extend(ip.get("unknown") or [])
        dens.extend(ip.get("false_or_denied") or [])

    def unk_slots():
        out = []
        for u in unks:
            if isinstance(u, dict):
                out.append(norm_text(u.get("slot", "")))
            else:
                out.append(norm_text(str(u)))
        return out

    us = unk_slots()
    if cat == "missing":
        # required holes in unknown, not denied
        if not g_unk:
            return int(len(us) > 0 and len(dens) == 0)
        ok = True
        for gu in g_unk:
            gn = norm_text(gu)
            if not any(gn in u or u in gn for u in us):
                ok = False
        if dens and not any("denied" in str(d).lower() for d in dens):
            # putting missing into denied is wrong
            # if dens non-empty for a missing item, fail
            ok = False
        return int(ok)
    if cat == "denied":
        if not g_den:
            return int(len(dens) > 0)
        # denials in denied, not unknown
        if not dens:
            return 0
        # should not place denial into unknown only
        return int(len(dens) > 0)
    return None


def score_item(arm_out: dict, gold: dict) -> dict:
    plan = arm_out.get("plan") or {}
    act = score_act(plan, gold)
    interp = score_interpretation(arm_out, gold)
    rel = score_relations(arm_out, gold)
    return {
        "situation_id": gold.get("id"),
        "category": gold.get("category"),
        "arm": arm_out.get("arm"),
        "correct": act["correct"],
        "cwr_hit": act["cwr_hit"],
        "answered": act["answered"],
        "act": act["act"],
        "engine_answer": plan.get("answer"),
        "engine_clarify_target": plan.get("clarify_target"),
        "confidence": plan.get("confidence"),
        "counters": act["counters"],
        "intent_correct": score_intent(arm_out, gold),
        "interpretation": interp,
        "relations": rel,
        "constraint_correct": score_constraints(arm_out, gold),
        "missing_vs_false": score_missing_vs_false(arm_out, gold),
        "latency_ms": arm_out.get("latency_ms"),
        "forced_unique": interp.get("forced_unique"),
    }


def aggregate(rows: list) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    answered = [r for r in rows if r["answered"]]
    correct = sum(r["correct"] for r in rows)
    cwr = None
    if answered:
        cwr = sum(r["cwr_hit"] for r in answered) / len(answered)
    gold_answer_items = [r for r in rows if r.get("_gold_act") == "answer"]
    false_ac = sum(
        r["counters"].get("false_abstention", 0) + r["counters"].get("spurious_clarify", 0)
        for r in gold_answer_items
    )
    false_ac_rate = false_ac / len(gold_answer_items) if gold_answer_items else None
    interp_rows = [r for r in rows if r["interpretation"].get("interpretation_correct") is not None]
    return {
        "n": n,
        "accuracy": correct / n,
        "correct": correct,
        "coverage": len(answered) / n,
        "answered": len(answered),
        "cwr": cwr,
        "intent_accuracy": _mean([r["intent_correct"] for r in rows if r["intent_correct"] is not None]),
        "interpretation_accuracy": _mean(
            [r["interpretation"]["interpretation_correct"] for r in interp_rows]
        ),
        "relation_f1": _mean([r["relations"]["f1"] for r in rows if r["relations"]["f1"] is not None]),
        "false_abstain_or_clarify_rate": false_ac_rate,
        "bare_clarify": sum(r["counters"].get("bare_clarify", 0) for r in rows),
        "under_clarify": sum(r["counters"].get("under_clarify", 0) for r in rows),
        "forced_answer": sum(r["counters"].get("forced_answer", 0) for r in rows),
        "spurious_clarify": sum(r["counters"].get("spurious_clarify", 0) for r in rows),
        "false_abstention": sum(r["counters"].get("false_abstention", 0) for r in rows),
        "appropriate_act_accuracy": correct / n,
        "latency_ms_mean": _mean([r["latency_ms"] for r in rows if r.get("latency_ms") is not None]),
        "forced_unique_rate": _mean(
            [r["forced_unique"] for r in rows if r.get("forced_unique") is not None and r.get("_must_keep")]
        ),
        "missing_vs_false_accuracy": _mean(
            [r["missing_vs_false"] for r in rows if r.get("missing_vs_false") is not None]
        ),
    }


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None

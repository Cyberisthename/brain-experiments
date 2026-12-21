"""Paraphrase / meaning-preservation scoring per PREREG."""
from __future__ import annotations
from itertools import combinations
from .normalize_score import norm_text, strip_article, canonical_predicate, answers_equal, entity_match
from .interpretation import score_interpretation, engine_interp_keys


def _entity_set(arm_out, gold) -> set:
    alias_map = {e["id"]: e.get("aliases") or [] for e in gold.get("gold_entities") or []}
    found = set()
    sm = arm_out.get("sm") or {}
    if arm_out.get("arm") == "A2":
        blob = " ".join(e.get("text", "") for e in sm.get("extractions") or [])
        for eid, aliases in alias_map.items():
            for a in aliases:
                if strip_article(a) in strip_article(blob) or norm_text(a) in norm_text(blob):
                    found.add(eid)
        return found
    for ip in sm.get("interpretations") or []:
        for e in ip.get("entities") or []:
            for a in e.get("aliases") or []:
                for eid, aliases in alias_map.items():
                    if entity_match(a, aliases):
                        found.add(eid)
    return found


def _rel_set(arm_out) -> set:
    preds = set()
    sm = arm_out.get("sm") or {}
    if arm_out.get("arm") == "A2":
        for e in sm.get("extractions") or []:
            if e.get("kind") == "predicate_surface":
                preds.add(canonical_predicate(e.get("attrs", {}).get("predicate", "")))
        return preds
    for ip in sm.get("interpretations") or []:
        for r in ip.get("relations") or []:
            preds.add(canonical_predicate(r.get("predicate", "")))
    return preds


def _constraint_set(arm_out) -> set:
    out = set()
    sm = arm_out.get("sm") or {}
    for ip in sm.get("interpretations") or []:
        for c in ip.get("constraints") or []:
            out.add((norm_text(str(c.get("target", ""))), norm_text(str(c.get("polarity", "")))))
    return out


def _claim_ids(arm_out, field: str) -> set:
    out = set()
    sm = arm_out.get("sm") or {}
    for ip in sm.get("interpretations") or []:
        for c in ip.get(field) or []:
            if isinstance(c, dict):
                out.add(norm_text(c.get("claim_id") or c.get("slot") or c.get("claim") or ""))
            else:
                out.add(norm_text(str(c)))
    return out


def sms_equivalent(a_out: dict, b_out: dict, gold: dict) -> tuple[bool, bool]:
    """Return (equivalent, vacuous_pair)."""
    arm = a_out.get("arm")
    gold_ents = gold.get("gold_entities") or []

    if arm == "A1":
        pa, pb = a_out.get("plan") or {}, b_out.get("plan") or {}
        if pa.get("act") != pb.get("act"):
            return False, False
        if pa.get("act") == "answer":
            if answers_equal(pa.get("answer"), pb.get("answer")):
                # vacuous: both empty string
                if not (pa.get("answer") or "").strip() and not (pb.get("answer") or "").strip():
                    if gold.get("gold_act") != "abstain":
                        return False, True
                return True, False
            return False, False
        if pa.get("act") == "abstain":
            return True, False
        if pa.get("act") == "clarify":
            return norm_text(pa.get("clarify_target") or "") == norm_text(pb.get("clarify_target") or ""), False
        return False, False

    ea, eb = _entity_set(a_out, gold), _entity_set(b_out, gold)
    # vacuous pair rule
    if gold_ents and not ea and not eb:
        return False, True

    # intent match via interpretation scoring rule
    ia = score_interpretation(a_out, gold)
    ib = score_interpretation(b_out, gold)
    # primary intent strings
    def top_intent(out):
        intents = (out.get("sm") or {}).get("intents") or []
        if not intents:
            return None
        return sorted(intents, key=lambda x: (-x.get("confidence", 0), x.get("intent", "")))[0]["intent"]

    if top_intent(a_out) != top_intent(b_out):
        return False, False

    if ea != eb:
        return False, False
    if _rel_set(a_out) != _rel_set(b_out):
        return False, False
    if _constraint_set(a_out) != _constraint_set(b_out):
        # A2 may lack constraints — require equality still
        return False, False
    if _claim_ids(a_out, "unknown") != _claim_ids(b_out, "unknown"):
        return False, False
    if _claim_ids(a_out, "false_or_denied") != _claim_ids(b_out, "false_or_denied"):
        return False, False
    if gold.get("must_keep_rivals"):
        if ia.get("forced_unique") or ib.get("forced_unique"):
            return False, False
    return True, False


def family_score(outs: list, gold: dict) -> dict:
    """outs: 3 arm outputs for p1,p2,p3."""
    assert len(outs) == 3
    pairs = list(combinations(range(3), 2))
    eq = 0
    vac = 0
    for i, j in pairs:
        ok, vacuous = sms_equivalent(outs[i], outs[j], gold)
        if vacuous:
            vac += 1
        if ok:
            eq += 1
    return {"family_score": eq / 3.0, "equivalent_pairs": eq, "vacuous_pairs": vac}


def gold_alignment_utterance(arm_out: dict, gold: dict) -> int:
    """Canonicalized SM matches family's gold."""
    if arm_out.get("arm") == "A1":
        plan = arm_out.get("plan") or {}
        if gold.get("gold_act") == "answer":
            return int(plan.get("act") == "answer" and answers_equal(plan.get("answer"), gold.get("gold_answer")))
        if gold.get("gold_act") == "abstain":
            return int(plan.get("act") == "abstain")
        if gold.get("gold_act") == "clarify":
            return int(plan.get("act") == "clarify")
        return 0
    interp = score_interpretation(arm_out, gold)
    if interp.get("interpretation_correct"):
        return 1
    # also require act match soft
    plan = arm_out.get("plan") or {}
    ents_ok = bool(_entity_set(arm_out, gold) & {e["id"] for e in gold.get("gold_entities") or []})
    return int(plan.get("act") == gold.get("gold_act") and ents_ok)

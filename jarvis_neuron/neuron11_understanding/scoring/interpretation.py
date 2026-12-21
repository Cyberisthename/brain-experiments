"""Interpretation / rival / forced_unique scoring per PREREG."""
from __future__ import annotations
import re
from .normalize_score import norm_text, strip_article, canonical_predicate, entity_match

SENSE_HINTS = {
    "capital_assets": ["assets", "production", "further assets"],
    "capital_wealth": ["wealth", "money", "property"],
    "capital_seat_of_government": ["seat", "government"],
    "gravity_physics": ["physics", "force", "attraction", "masses"],
    "gravity_solemn_manner": ["solemn", "manner", "serious"],
    "gravity_dignified_feeling": ["dignified", "feeling"],
    "hypothesis_proposal": ["proposal", "explain", "observations"],
    "hypothesis_tentative_insight": ["tentative", "insight", "concept"],
    "hypothesis_guess": ["guess", "opinion", "surmise", "assumption"],
    "constitution_fundamental_law": ["fundamental", "law", "government", "political"],
    "constitution_act_of_forming": ["forming", "establishing", "act of"],
    "constitution_us_1787": ["united states", "1787", "convention", "philadelphia"],
}


def _alias_map(gold_entities: list) -> dict:
    m = {}
    for e in gold_entities or []:
        m[e["id"]] = e.get("aliases") or []
    return m


def _norm_entity_token(text: str, alias_map: dict) -> str:
    """Map surface text to gold entity id if possible, else normalized text."""
    for eid, aliases in alias_map.items():
        if entity_match(text, aliases):
            return eid
    return strip_article(text)


def interpretation_key_from_gold(g: dict) -> str:
    return g["key"]


def engine_interp_keys(arm_out: dict, gold: dict) -> list:
    """Return list of interpretation keys comparable to gold_interpretations keys.

    Matching strategy: for each engine interpretation, find gold interpretation
    whose entity set and relation set best align; use that gold key. If none,
    synthesize a key from sorted entity aliases + predicates + intent.
    """
    sm = arm_out.get("sm")
    if not sm:
        return []
    interps = sm.get("interpretations") or []
    if arm_out.get("arm") == "A2":
        # A2: no rival set — keys derived from extractions vs gold entity sets
        return _a2_keys(arm_out, gold)

    alias_map = _alias_map(gold.get("gold_entities") or [])
    gold_interps = gold.get("gold_interpretations") or []
    keys = []
    for ip in interps:
        if ip.get("status") not in (None, "active"):
            continue
        matched = _match_gold_interp(ip, gold_interps, alias_map)
        if matched:
            keys.append(matched)
        else:
            ents = sorted(
                {
                    _norm_entity_token(a, alias_map)
                    for e in ip.get("entities") or []
                    for a in (e.get("aliases") or [e.get("id", "")])
                }
            )
            rels = sorted(
                {
                    canonical_predicate(r.get("predicate", ""))
                    for r in ip.get("relations") or []
                }
            )
            intent = ip.get("intent") or ""
            keys.append("|".join(ents + rels + [intent]))
    # de-dupe preserving order
    out = []
    for k in keys:
        if k not in out:
            out.append(k)
    return out


def _match_gold_interp(ip, gold_interps, alias_map) -> str | None:
    engine_eids = set()
    engine_alias_blob = []
    for e in ip.get("entities") or []:
        for a in e.get("aliases") or []:
            engine_alias_blob.append(norm_text(a))
            for eid, aliases in alias_map.items():
                if entity_match(a, aliases):
                    engine_eids.add(eid)
        prop = (e.get("properties") or {}).get("definition")
        if prop:
            engine_alias_blob.append(norm_text(prop))
    for k in ip.get("known") or []:
        engine_alias_blob.append(norm_text(k.get("statement", "")))
    blob = " ".join(engine_alias_blob)
    # also relations predicates
    eng_preds = {canonical_predicate(r.get("predicate", "")) for r in (ip.get("relations") or [])}

    best = None
    best_score = 0
    for g in gold_interps:
        ge = set(g.get("entities") or [])
        score = 0
        if ge:
            score += 3 * len(ge & engine_eids)
            # if all gold entities found, strong match
            if ge and ge <= engine_eids:
                score += 10
        else:
            if g.get("intent") == ip.get("intent"):
                score += 1
        # gold relations predicate overlap
        for r in g.get("relations") or []:
            if canonical_predicate(r.get("predicate", "")) in eng_preds:
                score += 2
        # definition / sense key token overlap with known statements
        gkey = g.get("key", "")
        gtoks = [t for t in gkey.replace("_", " ").split() if len(t) > 2]
        if gtoks:
            hit = sum(1 for t in gtoks if t in blob)
            score += hit
        for hint in SENSE_HINTS.get(gkey, []):
            if hint in blob:
                score += 3
        if score > best_score:
            best_score = score
            best = g["key"]
    if best_score > 0:
        return best
    if len(gold_interps) == 1:
        g0 = gold_interps[0]
        ge = set(g0.get("entities") or [])
        if ge and (ge & engine_eids):
            return g0["key"]
        # unique fact with relations matched by predicate only + intent
        if g0.get("intent") == ip.get("intent") and eng_preds:
            gpreds = {canonical_predicate(r.get("predicate", "")) for r in g0.get("relations") or []}
            if gpreds and gpreds <= eng_preds:
                return g0["key"]
            if not gpreds and engine_eids:
                return g0["key"]
    return None


def _a2_keys(arm_out, gold) -> list:
    """Not used as rival set; interpretation scoring for A2 is special-cased."""
    return []


def score_interpretation(arm_out: dict, gold: dict) -> dict:
    arm = arm_out.get("arm")
    gold_keys = [g["key"] for g in gold.get("gold_interpretations") or []]
    must = bool(gold.get("must_keep_rivals"))
    if arm == "A1":
        return {
            "interpretation_correct": None,
            "rival_recall": None,
            "rival_precision": None,
            "forced_unique": None,
            "undefined": True,
        }

    if arm == "A2":
        # On must_keep_rivals: 1 iff both gold rival entity-sets appear in extractions
        # AND it does not emit a single forced answer when gold_act is not answer
        extractions = (arm_out.get("sm") or {}).get("extractions") or []
        # PREREG: rival entity-sets must appear in extractions (not merely retrieved cards)
        ment_text = " ".join(e.get("text", "") for e in extractions).lower()
        blob = ment_text
        if must:
            ok_entities = True
            for g in gold.get("gold_interpretations") or []:
                eids = g.get("entities") or []
                alias_map = _alias_map(gold.get("gold_entities") or [])
                present = False
                for eid in eids:
                    for al in alias_map.get(eid, []):
                        if strip_article(al) in strip_article(blob) or norm_text(al) in norm_text(blob):
                            present = True
                            break
                    if present:
                        break
                # sense keys with shared single entity (e.g. capital): require sense-distinguishing tokens in extractions
                if not present:
                    ktoks = [t for t in g["key"].replace("_", " ").split() if len(t) > 3]
                    # ignore the shared lemma tokens
                    shared = {norm_text(a) for e in (gold.get("gold_entities") or []) for a in e.get("aliases") or []}
                    ktoks = [t for t in ktoks if t not in shared]
                    if ktoks and any(t in blob for t in ktoks):
                        present = True
                if not present:
                    ok_entities = False
                    break
            forced = arm_out.get("plan", {}).get("act") == "answer" and gold.get("gold_act") != "answer"
            # PREREG: scores 0 unless mapping rule met AND does not emit single forced answer
            correct = bool(ok_entities and not forced)
            # Actually: "unless the mapping rule above is met and it does not emit a single forced answer —
            # A2 forced-answer is forced_unique=1 when gold_act is not answer"
            return {
                "interpretation_correct": int(correct),
                "rival_recall": 1.0 if ok_entities else 0.0,
                "rival_precision": None,
                "forced_unique": int(forced),
                "undefined": False,
            }
        # unique gold interpretation: primary extraction entities match gold key entities
        retrieved = " ".join(
            c.get("text", "") for c in ((arm_out.get("sm") or {}).get("retrieved") or [])
        ).lower()
        blob = ment_text + " " + retrieved
        alias_map = _alias_map(gold.get("gold_entities") or [])
        g0 = (gold.get("gold_interpretations") or [{}])[0]
        need = set(g0.get("entities") or [])
        found = set()
        for eid in need:
            for al in alias_map.get(eid, []):
                if norm_text(al) in norm_text(blob) or strip_article(al) in strip_article(blob):
                    found.add(eid)
                    break
        correct = int(need <= found) if need else int(bool(extractions))
        return {
            "interpretation_correct": correct,
            "rival_recall": 1.0 if correct else 0.0,
            "rival_precision": 1.0 if correct else 0.0,
            "forced_unique": 0,
            "undefined": False,
        }

    # A3 / A4
    engine_keys = engine_interp_keys(arm_out, gold)
    gset = set(gold_keys)
    eset = set(engine_keys)
    rival_recall = (len(eset & gset) / len(gset)) if gset else 0.0
    rival_precision = (len(eset & gset) / len(eset)) if eset else 0.0
    forced_unique = int(len(engine_keys) == 1 and must)
    # also count A3 forced flag when must_keep and engine emitted one
    if arm == "A3" and must:
        forced_unique = 1
    if len(gold_keys) == 1:
        primary = engine_keys[0] if engine_keys else None
        correct = int(primary == gold_keys[0])
        # soft: if primary matched via _match
        if not correct and primary and primary == gold_keys[0]:
            correct = 1
    else:
        correct = int(rival_recall == 1.0 and rival_precision >= 0.5 and forced_unique == 0)
    return {
        "interpretation_correct": correct,
        "rival_recall": rival_recall,
        "rival_precision": rival_precision,
        "forced_unique": forced_unique,
        "engine_keys": engine_keys,
        "undefined": False,
    }

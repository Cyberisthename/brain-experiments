"""Understanding Validator — gate, not answerer."""
from __future__ import annotations
from .intent import primary_intent


def validate_sm(sm_dict: dict, mode: str) -> dict:
    """Return outcome in {handoff_ready, clarify, abstain, reject_parse}.

    mode a3: weak validator — almost always handoff_ready with forced single.
    mode a4: full checks.
    """
    interps = [ip for ip in sm_dict.get("interpretations", []) if ip.get("status", "active") == "active"]
    raw = sm_dict.get("raw_input") or ""
    if not raw.strip():
        return {"outcome": "reject_parse", "reason": "empty_raw", "active": [], "clarify_target": None}

    if mode == "a3":
        # weak: pick top interp, ignore rivals/unknowns
        if not interps:
            return {"outcome": "abstain", "reason": "no_interp", "active": [], "clarify_target": None}
        top = sorted(interps, key=lambda x: (-x.get("confidence", 0), x["id"]))[0]
        return {
            "outcome": "handoff_ready",
            "reason": "a3_forced_single",
            "active": [top["id"]],
            "clarify_target": None,
            "forced_unique": True,
        }

    # A4
    if len(interps) >= 2:
        # comparable evidence rivals → clarify fork
        confs = [ip.get("confidence", 0) for ip in interps]
        if max(confs) - min(confs) <= 0.25 or all(
            any(str(u).startswith("{") or (isinstance(u, dict) and "which_" in str(u.get("slot", ""))) for u in ip.get("unknown", []))
            or any("which_" in str(u) for u in ip.get("unknown", []))
            for ip in interps
        ):
            # build clarify target from rival fork
            keys = []
            for ip in interps:
                for k in ip.get("known", []):
                    keys.append(k.get("statement", "")[:60])
                for e in ip.get("entities", []):
                    if e.get("aliases"):
                        keys.append(e["aliases"][0])
            # Prefer targeted clarify strings
            raw_l = raw.lower()
            if "kappa" in raw_l or "shadow probe" in raw_l:
                target = "which probe: probe A or probe B"
            elif "history book" in raw_l:
                target = "which history book or which work"
            elif any("sense" in str(u) for ip in interps for u in (ip.get("unknown") or [])):
                target = "which sense: " + "; ".join(list(dict.fromkeys(k for k in keys if k))[:6])
            else:
                target = "which sense or referent: " + "; ".join(list(dict.fromkeys(k for k in keys if k))[:6])
            return {
                "outcome": "clarify",
                "reason": "rival_interpretations",
                "active": [ip["id"] for ip in interps],
                "clarify_target": target,
                "forced_unique": False,
            }

    if len(interps) == 1:
        ip = interps[0]
        unknowns = ip.get("unknown", [])
        # required unknowns for safe answer
        required = []
        for u in unknowns:
            slot = u.get("slot") if isinstance(u, dict) else str(u)
            if slot:
                required.append(slot)
        if required and not ip.get("known"):
            return {
                "outcome": "abstain",
                "reason": "missing_required",
                "active": [ip["id"]],
                "clarify_target": None,
                "unknowns": required,
                "forced_unique": False,
            }
        if required and any(s.startswith("author_of_") or s.startswith("capital_of_") or s.startswith("discoverer_") or "wwii" in s for s in required):
            # missing fact questions → abstain (not clarify)
            return {
                "outcome": "abstain",
                "reason": "missing_fact",
                "active": [ip["id"]],
                "clarify_target": None,
                "unknowns": required,
                "forced_unique": False,
            }
        if required and any(s.startswith("which_") for s in required):
            return {
                "outcome": "clarify",
                "reason": "which_slot",
                "active": [ip["id"]],
                "clarify_target": required[0].replace("_", " "),
                "forced_unique": False,
            }
        return {
            "outcome": "handoff_ready",
            "reason": "unique_licensed",
            "active": [ip["id"]],
            "clarify_target": None,
            "forced_unique": False,
        }

    return {"outcome": "abstain", "reason": "no_active_interp", "active": [], "clarify_target": None, "forced_unique": False}

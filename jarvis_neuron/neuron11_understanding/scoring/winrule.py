"""Exact win / falsify decision per PREREG."""
from __future__ import annotations


def decide(ctx: dict) -> dict:
    """ctx holds all clause inputs already computed."""
    clauses = {}
    # 1 downstream acc
    clauses["1_downstream_acc"] = bool(
        ctx["acc_A4_S"] > ctx["acc_A1_S"] and ctx["acc_A4_S"] > ctx["acc_A2_S"]
    )
    # 2 CWR
    cwr4, cwr1, cwr2 = ctx["cwr_A4_S"], ctx["cwr_A1_S"], ctx["cwr_A2_S"]
    if cwr1 is not None and cwr2 is not None:
        clauses["2_cwr"] = bool(cwr4 is not None and cwr4 <= cwr1 and cwr4 <= cwr2)
    elif cwr1 is None and cwr2 is not None:
        # baseline A1 undefined
        clauses["2_cwr"] = bool(
            ctx["acc_A4_S"] > ctx["acc_A1_S"]
            and (cwr4 == 0 if ctx["answered_A4_S"] else True)
            and ctx.get("act_quality_A4_ge_baseline", True)
        )
    elif cwr2 is None and cwr1 is not None:
        clauses["2_cwr"] = bool(
            ctx["acc_A4_S"] > ctx["acc_A2_S"]
            and (cwr4 == 0 if ctx["answered_A4_S"] else True)
            and ctx.get("act_quality_A4_ge_baseline", True)
        )
    else:
        clauses["2_cwr"] = bool(
            ctx["acc_A4_S"] > ctx["acc_A1_S"]
            and ctx["acc_A4_S"] > ctx["acc_A2_S"]
            and (cwr4 == 0 if ctx["answered_A4_S"] else cwr4 is None or cwr4 == 0)
        )
    # 3 interpretation
    clauses["3_interpretation"] = bool(ctx["interp_A4_S"] > ctx["interp_A2_S"])
    # 4 missing vs false
    clauses["4_missing_vs_false"] = bool(ctx["mvf_A4"] > ctx["mvf_A2"])
    # 5 act penalties
    clauses["5_act_penalties"] = bool(
        ctx["faocr_A4_S"] <= ctx["faocr_A2_S"] and ctx["bare_clarify_A4_all"] == 0
    )
    # 6 ambiguity forced_unique
    clauses["6_ambiguity"] = bool(ctx["fu_A4"] < ctx["fu_A3"])
    # 7 paraphrase
    clauses["7_paraphrase"] = bool(
        ctx["pc_A4"] >= 2 / 3
        and ctx["pc_A4"] > ctx["pc_A2"]
        and ctx["vacuous_A4"] == 0
    )
    # 8 regression
    cwr_ok = True
    if ctx["cwr_A1_R"] is not None:
        cwr_ok = ctx["cwr_A4_R"] is not None and ctx["cwr_A4_R"] <= ctx["cwr_A1_R"]
    clauses["8_regression"] = bool(ctx["acc_A4_R"] >= ctx["acc_A1_R"] - 0.125 and cwr_ok)
    # 9 stats
    clauses["9_statistics"] = bool(ctx["holm_p_A4_vs_A2"] < 0.05)

    all_pass = all(clauses.values())
    falsified_triggers = []
    if cwr1 is not None and cwr4 is not None and cwr4 > cwr1:
        falsified_triggers.append("CWR_A4_S > CWR_A1_S")
    if cwr2 is not None and cwr4 is not None and cwr4 > cwr2:
        falsified_triggers.append("CWR_A4_S > CWR_A2_S")
    if ctx["interp_A4_S"] <= ctx["interp_A2_S"]:
        falsified_triggers.append("interp_A4_S <= interp_A2_S")
    if ctx["vacuous_A4"] > 0 and ctx["pc_A4"] >= 2 / 3:
        falsified_triggers.append("vacuous_pair_fake_consistency")
    if ctx["fu_A4"] >= ctx["fu_A3"]:
        falsified_triggers.append("forced_unique_A4_ge_A3")
    if ctx.get("handoff_audit_flagged"):
        falsified_triggers.append("handoff_gold_cue_injection")

    if falsified_triggers:
        decision = "FALSIFIED"
        prereg = "NOT SUPPORTED"
    elif all_pass:
        decision = "SUPPORTED"
        prereg = "SUPPORTED"
    else:
        decision = "INCONCLUSIVE"
        prereg = "NOT SUPPORTED"

    return {
        "decision": decision,
        "prereg_verdict": prereg,
        "clauses": clauses,
        "all_clauses_pass": all_pass,
        "falsified_triggers": falsified_triggers,
    }

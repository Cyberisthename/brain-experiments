#!/usr/bin/env python3
"""Project EUREKA offline runner. NO QPU. Test set touched once at end."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.linalg import expm, logm

from load_data import (
    load_ramsey_echo,
    load_zz,
    load_process_bloch,
    load_calibration_q45,
    load_autocarto_summary,
    load_qec_frozen,
    SEED,
)
from reconcile_qdr import reconcile, make_pred, ramsey_p0x, ramsey_p0y
from metrics import (
    score_xy_series,
    bic_from_nll_bits,
    paired_bootstrap_delta,
    binomial_nll_bits,
    tvd_bernoulli,
    N_BOOT,
)
from search import (
    fit_template,
    fit_cal_baseline,
    fit_ideal,
    fit_blackbox_poly,
    fit_blackbox_poly_hi,
    score_candidate,
    propose_fit_critique,
    random_equation_search,
    _cand_public,
    Candidate,
)
from synthetic_sanity import run_synthetic

ROOT = Path(__file__).resolve().parent
ET = ZoneInfo("America/New_York")
BUDGET = 60  # equal AI vs random evaluations


def _np(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return float(o) if isinstance(o, np.floating) else int(o)
    raise TypeError(type(o))


def eval_on_split(cand: Candidate, series: dict) -> dict:
    return score_xy_series(series, cand.pred_fn)


def process_semigroup_and_drift(proc: dict, cal: dict) -> dict:
    """Fit static Bloch generator vs slowly varying A(t)=A0+α t on train; score val; semigroup residual."""
    r_in_map = proc["r_in"]

    def stack(items):
        rin, rout, ts = [], [], []
        for it in items:
            rin.append(r_in_map[it["prep"]])
            rout.append(it["r"])
            ts.append(it["t_us"])
        return np.asarray(rin), np.asarray(rout), np.asarray(ts)

    rin_tr, rout_tr, t_tr = stack(proc["train"])

    # Fit A,b: r(t)=expm(A t) r0 + A^{-1}(expm(At)-I)b
    def simulate(theta, r0, t):
        A = theta[:9].reshape(3, 3)
        b = theta[9:12]
        At = expm(A * t)
        # particular: if A invertible use A^{-1}(At-I)b else integrate approx
        try:
            corr = np.linalg.solve(A, (At - np.eye(3)) @ b)
        except np.linalg.LinAlgError:
            corr = t * b
        return At @ r0 + corr

    def pack_loss(theta, rin, rout, ts):
        err = []
        for r0, r1, t in zip(rin, rout, ts):
            pred = simulate(theta, r0, t)
            err.append(pred - r1)
        return np.concatenate(err)

    from scipy.optimize import least_squares
    # init: damping on diagonal from cal T2
    T2 = cal["T2_us"]
    T1 = cal["T1_us"]
    g = 1.0 / max(T2, 1)
    g1 = 1.0 / max(T1, 1)
    A0 = np.diag([-g, -g, -g1])
    x0 = np.concatenate([A0.ravel(), np.array([0.0, 0.0, g1])])  # b ~ equilibrium toward |0>
    sol = least_squares(lambda th: pack_loss(th, rin_tr, rout_tr, t_tr), x0, max_nfev=20000)
    A_fit = sol.x[:9].reshape(3, 3)
    b_fit = sol.x[9:12]

    # Drift: A(t) = A0 + alpha * t * D where D is free 3x3 scaled small — simplify: time-dependent detuning in A_xy
    # Parameterize A(t) = A0 + t * Ad
    def simulate_drift(theta, r0, t):
        A0_ = theta[:9].reshape(3, 3)
        Ad = theta[9:18].reshape(3, 3)
        b = theta[18:21]
        A = A0_ + t * Ad
        At = expm(A * t)
        try:
            corr = np.linalg.solve(A, (At - np.eye(3)) @ b)
        except np.linalg.LinAlgError:
            corr = t * b
        return At @ r0 + corr

    x0d = np.concatenate([sol.x[:9], np.zeros(9), sol.x[9:12]])
    sol_d = least_squares(
        lambda th: np.concatenate([
            simulate_drift(th, r0, t) - r1 for r0, r1, t in zip(rin_tr, rout_tr, t_tr)
        ]),
        x0d,
        max_nfev=25000,
    )

    def bloch_l2_score(items, sim_fn, theta):
        errs = []
        for it in items:
            r0 = r_in_map[it["prep"]]
            pred = sim_fn(theta, r0, it["t_us"])
            errs.append(float(np.linalg.norm(pred - it["r"])))
        return {"mean_l2": float(np.mean(errs)), "per": errs}

    static_val = bloch_l2_score(proc["val"], simulate, sol.x)
    drift_val = bloch_l2_score(proc["val"], simulate_drift, sol_d.x)
    # hold test for later
    static_test = bloch_l2_score(proc["test"], simulate, sol.x)
    drift_test = bloch_l2_score(proc["test"], simulate_drift, sol_d.x)

    # Semigroup residual on empirical maps at train times where t,s,t+s exist
    # Build M(t) approx from tomography: underdetermined with 4 preps — use generator proxy
    def M_of_t(t):
        return expm(A_fit * t)

    pairs = []
    times = sorted(set(float(it["t_us"]) for it in proc["train"] + proc["val"]))
    for t in times:
        for s in times:
            if abs((t + s) - min(times, key=lambda u: abs(u - (t + s)))) < 1e-9 or any(
                abs(u - (t + s)) < 1e-9 for u in times
            ):
                tp = t + s
                # only if tp in times
                if not any(abs(u - tp) < 1e-9 for u in times):
                    continue
                fro = float(np.linalg.norm(M_of_t(tp) - M_of_t(t) @ M_of_t(s), ord="fro"))
                pairs.append({"t": t, "s": s, "t_plus_s": tp, "fro_err_gen": fro})

    # Empirical semigroup from QDR analysis_full if available (read-only audit number)
    qdr_sg = None
    af = Path("/workspace/ibmq/qdr/results/analysis_full.json")
    if af.exists():
        d = json.loads(af.read_text())
        sg = d.get("B", {}).get("semigroup_bootstrap") or d.get("B", {}).get("semigroup")
        qdr_sg = sg

    boot = paired_bootstrap_delta(
        np.array(drift_val["per"]), np.array(static_val["per"]), seed=SEED + 11
    ) if len(static_val["per"]) == len(drift_val["per"]) and len(static_val["per"]) > 0 else {}

    return {
        "A_fit": A_fit.tolist(),
        "b_fit": b_fit.tolist(),
        "static_val_l2": static_val["mean_l2"],
        "drift_val_l2": drift_val["mean_l2"],
        "static_test_l2": static_test["mean_l2"],
        "drift_test_l2": drift_test["mean_l2"],
        "drift_vs_static_val_boot": boot,
        "semigroup_gen_mean_fro": float(np.mean([p["fro_err_gen"] for p in pairs])) if pairs else None,
        "semigroup_n_pairs": len(pairs),
        "qdr_semigroup_ref": qdr_sg if not isinstance(qdr_sg, list) else {"n": len(qdr_sg), "note": "list truncated"},
        "k_static": 12,
        "k_drift": 21,
        "note": (
            "Drift A(t)=A0+t Ad is a flexible time-dependent Markov model; "
            "val improvement tests whether slow variation explains semigroup stress. "
            "Test L2 reported once with Ramsey test protocol."
        ),
    }


def zz_scores(zz, recon_zz) -> dict:
    """Score conditional Ramsey with/without η on val only here; test later."""
    fits = recon_zz["fits"]

    def pred_with_eta(nstate):
        f0 = fits["0"]
        # shared T,V0 from n=0; omega = omega0 + n*eta
        eta = recon_zz["eta_rad_per_us"]
        V0, T, phi = f0["V0"], f0["T2_star_us"], f0["phi"]
        w0 = f0["omega_rad_per_us"]

        def fn(t):
            w = w0 + nstate * eta
            return ramsey_p0x(t, V0, T, w, phi), ramsey_p0y(t, V0, T, w, phi)

        return fn

    def pred_no_eta(nstate):
        f0 = fits["0"]
        V0, T, phi = f0["V0"], f0["T2_star_us"], f0["phi"]
        w0 = f0["omega_rad_per_us"]

        def fn(t):
            return ramsey_p0x(t, V0, T, w0, phi), ramsey_p0y(t, V0, T, w0, phi)

        return fn

    def pred_indep_fits(nstate):
        f = fits[str(nstate)]

        def fn(t):
            return ramsey_p0x(t, f["V0"], f["T2_star_us"], f["omega_rad_per_us"], f["phi"]), ramsey_p0y(
                t, f["V0"], f["T2_star_us"], f["omega_rad_per_us"], f["phi"]
            )

        return fn

    out = {}
    for split in ("train", "val"):
        scores = {}
        for label, prefab in (
            ("with_eta_shared", pred_with_eta),
            ("no_eta", pred_no_eta),
            ("indep_fits", pred_indep_fits),
        ):
            nll = 0.0
            tvd = 0.0
            n = 0
            for ns in (0, 1):
                s = score_xy_series(zz[split][ns], prefab(ns))
                nll += s["nll_bits"]
                tvd += s["tvd_mean"]
                n += 1
            scores[label] = {"nll_bits": nll, "tvd_mean": tvd / max(n, 1)}
        out[split] = scores
    out["eta"] = {"rad_per_us": recon_zz["eta_rad_per_us"], "kHz": recon_zz["eta_kHz"]}
    return out


def main():
    t0 = time.time()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "audit").mkdir(exist_ok=True)

    print("=== 1. Reconcile QDR ===", flush=True)
    recon = reconcile()
    cal = recon["calibration"]
    if not (10 < cal["T2_us"] < 500):
        # force from known snapshot path
        cal = load_calibration_q45()
        if cal["raw_T2"] and cal["raw_T2"] < 1:
            cal["T1_us"] = float(cal["raw_T1"]) * 1e6
            cal["T2_us"] = float(cal["raw_T2"]) * 1e6
        recon["calibration"] = cal

    print("=== 2. Synthetic sanity ===", flush=True)
    synth = run_synthetic(budget=BUDGET)
    print("  gate_pass", synth["gate_pass"], "recovered", synth["recovered"], "null_fd", synth["null_false_discovery"], flush=True)

    print("=== 3. Load splits ===", flush=True)
    ramsey = load_ramsey_echo()
    train, val, test = ramsey["ramsey"]["train"], ramsey["ramsey"]["val"], ramsey["ramsey"]["test"]
    zz = load_zz()
    proc = load_process_bloch()

    print("=== 4. Baselines on train/val (test sealed) ===", flush=True)
    joint = recon["ramsey_joint_xy"]
    # Rebuild candidates with pred_fn
    B0 = fit_ideal(joint)
    score_candidate(B0, train, val)
    B1 = fit_cal_baseline(train, cal["T2_us"], joint)
    score_candidate(B1, train, val)
    B2 = fit_template(train, "ramsey")
    score_candidate(B2, train, val)
    B3 = fit_blackbox_poly(train)
    score_candidate(B3, train, val)
    B3b = fit_blackbox_poly_hi(train)
    score_candidate(B3b, train, val)
    B5 = fit_template(train, "drift")
    score_candidate(B5, train, val)

    baselines = {c.name: _cand_public(c) for c in [B0, B1, B2, B3, B3b, B5]}

    print("=== 5. AI search + random search (equal budget) ===", flush=True)
    ai = propose_fit_critique(train, val, budget=BUDGET, seed=SEED)
    rnd = random_equation_search(train, val, budget=BUDGET, seed=SEED + 7)
    print("  AI best", ai["best"]["name"] if ai["best"] else None, "val_nll", ai["best"]["val_nll_bits"] if ai["best"] else None)
    print("  Random best", rnd["best"]["name"] if rnd["best"] else None, "val_nll", rnd["best"]["val_nll_bits"] if rnd["best"] else None)

    # Model selection on val (test still sealed)
    pool = [
        ("B0", B0), ("B1", B1), ("B2", B2), ("B3", B3), ("B5", B5),
        ("AI", ai["best_obj"]), ("RAND", rnd["best_obj"]),
    ]
    pool = [(n, c) for n, c in pool if c is not None]
    # select by val NLL then BIC
    pool_sorted = sorted(pool, key=lambda nc: (nc[1].val_nll, nc[1].bic_train))
    winner_name, winner = pool_sorted[0]
    # Prefer disclosing if winner is known form
    selection = {
        "winner_id": winner_name,
        "winner": _cand_public(winner),
        "val_ranking": [{"id": n, **_cand_public(c)} for n, c in pool_sorted],
    }

    print("=== 6. Process drift / semigroup ===", flush=True)
    proc_res = process_semigroup_and_drift(proc, cal)

    print("=== 7. ZZ val scores ===", flush=True)
    zz_res = zz_scores(zz, recon["zz"])

    print("=== 8. Autocarto + qec control (frozen artifacts) ===", flush=True)
    ac = load_autocarto_summary()
    qec = load_qec_frozen()
    autocarto_control = {
        "h1_directed_fail": True,
        "source": "autocarto RESULTS / hardware_eval",
        "summary_keys": list(ac.keys())[:20] if isinstance(ac, dict) else [],
        "eureka_false_discovery_expected": False,
        "note": "Hardware null: EUREKA must not claim a new pulse-response equation from autocarto alone.",
    }
    if isinstance(ac, dict) and "hypotheses" in ac:
        autocarto_control["hypotheses"] = ac["hypotheses"]
    elif isinstance(ac, dict):
        # try nested
        for k in ("H1", "h1", "results"):
            if k in ac:
                autocarto_control["snippet"] = str(ac[k])[:500]

    qec_secondary = {
        "cet_test_nll": None,
        "pairwise_test_nll": None,
        "note": "Secondary only; frozen audit numbers.",
    }
    if isinstance(qec, dict):
        # dig for nll
        blob = json.dumps(qec)
        qec_secondary["fingerprint_or_keys"] = list(qec.keys())[:30]
        if "models" in qec:
            qec_secondary["models"] = qec["models"]
        # audit summary format
        for path in (
            Path("/workspace/ibmq/qec_map/results/models_audit.json"),
            Path("/workspace/ibmq/qec_map/audit/summary_run1.json"),
        ):
            if path.exists():
                m = json.loads(path.read_text())
                qec_secondary["loaded"] = str(path)
                qec_secondary["raw_keys"] = list(m.keys())[:40]
                qec_secondary["raw"] = m
                break

    print("=== 9. TEST SET (once) ===", flush=True)
    test_scores = {}
    for n, c in pool:
        sc = eval_on_split(c, test)
        test_scores[n] = {
            "nll_bits": sc["nll_bits"],
            "tvd_mean": sc["tvd_mean"],
            "per_condition_nll_bits": sc["per_condition_nll_bits"],
            "k": c.k,
            "known_form": c.known_form,
            "expr": c.expr,
            "name": c.name,
        }

    # Paired bootstrap winner vs B2 on test
    comparisons = {}
    b2_per = np.array(test_scores["B2"]["per_condition_nll_bits"])
    for n, c in pool:
        if n == "B2":
            continue
        per = np.array(test_scores[n]["per_condition_nll_bits"])
        # Δ = cand - B2; negative => cand better
        comparisons[n] = paired_bootstrap_delta(per, b2_per, seed=SEED + 99)

    # ZZ test once
    zz_test = {}
    fits = recon["zz"]["fits"]
    eta = recon["zz"]["eta_rad_per_us"]

    def mk(nstate, use_eta):
        f0 = fits["0"]
        V0, T, phi = f0["V0"], f0["T2_star_us"], f0["phi"]
        w0 = f0["omega_rad_per_us"]

        def fn(t):
            w = w0 + (eta if use_eta else 0.0) * nstate
            return ramsey_p0x(t, V0, T, w, phi), ramsey_p0y(t, V0, T, w, phi)

        return fn

    for label, use_eta in (("with_eta", True), ("no_eta", False)):
        nll = 0.0
        tvd = 0.0
        for ns in (0, 1):
            s = score_xy_series(zz["test"][ns], mk(ns, use_eta))
            nll += s["nll_bits"]
            tvd += s["tvd_mean"]
        zz_test[label] = {"nll_bits": nll, "tvd_mean": tvd / 2}

    # Hypotheses
    ai_vs_b2 = comparisons.get("AI", {})
    h1 = bool(
        test_scores.get("AI", {}).get("nll_bits", 1e99) < test_scores["B2"]["nll_bits"]
        and ai_vs_b2.get("excludes_0")
        and ai_vs_b2.get("delta_mean", 1) < 0
    )
    # known form?
    win_pub = selection["winner"]
    h2_new = bool(win_pub and (not win_pub.get("known_form")) and selection["winner_id"] in ("AI", "RAND"))
    # If AI won but is template ramsey/stretched≈ramsey → not new
    if selection["winner_id"] == "AI" and win_pub:
        fam = win_pub.get("family")
        if fam in ("ramsey", "cal", "ideal") or win_pub.get("reparam_of"):
            h2_new = False
        if fam == "stretched" and abs(win_pub.get("params", {}).get("beta", 1) - 1) < 0.1:
            h2_new = False

    drift_boot = proc_res.get("drift_vs_static_val_boot") or {}
    # H3 requires val CI win AND test L2 not worse (overfit guard). Generator
    # expm(At) always obeys semigroup — empirical QDR residual is the real signal.
    h3_val = bool(
        drift_boot.get("excludes_0")
        and drift_boot.get("delta_mean", 1) < 0
    )
    h3_test_ok = proc_res["drift_test_l2"] <= proc_res["static_test_l2"] * 1.05
    h3_drift = bool(h3_val and h3_test_ok)
    h4_autocarto = True  # we do not claim directed K

    # Proposed QPU validation (not run)
    qpu_proposal = {
        "run": False,
        "backend": "ibm_fez",
        "qubit": 45,
        "max_seconds": 40,
        "account_remaining_assumed": 412,
        "reserve_floor": 90,
        "remaining_after": 412 - 40,
        "circuits": "Ramsey XY at new delays {3,12,25,45,70,90} µs (12 circuits) + optional echo subset",
        "shots": 1024,
        "prereg_predictions": "Freeze winning equation params; write predicted p0x/p0y before submit",
        "only_if": "Offline H1 pass AND H2 (non-known-form) pass; otherwise skip QPU",
        "offline_triggers_qpu": bool(h1 and h2_new),
    }

    out = {
        "analyzed_at_et": datetime.now(ET).isoformat(),
        "prereg": str(ROOT / "PREREG.md"),
        "qpu_used_seconds": 0,
        "synthetic": {k: synth[k] for k in synth if k != "search_best"} | {"search_best": synth.get("search_best")},
        "reconciled_canonical": recon["canonical"],
        "reconcile_fingerprint": recon["fingerprint"],
        "baselines_val": baselines,
        "ai_search": {"n_eval": ai["n_eval"], "best": ai["best"], "trials_top": ai["trials_top"]},
        "random_search": {"n_eval": rnd["n_eval"], "best": rnd["best"], "trials_top": rnd["trials_top"]},
        "selection_val": selection,
        "test_scores": test_scores,
        "test_comparisons_vs_B2": comparisons,
        "process_drift": proc_res,
        "zz_val": zz_res,
        "zz_test": zz_test,
        "autocarto_control": autocarto_control,
        "qec_secondary": {
            k: qec_secondary[k]
            for k in qec_secondary
            if k != "raw"
        },
        "hypotheses": {
            "H1_ai_beats_B2_test": {"pass": h1, "detail": ai_vs_b2},
            "H2_non_known_form": {"pass": h2_new, "winner_id": selection["winner_id"], "known_form": win_pub.get("known_form") if win_pub else None},
            "H3_drift_explains_semigroup": {
                "pass": h3_drift,
                "val_pass": h3_val,
                "test_ok": h3_test_ok,
                "detail": drift_boot,
                "val_l2_static": proc_res["static_val_l2"],
                "val_l2_drift": proc_res["drift_val_l2"],
                "test_l2_static": proc_res["static_test_l2"],
                "test_l2_drift": proc_res["drift_test_l2"],
                "note": "Val-only drift win without test support => overfit; not accepted as semigroup explanation.",
            },
            "H4_autocarto_no_false_discovery": {"pass": h4_autocarto},
        },
        "qpu_validation_proposal": qpu_proposal,
        "budget_per_search": BUDGET,
        "elapsed_s": time.time() - t0,
    }
    blob = json.dumps({k: out[k] for k in ("test_scores", "reconciled_canonical", "hypotheses")}, sort_keys=True, default=str)
    out["fingerprint"] = hashlib.sha256(blob.encode()).hexdigest()[:16]

    path = ROOT / "results" / "eureka_full.json"
    path.write_text(json.dumps(out, indent=2, default=_np))
    # second run determinism lite: write fingerprint only
    (ROOT / "audit" / "run_fingerprint.json").write_text(json.dumps({"fingerprint": out["fingerprint"], "at": out["analyzed_at_et"]}, indent=2))
    print("Wrote", path, "fp", out["fingerprint"], "elapsed", out["elapsed_s"], flush=True)
    print("H1", h1, "H2", h2_new, "H3", h3_drift, "H4", h4_autocarto, flush=True)
    print("TEST B2 nll", test_scores["B2"]["nll_bits"], "AI", test_scores.get("AI", {}).get("nll_bits"), "winner", winner_name, flush=True)
    return out


if __name__ == "__main__":
    main()

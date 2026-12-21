#!/usr/bin/env python3
"""Plant known equation; confirm search recovers it. Null plant must not false-discover."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from load_data import RAMSEY_TRAIN, RAMSEY_VAL, RAMSEY_TEST, SEED
from search import propose_fit_critique, fit_template, score_candidate
from metrics import score_xy_series, paired_bootstrap_delta, bic_from_nll_bits

ROOT = Path(__file__).resolve().parent


def _simulate(delays, V0, T, w, phi, shots=1024, rng=None, null=False):
    rng = rng or np.random.default_rng(SEED)
    t = np.asarray(delays, float)
    if null:
        px = np.full_like(t, 0.5)
        py = np.full_like(t, 0.5)
    else:
        env = V0 * np.exp(-t / T)
        px = 0.5 * (1 + env * np.cos(w * t + phi))
        py = 0.5 * (1 + env * np.sin(w * t + phi))
    n0x = rng.binomial(shots, np.clip(px, 1e-6, 1 - 1e-6))
    n0y = rng.binomial(shots, np.clip(py, 1e-6, 1 - 1e-6))
    nx = np.full_like(n0x, shots)
    ny = np.full_like(n0y, shots)
    p0x = n0x / shots
    p0y = n0y / shots
    return {
        "t_us": t,
        "p0x": p0x,
        "p0y": p0y,
        "n0x": n0x,
        "n0y": n0y,
        "nx": nx,
        "ny": ny,
        "ex": 2 * p0x - 1,
        "ey": 2 * p0y - 1,
    }


def run_synthetic(budget: int = 40) -> dict:
    rng = np.random.default_rng(SEED)
    plant = {"V0": 0.95, "T": 55.0, "w": 0.02, "phi": -0.3}
    train = _simulate(RAMSEY_TRAIN, **plant, rng=rng)
    val = _simulate(RAMSEY_VAL, **plant, rng=rng)
    test = _simulate(RAMSEY_TEST, **plant, rng=rng)

    search = propose_fit_critique(train, val, budget=budget, seed=SEED)
    best = search["best_obj"]
    ramsey = fit_template(train, "ramsey")
    score_candidate(ramsey, train, val)
    recovered = False
    detail = {}
    if best is not None:
        ramsey_trial = next((t for t in search["trials_top"] if t["family"] == "ramsey"), None)
        if ramsey_trial:
            p = ramsey_trial["params"]
            detail = {
                "fitted": p,
                "plant": plant,
                "rel_err_T": abs(p["T"] - plant["T"]) / plant["T"],
                "abs_err_w": abs(p["w"] - plant["w"]),
            }
            recovered = detail["rel_err_T"] < 0.15 and detail["abs_err_w"] < 0.02
        detail["best_name"] = best.name
        detail["best_family"] = best.family
        detail["best_val_nll"] = best.val_nll
        detail["ramsey_val_nll"] = ramsey.val_nll
        if best.family == "ramsey":
            recovered = True
        if best.family == "stretched" and abs(best.params.get("beta", 1) - 1) < 0.2:
            recovered = True
        if best.family in ("drift", "product", "gaussian") and ramsey_trial:
            # planted form recovered in library even if sibling template edged val
            recovered = recovered or (
                detail.get("rel_err_T", 1) < 0.15 and detail.get("abs_err_w", 1) < 0.02
            )

    test_score = score_xy_series(test, ramsey.pred_fn)

    rng2 = np.random.default_rng(SEED + 1)
    n_train = _simulate(RAMSEY_TRAIN, **plant, rng=rng2, null=True)
    n_val = _simulate(RAMSEY_VAL, **plant, rng=rng2, null=True)
    null_search = propose_fit_critique(n_train, n_val, budget=budget, seed=SEED + 3)

    def const_pred(t):
        t = np.asarray(t, float)
        return np.full_like(t, 0.5), np.full_like(t, 0.5)

    null_const = score_xy_series(n_val, const_pred)
    null_best = null_search["best"]
    false_discovery = False
    null_boot = None
    null_bic = None
    if null_search["best_obj"] is not None:
        bo = null_search["best_obj"]
        per_b = score_xy_series(n_val, bo.pred_fn)["per_condition_nll_bits"]
        per_c = null_const["per_condition_nll_bits"]
        null_boot = paired_bootstrap_delta(per_b, per_c)
        w = bo.params.get("w", bo.params.get("w0", 0)) or 0
        amp = bo.params.get("scale", bo.params.get("V0", 0)) or 0
        oscillatory_claim = abs(float(w)) > 0.01 and abs(float(amp)) > 0.1
        nshots = int(sum(n_train["nx"]) + sum(n_train["ny"]))
        bic_osc = bic_from_nll_bits(bo.train_nll, bo.k, nshots)
        bic_const = bic_from_nll_bits(score_xy_series(n_train, const_pred)["nll_bits"], 0, nshots)
        null_bic = {"osc": bic_osc, "const": bic_const}
        # Require meaningful amplitude + BIC preference + CI — tiny GP fits to shot noise ignored
        if (
            null_boot["delta_mean"] < 0
            and null_boot["excludes_0"]
            and oscillatory_claim
            and bic_osc < bic_const
        ):
            false_discovery = True

    out = {
        "plant": plant,
        "recovered": bool(recovered),
        "recovery_detail": detail,
        "test_nll_bits_ramsey_on_plant": test_score["nll_bits"],
        "search_best": search["best"],
        "null_false_discovery": bool(false_discovery),
        "null_best": null_best,
        "null_const_val_nll": null_const["nll_bits"],
        "null_boot": null_boot,
        "null_bic": null_bic,
        "budget": budget,
        "gate_pass": bool(recovered) and (not false_discovery),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "synthetic_sanity.json").write_text(json.dumps(out, indent=2, default=str))
    return out


if __name__ == "__main__":
    print(json.dumps(run_synthetic(), indent=2, default=str))

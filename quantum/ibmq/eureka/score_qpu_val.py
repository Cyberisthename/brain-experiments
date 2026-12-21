#!/usr/bin/env python3
"""ONE-SHOT score of EUREKA QPU validation against frozen predictions. Do not refit."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from metrics import binomial_nll_bits, holm, paired_bootstrap_delta, tvd_bernoulli, N_BOOT, SEED

ET = ZoneInfo("America/New_York")
NEW = [3.0, 12.0, 25.0, 45.0, 70.0, 90.0]
ANCHORS = [0.0, 40.0]
PRED = ROOT / "models/qpu_val_predictions_frozen.json"
COUNTS = ROOT / "data/counts_eureka_qpu_val.json"
JOB = ROOT / "data/job_eureka_qpu_val.json"
EXPECTED_PRED_HASH = "893e48eb58f273a3dbecfdbe75615cfc8403204617c3013cc4c4e81aba9ace4a"


def n0_from_counts(c: dict, basis: str) -> tuple[int, int]:
    """Return (n0, n) for P(meas=0) in X/Y after H/SdgH. Bitstring '0'/'1' with qubit0 leftmost."""
    n0 = int(c.get("0", 0))
    n1 = int(c.get("1", 0))
    # also tolerate longer
    for k, v in c.items():
        if k in ("0", "1"):
            continue
        if k.endswith("0") or k[0] == "0":
            # already counted via normalize; skip extras carefully
            pass
    n = n0 + n1
    if n == 0:
        # sum all
        total = sum(int(v) for v in c.values())
        # prefer keys ending with 0 as n0 if 2-bit etc — our normalize makes '0'/'1'
        n0 = int(c.get("0", 0))
        n = total if total else 0
    return n0, n if n else (n0 + int(c.get("1", 0)))


def load_series(counts: dict, delays: list[float]) -> dict:
    t_us, n0x, nx, n0y, ny, p0x, p0y = [], [], [], [], [], [], []
    for t in delays:
        cx = counts[f"ramsey_X_t{t:g}_qpuval"]
        cy = counts[f"ramsey_Y_t{t:g}_qpuval"]
        a0, an = n0_from_counts(cx, "X")
        b0, bn = n0_from_counts(cy, "Y")
        t_us.append(t)
        n0x.append(a0); nx.append(an)
        n0y.append(b0); ny.append(bn)
        p0x.append(a0 / an if an else 0.5)
        p0y.append(b0 / bn if bn else 0.5)
    return {
        "t_us": np.array(t_us, float),
        "n0x": np.array(n0x, float),
        "nx": np.array(nx, float),
        "n0y": np.array(n0y, float),
        "ny": np.array(ny, float),
        "p0x": np.array(p0x, float),
        "p0y": np.array(p0y, float),
    }


def score_model(series: dict, pred_by_t: dict) -> dict:
    t = series["t_us"]
    px = np.array([pred_by_t[f"{tt:g}"]["p0x"] for tt in t], float)
    py = np.array([pred_by_t[f"{tt:g}"]["p0y"] for tt in t], float)
    nll = binomial_nll_bits(series["n0x"], series["nx"], px) + binomial_nll_bits(
        series["n0y"], series["ny"], py
    )
    tvd = 0.5 * (tvd_bernoulli(series["p0x"], px) + tvd_bernoulli(series["p0y"], py))
    per = []
    for i in range(len(t)):
        ni = binomial_nll_bits(
            np.array([series["n0x"][i]]), np.array([series["nx"][i]]), np.array([px[i]])
        ) + binomial_nll_bits(
            np.array([series["n0y"][i]]), np.array([series["ny"][i]]), np.array([py[i]])
        )
        per.append(float(ni))
    return {
        "nll_bits": float(nll),
        "tvd_mean": float(tvd),
        "per_condition_nll_bits": per,
        "n_shots": int(np.sum(series["nx"]) + np.sum(series["ny"])),
        "pred_p0x": px.tolist(),
        "pred_p0y": py.tolist(),
        "emp_p0x": series["p0x"].tolist(),
        "emp_p0y": series["p0y"].tolist(),
    }


def bootstrap_p_two_sided(losses_a, losses_b, n_boot=N_BOOT, seed=SEED) -> float:
    """Two-sided p for H0: mean(a-b)=0 via paired bootstrap."""
    a = np.asarray(losses_a, float)
    b = np.asarray(losses_b, float)
    rng = np.random.default_rng(seed)
    n = len(a)
    d0 = float(np.mean(a - b))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(np.mean((a - b)[idx]))
    # two-sided: fraction of boots as or more extreme than 0 relative to observed? 
    # Use: p = 2 * min( frac(boots>=0), frac(boots<=0) ) clipped — common for CI-style
    # Better: percentile method — if CI excludes 0, significant. For Holm need p-values:
    # p = 2 * min(mean(boots >= 0), mean(boots <= 0))
    p = 2.0 * min(float(np.mean(boots >= 0)), float(np.mean(boots <= 0)))
    return float(min(max(p, 1.0 / (n_boot + 1)), 1.0)), float(d0)


def main():
    pred = json.loads(PRED.read_text())
    ph = pred["predictions_only_sha256"]
    # recompute
    models = pred["models"]
    pred_only = {k: models[k]["by_delay_us"] for k in sorted(models)}
    recomputed = hashlib.sha256(
        json.dumps(pred_only, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if ph != EXPECTED_PRED_HASH or recomputed != ph:
        print("ABORT: frozen prediction hash mismatch", ph, recomputed, EXPECTED_PRED_HASH)
        sys.exit(4)

    counts = json.loads(COUNTS.read_text())
    job = json.loads(JOB.read_text())
    series_new = load_series(counts, NEW)
    series_anc = load_series(counts, ANCHORS)

    scores_new = {}
    for name, m in models.items():
        scores_new[name] = score_model(series_new, m["by_delay_us"])

    scores_anc = {}
    for name, m in models.items():
        scores_anc[name] = score_model(series_anc, m["by_delay_us"])

    b2_per = scores_new["B2_fitted_ramsey"]["per_condition_nll_bits"]
    comparisons = {}
    pvals = []
    names_for_holm = []
    for name in ["B0_ideal", "B1_cal_T2", "AI_val_winner_product", "RAND_winner",
                 "B5c_drift_continues", "B5r_freq_recentered"]:
        per = scores_new[name]["per_condition_nll_bits"]
        boot = paired_bootstrap_delta(per, b2_per)
        p, d0 = bootstrap_p_two_sided(per, b2_per)
        comparisons[name] = {
            "delta_nll_vs_B2_mean": boot["delta_mean"],  # negative => better than B2
            "ci95": boot["ci95"],
            "excludes_0": boot["excludes_0"],
            "bootstrap_p_two_sided": p,
            "nll_bits": scores_new[name]["nll_bits"],
            "beats_B2_point": scores_new[name]["nll_bits"] < scores_new["B2_fitted_ramsey"]["nll_bits"],
        }
        pvals.append(p)
        names_for_holm.append(name)

    adj = holm(pvals)
    for i, name in enumerate(names_for_holm):
        comparisons[name]["holm_p"] = adj[i]
        comparisons[name]["holm_sig_0.05"] = adj[i] < 0.05

    ranking = sorted(scores_new.items(), key=lambda kv: kv[1]["nll_bits"])
    ranking_table = [
        {"rank": i + 1, "model": n, "nll_bits": s["nll_bits"], "tvd_mean": s["tvd_mean"]}
        for i, (n, s) in enumerate(ranking)
    ]

    b5c_beats = comparisons["B5c_drift_continues"]["beats_B2_point"]
    b5c_sig = comparisons["B5c_drift_continues"]["excludes_0"] and b5c_beats

    out = {
        "scored_at_et": datetime.now(ET).isoformat(),
        "predictions_only_sha256": ph,
        "job_id": job["job_id"],
        "qpu_seconds_used": job["qpu_seconds_used_this_job"],
        "remaining_after": job["remaining_after"],
        "wall_clock_gap_seconds_at_submit": job.get("wall_clock_gap_seconds_at_submit"),
        "delays_new_us": NEW,
        "delays_anchor_us": ANCHORS,
        "empirical_new": {
            "t_us": NEW,
            "p0x": series_new["p0x"].tolist(),
            "p0y": series_new["p0y"].tolist(),
            "nx": series_new["nx"].tolist(),
            "ny": series_new["ny"].tolist(),
        },
        "empirical_anchors": {
            "t_us": ANCHORS,
            "p0x": series_anc["p0x"].tolist(),
            "p0y": series_anc["p0y"].tolist(),
        },
        "scores_new": {k: {kk: vv for kk, vv in v.items() if kk not in ("pred_p0x", "pred_p0y")}
                       for k, v in scores_new.items()},
        "scores_anchors": {k: {"nll_bits": v["nll_bits"], "tvd_mean": v["tvd_mean"],
                               "emp_p0x": v["emp_p0x"], "emp_p0y": v["emp_p0y"]}
                           for k, v in scores_anc.items()},
        "comparisons_vs_B2": comparisons,
        "ranking": ranking_table,
        "drift_beats_B2_on_new_delays": {
            "B5c_point_better": b5c_beats,
            "B5c_CI_excludes_0": comparisons["B5c_drift_continues"]["excludes_0"],
            "B5c_holm_sig": comparisons["B5c_drift_continues"]["holm_sig_0.05"],
            "B5c_claim_win": b5c_sig and comparisons["B5c_drift_continues"]["holm_sig_0.05"],
            "B5r_point_better": comparisons["B5r_freq_recentered"]["beats_B2_point"],
            "B5r_CI_excludes_0": comparisons["B5r_freq_recentered"]["excludes_0"],
        },
        "n_boot": N_BOOT,
        "seed": SEED,
    }
    out_path = ROOT / "results/qpu_val_score.json"
    out_path.write_text(json.dumps(out, indent=2))
    (ROOT / "share/qpu_val_score.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"ranking": ranking_table, "drift": out["drift_beats_B2_on_new_delays"],
                      "qpu_s": out["qpu_seconds_used"], "rem": out["remaining_after"],
                      "comparisons": {k: {"d": v["delta_nll_vs_B2_mean"], "ci": v["ci95"],
                                          "holm": v["holm_p"]} for k, v in comparisons.items()}},
                     indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""FROZEN A2 analysis — written before Block A submit. Do not edit after counts land."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
ET = ZoneInfo("America/New_York")
ANCHORS = [0.0, 20.0, 40.0, 60.0]
HELD_OUT = [8.0, 15.0, 35.0, 50.0, 75.0, 95.0]
SCRIPT_PATH = Path(__file__).resolve()


def script_sha256() -> str:
    return hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest()


def n0_n(counts: dict) -> tuple[int, int]:
    n0 = int(counts.get("0", 0))
    n1 = int(counts.get("1", 0))
    n = n0 + n1
    if n == 0:
        n = sum(int(v) for v in counts.values())
        n0 = int(counts.get("0", 0))
    return n0, n


def load_block(tag: str) -> dict:
    path = DATA / f"counts_recal_{tag[-1] if tag.startswith('recal') else tag}.json"
    # accept tag 'A'/'B'
    if tag in ("A", "B"):
        path = DATA / f"counts_recal_{tag}.json"
        suffix = f"recal{tag}"
    else:
        suffix = tag
    counts = json.loads(path.read_text())
    rows = []
    for t in ANCHORS + HELD_OUT:
        role = "anchor" if t in ANCHORS else "held"
        cx = counts[f"ramsey_X_t{t:g}_{suffix}"]
        cy = counts[f"ramsey_Y_t{t:g}_{suffix}"]
        n0x, nx = n0_n(cx)
        n0y, ny = n0_n(cy)
        rows.append(
            {
                "t_us": t,
                "role": role,
                "n0x": n0x,
                "nx": nx,
                "n0y": n0y,
                "ny": ny,
                "p0x": n0x / nx if nx else 0.5,
                "p0y": n0y / ny if ny else 0.5,
            }
        )
    return {"suffix": suffix, "rows": rows}


def model(p, t):
    V, T2, w, phi = p
    e = V * np.exp(-np.asarray(t, float) / T2)
    px = 0.5 * (1 + e * np.cos(w * t + phi))
    py = 0.5 * (1 + e * np.sin(w * t + phi))
    return px, py


def fit_joint(rows, mask=None):
    t = np.array([r["t_us"] for r in rows], float)
    px = np.array([r["p0x"] for r in rows], float)
    py = np.array([r["p0y"] for r in rows], float)
    if mask is not None:
        t, px, py = t[mask], px[mask], py[mask]
    best = None
    for w0 in np.linspace(-0.04, 0.04, 17):
        r = least_squares(
            lambda p: np.r_[model(p, t)[0] - px, model(p, t)[1] - py],
            [0.95, 80.0, w0, 0.0],
            bounds=([0.0, 1.0, -0.25, -np.pi], [1.25, 1e4, 0.25, np.pi]),
        )
        if best is None or r.cost < best.cost:
            best = r
    J = best.jac
    dof = max(1, len(t) * 2 - 4)
    cov = np.linalg.pinv(J.T @ J) * 2 * best.cost / dof
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    p = best.x
    return {
        "V0": float(p[0]),
        "T2_us": float(p[1]),
        "omega_rad_us": float(p[2]),
        "phi": float(p[3]),
        "freq_kHz": float(p[2] / (2 * np.pi) * 1e3),
        "se": {
            "V0": float(se[0]),
            "T2_us": float(se[1]),
            "omega_rad_us": float(se[2]),
            "phi": float(se[3]),
            "freq_kHz": float(se[2] / (2 * np.pi) * 1e3),
        },
        "cost": float(best.cost),
        "n_points": int(len(t)),
    }


def fit_anchor_omega_phi(rows, V0, T2):
    anc = [r for r in rows if r["role"] == "anchor"]
    t = np.array([r["t_us"] for r in anc], float)
    px = np.array([r["p0x"] for r in anc], float)
    py = np.array([r["p0y"] for r in anc], float)
    best = None
    for w0 in np.linspace(-0.04, 0.04, 17):
        r = least_squares(
            lambda q: np.r_[
                model([V0, T2, q[0], q[1]], t)[0] - px,
                model([V0, T2, q[0], q[1]], t)[1] - py,
            ],
            [w0, 0.0],
            bounds=([-0.25, -np.pi], [0.25, np.pi]),
        )
        if best is None or r.cost < best.cost:
            best = r
    return {"omega_rad_us": float(best.x[0]), "phi": float(best.x[1]), "cost": float(best.cost)}


def score_held(rows, params):
    held = [r for r in rows if r["role"] == "held"]
    t = np.array([r["t_us"] for r in held], float)
    px = np.array([r["p0x"] for r in held], float)
    py = np.array([r["p0y"] for r in held], float)
    n0x = np.array([r["n0x"] for r in held], float)
    nx = np.array([r["nx"] for r in held], float)
    n0y = np.array([r["n0y"] for r in held], float)
    ny = np.array([r["ny"] for r in held], float)
    p = [params["V0"], params["T2_us"], params["omega_rad_us"], params["phi"]]
    mx, my = model(p, t)
    # clip for NLL
    eps = 1e-9
    mx = np.clip(mx, eps, 1 - eps)
    my = np.clip(my, eps, 1 - eps)
    nll = float(
        -(
            np.sum(n0x * np.log2(mx) + (nx - n0x) * np.log2(1 - mx))
            + np.sum(n0y * np.log2(my) + (ny - n0y) * np.log2(1 - my))
        )
    )
    tvd = float(0.5 * (np.mean(np.abs(mx - px)) + np.mean(np.abs(my - py))))
    return {"held_nll_bits": nll, "held_tvd": tvd, "per_t": [
        {"t_us": float(tt), "p0x": float(a), "p0y": float(b), "mx": float(c), "my": float(d)}
        for tt, a, b, c, d in zip(t, px, py, mx, my)
    ]}


def main():
    sha = script_sha256()
    blkA = load_block("A")
    blkB = load_block("B")
    fitA = fit_joint(blkA["rows"])
    fitB = fit_joint(blkB["rows"])

    # anchor re-anchor within block (keep own V0,T2)
    ancA = fit_anchor_omega_phi(blkA["rows"], fitA["V0"], fitA["T2_us"])
    ancB = fit_anchor_omega_phi(blkB["rows"], fitB["V0"], fitB["T2_us"])
    reA = {**fitA, "omega_rad_us": ancA["omega_rad_us"], "phi": ancA["phi"],
           "freq_kHz": ancA["omega_rad_us"] / (2 * np.pi) * 1e3}
    reB = {**fitB, "omega_rad_us": ancB["omega_rad_us"], "phi": ancB["phi"],
           "freq_kHz": ancB["omega_rad_us"] / (2 * np.pi) * 1e3}

    # cross: score B held with A full params; B held with A-V0/T2 + B-anchor ωφ; etc.
    scores = {
        "B_held_with_A_full": score_held(blkB["rows"], fitA),
        "B_held_with_B_full_ceiling": score_held(blkB["rows"], fitB),
        "B_held_reanchor_own_VT2": score_held(blkB["rows"], reB),
        "B_held_reanchor_keep_A_VT2": score_held(
            blkB["rows"],
            {
                "V0": fitA["V0"],
                "T2_us": fitA["T2_us"],
                "omega_rad_us": ancB["omega_rad_us"],
                "phi": ancB["phi"],
            },
        ),
        "A_held_with_B_full": score_held(blkA["rows"], fitB),
        "A_held_with_A_full_ceiling": score_held(blkA["rows"], fitA),
        "A_held_reanchor_own_VT2": score_held(blkA["rows"], reA),
        "A_held_reanchor_keep_B_VT2": score_held(
            blkA["rows"],
            {
                "V0": fitB["V0"],
                "T2_us": fitB["T2_us"],
                "omega_rad_us": ancA["omega_rad_us"],
                "phi": ancA["phi"],
            },
        ),
    }

    # H-A2.1
    dw = abs(fitA["omega_rad_us"] - fitB["omega_rad_us"])
    se = np.sqrt(fitA["se"]["omega_rad_us"] ** 2 + fitB["se"]["omega_rad_us"] ** 2)
    h1 = bool(dw > 2 * se)

    # H-A2.2 primary: B held, frozen A vs re-anchored keep A V0/T2
    tvd_frozen = scores["B_held_with_A_full"]["held_tvd"]
    tvd_re = scores["B_held_reanchor_keep_A_VT2"]["held_tvd"]
    h2 = bool(tvd_re < 0.5 * tvd_frozen and tvd_re <= 0.06)

    wait = {}
    wp = DATA / "recal_wait.json"
    if wp.exists():
        wait = json.loads(wp.read_text())
    crossed = bool(wait.get("recalibration_boundary_crossed"))
    # H-A2.3: if no boundary, expect H1 null; unexpected if H1 True without boundary
    if not crossed:
        h3_status = "PASS_expected_null" if not h1 else "FAIL_unexpected_drift_same_epoch"
    else:
        h3_status = "BOUNDARY_CROSSED_h1_is_primary"

    jobA = json.loads((DATA / "job_recal_A.json").read_text()) if (DATA / "job_recal_A.json").exists() else {}
    jobB = json.loads((DATA / "job_recal_B.json").read_text()) if (DATA / "job_recal_B.json").exists() else {}
    used = int(jobA.get("qpu_seconds_used_this_job") or 0) + int(jobB.get("qpu_seconds_used_this_job") or 0)
    rem = jobB.get("remaining_after", jobA.get("remaining_after"))

    out = {
        "amendment": "A2",
        "analyzed_et": datetime.now(ET).isoformat(),
        "analyze_script_sha256": sha,
        "anchors": ANCHORS,
        "held_out": HELD_OUT,
        "fit_A": fitA,
        "fit_B": fitB,
        "anchor_refit_A": ancA,
        "anchor_refit_B": ancB,
        "scores": scores,
        "hypotheses": {
            "H_A2_1_detuning_shift": {
                "pass": h1,
                "delta_omega": dw,
                "two_sigma": 2 * se,
                "freq_A_kHz": fitA["freq_kHz"],
                "freq_B_kHz": fitB["freq_kHz"],
                "delta_freq_kHz": abs(fitA["freq_kHz"] - fitB["freq_kHz"]),
            },
            "H_A2_2_reanchor_restores_TVD": {
                "pass": h2,
                "tvd_frozen_cross": tvd_frozen,
                "tvd_reanchored": tvd_re,
                "rule": "tvd_re < 0.5*tvd_frozen AND tvd_re <= 0.06",
            },
            "H_A2_3_boundary_context": {
                "status": h3_status,
                "recalibration_boundary_crossed": crossed,
                "wait": wait,
            },
        },
        "usage": {
            "qpu_seconds_used_total": used,
            "remaining_after": rem,
            "job_A": {k: jobA.get(k) for k in ("job_id", "qpu_seconds_used_this_job", "calibration_last_update", "submitted_et", "completed_et")},
            "job_B": {k: jobB.get(k) for k in ("job_id", "qpu_seconds_used_this_job", "calibration_last_update", "submitted_et", "completed_et")},
        },
        "T2_us": {"A": fitA["T2_us"], "B": fitB["T2_us"]},
        "detuning_kHz": {"A": fitA["freq_kHz"], "B": fitB["freq_kHz"]},
    }
    out_path = RESULTS / "recal_followup.json"
    out_path.write_text(json.dumps(out, indent=2))
    (ROOT / "share" / "recal_followup.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({
        "script_sha256": sha,
        "H_A2_1": h1,
        "H_A2_2": h2,
        "H_A2_3": h3_status,
        "freq_A_kHz": fitA["freq_kHz"],
        "freq_B_kHz": fitB["freq_kHz"],
        "T2_A": fitA["T2_us"],
        "T2_B": fitB["T2_us"],
        "tvd_frozen": tvd_frozen,
        "tvd_re": tvd_re,
        "used_s": used,
        "remaining": rem,
        "boundary": crossed,
    }, indent=2))


if __name__ == "__main__":
    main()

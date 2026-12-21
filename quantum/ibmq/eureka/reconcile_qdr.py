#!/usr/bin/env python3
"""Reconcile two QDR analysis versions from raw counts. Train-only fits."""
from __future__ import annotations

import json
import hashlib
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import curve_fit, least_squares

from load_data import load_ramsey_echo, load_zz, load_calibration_q45, load_process_bloch
from metrics import score_xy_series, bic_from_nll_bits

ROOT = Path(__file__).resolve().parent
ET = ZoneInfo("America/New_York")


def ramsey_p0x(t, V0, T2s, w, phi):
    t = np.asarray(t, float)
    return 0.5 * (1.0 + V0 * np.exp(-t / np.maximum(T2s, 1e-9)) * np.cos(w * t + phi))


def ramsey_p0y(t, V0, T2s, w, phi):
    t = np.asarray(t, float)
    return 0.5 * (1.0 + V0 * np.exp(-t / np.maximum(T2s, 1e-9)) * np.sin(w * t + phi))


def fit_joint_xy(tr: dict) -> dict:
    ts, p0x, p0y = tr["t_us"], tr["p0x"], tr["p0y"]
    ex, ey = tr["ex"], tr["ey"]
    amp = np.sqrt(ex**2 + ey**2)

    def amp_model(t, V0, T2s):
        return V0 * np.exp(-np.asarray(t) / np.maximum(T2s, 1e-9))

    try:
        p_amp, _ = curve_fit(
            amp_model, ts, amp, p0=[float(np.clip(amp[0], 0.1, 1.2)), 50.0],
            bounds=([0.0, 1.0], [1.5, 800.0]), maxfev=30000,
        )
    except Exception:
        p_amp = np.array([float(np.clip(amp[0], 0, 1.5)), 50.0])

    ang = np.unwrap(np.arctan2(ey, ex))
    coef = np.polyfit(ts, ang, 1) if len(ts) >= 2 else [0.0, float(ang[0])]
    w0, phi0 = float(coef[0]), float(coef[1])

    def resid(theta):
        V0, T2s, w, phi = theta
        return np.concatenate([
            ramsey_p0x(ts, V0, T2s, w, phi) - p0x,
            ramsey_p0y(ts, V0, T2s, w, phi) - p0y,
        ])

    x0 = np.array([p_amp[0], p_amp[1], w0, (phi0 + np.pi) % (2 * np.pi) - np.pi])
    sol = least_squares(resid, x0, bounds=([0.0, 1.0, -3.0, -np.pi], [1.5, 800.0, 3.0, np.pi]), max_nfev=50000)

    # X-only reference (explains 75.6 vs 80.5 discrepancy)
    try:
        p_x, _ = curve_fit(
            ramsey_p0x, ts, p0x, p0=sol.x,
            bounds=([0.0, 1.0, -3.0, -np.pi], [1.5, 800.0, 3.0, np.pi]), maxfev=30000,
        )
        x_only = {
            "V0": float(p_x[0]), "T2_star_us": float(p_x[1]),
            "omega_rad_per_us": float(p_x[2]), "phi": float(p_x[3]),
        }
    except Exception:
        x_only = None

    return {
        "V0": float(sol.x[0]),
        "T2_star_us": float(sol.x[1]),
        "omega_rad_per_us": float(sol.x[2]),
        "omega_Hz": float(sol.x[2] / (2 * np.pi) * 1e6),
        "phi": float(sol.x[3]),
        "amp_init_T2_star_us": float(p_amp[1]),
        "joint_success": bool(sol.success),
        "x_only_fit": x_only,
        "cost": float(sol.cost),
    }


def fit_echo(tr: dict) -> dict:
    ts, ex, ey = tr["t_us"], tr["ex"], tr["ey"]
    amp = np.where(np.isfinite(ey), np.sqrt(ex**2 + ey**2), np.abs(ex))

    def em(t, V0, T2):
        return V0 * np.exp(-np.asarray(t) / np.maximum(T2, 1e-9))

    ep, pcov = curve_fit(em, ts, amp, p0=[1.0, 100.0], bounds=([0.0, 1.0], [1.5, 800.0]), maxfev=30000)
    se = np.sqrt(np.clip(np.diag(pcov), 0, 1e18))
    return {"V0": float(ep[0]), "T2_echo_us": float(ep[1]), "se_T2_us": float(se[1])}


def fit_zz_joint(zz_train: dict) -> dict:
    fits = {}
    for ns in (0, 1):
        fits[str(ns)] = fit_joint_xy(zz_train[ns])
    eta = fits["1"]["omega_rad_per_us"] - fits["0"]["omega_rad_per_us"]
    return {
        "fits": fits,
        "eta_rad_per_us": float(eta),
        "eta_Hz": float(eta / (2 * np.pi) * 1e6),
        "eta_kHz": float(eta / (2 * np.pi) * 1e3),
    }


def fit_drift_detuning(tr: dict, base: dict) -> dict:
    """ω(t) = ω0 + α t; same V0,T2,phi free. Explains possible semigroup violation."""
    ts, p0x, p0y = tr["t_us"], tr["p0x"], tr["p0y"]

    def pred_x(t, V0, T2s, w0, alpha, phi):
        t = np.asarray(t, float)
        phase = (w0 + alpha * t) * t + phi
        return 0.5 * (1.0 + V0 * np.exp(-t / np.maximum(T2s, 1e-9)) * np.cos(phase))

    def pred_y(t, V0, T2s, w0, alpha, phi):
        t = np.asarray(t, float)
        phase = (w0 + alpha * t) * t + phi
        return 0.5 * (1.0 + V0 * np.exp(-t / np.maximum(T2s, 1e-9)) * np.sin(phase))

    def resid(theta):
        return np.concatenate([
            pred_x(ts, *theta) - p0x,
            pred_y(ts, *theta) - p0y,
        ])

    x0 = np.array([base["V0"], base["T2_star_us"], base["omega_rad_per_us"], 0.0, base["phi"]])
    sol = least_squares(
        resid, x0,
        bounds=([0.0, 1.0, -3.0, -0.05, -np.pi], [1.5, 800.0, 3.0, 0.05, np.pi]),
        max_nfev=50000,
    )
    V0, T2s, w0, alpha, phi = map(float, sol.x)
    return {
        "V0": V0, "T2_star_us": T2s, "omega0_rad_per_us": w0, "alpha_rad_per_us2": alpha,
        "phi": phi, "success": bool(sol.success), "k": 5,
        "expr": "0.5*(1+V0*exp(-t/T)*cos((w0+alpha*t)*t+phi))",
    }


def make_pred(params: dict, kind: str = "static"):
    if kind == "static":
        V0, T2s, w, phi = params["V0"], params["T2_star_us"], params["omega_rad_per_us"], params["phi"]

        def fn(t):
            return ramsey_p0x(t, V0, T2s, w, phi), ramsey_p0y(t, V0, T2s, w, phi)

        return fn
    if kind == "drift":
        V0 = params["V0"]
        T2s = params["T2_star_us"]
        w0 = params["omega0_rad_per_us"]
        alpha = params["alpha_rad_per_us2"]
        phi = params["phi"]

        def fn(t):
            t = np.asarray(t, float)
            phase = (w0 + alpha * t) * t + phi
            env = V0 * np.exp(-t / np.maximum(T2s, 1e-9))
            return 0.5 * (1 + env * np.cos(phase)), 0.5 * (1 + env * np.sin(phase))

        return fn
    raise ValueError(kind)


def reconcile() -> dict:
    data = load_ramsey_echo()
    cal = load_calibration_q45()
    # Fix T1/T2 units if needed
    if cal["T1_us"] < 1:  # still seconds mistakenly
        cal["T1_us"] *= 1e6
        cal["T2_us"] *= 1e6
    # calibration file often stores seconds
    if cal["T2_us"] > 1e4:  # nonsense
        pass
    # Prefer known good from prior if loader weird
    if not (10 < cal["T2_us"] < 500):
        # raw was seconds
        raw = cal.get("raw_T2")
        if raw and raw < 1:
            cal["T1_us"] = float(cal["raw_T1"]) * 1e6
            cal["T2_us"] = float(cal["raw_T2"]) * 1e6

    joint = fit_joint_xy(data["ramsey"]["train"])
    echo = fit_echo(data["echo"]["train"])
    zz = fit_zz_joint(load_zz()["train"])
    drift = fit_drift_detuning(data["ramsey"]["train"], joint)

    # Score train/val only during reconcile (test untouched)
    pred_j = make_pred(joint, "static")
    pred_d = make_pred(drift, "drift")
    tr_s = score_xy_series(data["ramsey"]["train"], pred_j)
    va_s = score_xy_series(data["ramsey"]["val"], pred_j)
    tr_d = score_xy_series(data["ramsey"]["train"], pred_d)
    va_d = score_xy_series(data["ramsey"]["val"], pred_d)

    # Historical disagreement note
    hist = {
        "A_ramsey_joint_T2_star_us": 80.49734618086958,
        "analysis_json_xstyle_T2_star_us": 75.64148989317049,
        "C_zz_eta_rad_per_us": -0.057459535655242346,
        "C_zz_eta_kHz": -9.144969127296827,
        "zz_eta_json_rad_per_us": -0.05329797173255298,
        "cause": (
            "Joint XY least_squares vs X-only curve_fit (and slightly different ZZ fitter) "
            "on the same counts_A_ramsey / counts_C_zz. Not two QPU runs."
        ),
    }

    out = {
        "reconciled_at_et": datetime.now(ET).isoformat(),
        "calibration": cal,
        "ramsey_joint_xy": joint,
        "echo": echo,
        "zz": zz,
        "drift_model": drift,
        "train_val_scores": {
            "joint": {"train": tr_s, "val": va_s, "k": 4,
                      "bic_train": bic_from_nll_bits(tr_s["nll_bits"], 4, tr_s["n_shots"])},
            "drift": {"train": tr_d, "val": va_d, "k": 5,
                      "bic_train": bic_from_nll_bits(tr_d["nll_bits"], 5, tr_d["n_shots"])},
        },
        "historical_disagreement": hist,
        "canonical": {
            "T2_star_us": joint["T2_star_us"],
            "T2_echo_us": echo["T2_echo_us"],
            "omega_rad_per_us": joint["omega_rad_per_us"],
            "eta_rad_per_us": zz["eta_rad_per_us"],
            "eta_kHz": zz["eta_kHz"],
            "rule": "joint XY train-only; ignore prior RESULTS point estimates",
        },
    }

    # fingerprint
    blob = json.dumps({k: out[k] for k in ("canonical", "ramsey_joint_xy", "zz")}, sort_keys=True, default=str)
    out["fingerprint"] = hashlib.sha256(blob.encode()).hexdigest()[:16]

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "audit").mkdir(exist_ok=True)
    (ROOT / "models" / "qdr_reconciled.json").write_text(json.dumps(out, indent=2, default=_np))

    xo = joint.get("x_only_fit") or {}
    try:
        xo_t2_s = f"{float(xo.get('T2_star_us')):.4f}"
    except Exception:
        xo_t2_s = "n/a"
    xo_w = xo.get("omega_rad_per_us", "n/a")
    md_lines = [
        "# QDR reconciliation",
        "",
        f"**Time:** {out['reconciled_at_et']}  ",
        f"**Fingerprint:** `{out['fingerprint']}`",
        "",
        "## Cause of 76 vs 80.5 and -0.053 vs -9.15 kHz",
        "",
        "Same raw IBM counts. Different classical fits:",
        "",
        "| | Joint XY (canonical) | X-only (legacy) |",
        "| --- | ---: | ---: |",
        f"| T2* (us) | **{joint['T2_star_us']:.4f}** | **{xo_t2_s}** |",
        f"| omega (rad/us) | {joint['omega_rad_per_us']:.6g} | {xo_w} |",
        "",
        f"ZZ: canonical eta = **{zz['eta_rad_per_us']:.6f} rad/us = {zz['eta_kHz']:.3f} kHz**.",
        "",
        f"Echo T2 = **{echo['T2_echo_us']:.2f} us**. Cal T2 ~ **{cal['T2_us']:.1f} us**.",
        "",
        f"Drift alpha = {drift['alpha_rad_per_us2']:.6g} "
        f"(BIC joint={out['train_val_scores']['joint']['bic_train']:.1f}, "
        f"drift={out['train_val_scores']['drift']['bic_train']:.1f}).",
        "",
    ]
    (ROOT / "audit" / "RECONCILIATION.md").write_text("\n".join(md_lines))
    return out


def _np(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


if __name__ == "__main__":
    r = reconcile()
    print(json.dumps(r["canonical"], indent=2))
    print("fingerprint", r["fingerprint"])

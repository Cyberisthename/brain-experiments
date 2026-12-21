#!/usr/bin/env python3
"""Part A only: Ramsey/echo analysis. No QPU. Does not touch collect_qdr.py / job B."""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
from scipy.optimize import curve_fit, least_squares

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RES = ROOT / "results"
FIGS = ROOT / "figs"
SHARE = ROOT / "share"
for p in (RES, FIGS):
    p.mkdir(parents=True, exist_ok=True)

ET = ZoneInfo("America/New_York")
SEED = 20261103
SHOTS = 1024
TRAIN_US = np.array([0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0])
HELD_US = np.array([7.0, 30.0, 60.0, 100.0])
QUBIT = 45
N_BOOT = 2000


def now_et() -> str:
    return datetime.now(ET).isoformat()


def p0_from_counts(counts: dict) -> float:
    total = sum(counts.values())
    if total == 0:
        return float("nan")
    n0 = sum(v for k, v in counts.items() if str(k)[0] == "0")
    return n0 / total


def load_series(counts: dict, kind: str):
    """Build train/held arrays of t, p0x, p0y, n0x, n_shots from counts dict."""
    by = {}
    for cid, c in counts.items():
        if not cid.startswith(kind + "_"):
            continue
        parts = cid.split("_")
        # kind_basis_tNN_split
        basis = parts[1]
        t = float(parts[2][1:])
        split = parts[3]
        by.setdefault((split, t), {})[basis] = c

    out = {}
    for split, ts_ref in (("train", TRAIN_US), ("held", HELD_US)):
        ts, p0x, p0y, n0x, n0y, nx, ny = [], [], [], [], [], [], []
        for t in ts_ref:
            bases = by.get((split, float(t))) or by.get((split, t))
            if not bases:
                # try fuzzy
                bases = None
                for (sp, tt), b in by.items():
                    if sp == split and abs(tt - t) < 1e-9:
                        bases = b
                        break
            if not bases or "X" not in bases:
                continue
            cx = bases["X"]
            px = p0_from_counts(cx)
            n_x = sum(cx.values())
            n0_x = sum(v for k, v in cx.items() if str(k)[0] == "0")
            if "Y" in bases:
                cy = bases["Y"]
                py = p0_from_counts(cy)
                n_y = sum(cy.values())
                n0_y = sum(v for k, v in cy.items() if str(k)[0] == "0")
            else:
                py, n_y, n0_y = float("nan"), 0, 0
            ts.append(float(t))
            p0x.append(px)
            p0y.append(py)
            n0x.append(n0_x)
            n0y.append(n0_y)
            nx.append(n_x)
            ny.append(n_y)
        out[split] = {
            "t_us": np.asarray(ts, float),
            "p0x": np.asarray(p0x, float),
            "p0y": np.asarray(p0y, float),
            "n0x": np.asarray(n0x, int),
            "n0y": np.asarray(n0y, int),
            "nx": np.asarray(nx, int),
            "ny": np.asarray(ny, int),
            "ex": 2 * np.asarray(p0x, float) - 1,
            "ey": 2 * np.asarray(p0y, float) - 1,
        }
    return out


def load_cal_T2() -> dict:
    """Prefer qec_map current fez cal (snapshot qubits failed with BackendPropertyError)."""
    candidates = [
        SHARE / "calibration_prior_qec_map.json",
        Path("/workspace/ibmq/qec_map/data/calibration_current_fez.json"),
        DATA / "calibration_snapshot.json",
        SHARE / "calibration_snapshot.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        cal = json.loads(path.read_text())
        for q in cal.get("qubits", []):
            if q.get("index") == QUBIT and "T2" in q and "error" not in q:
                return {
                    "source": str(path),
                    "T1_s": float(q["T1"]),
                    "T2_s": float(q["T2"]),
                    "T1_us": float(q["T1"]) * 1e6,
                    "T2_us": float(q["T2"]) * 1e6,
                    "readout_error": q.get("readout_error"),
                    "last_update": cal.get("last_update") or cal.get("captured_at"),
                    "backend": cal.get("backend"),
                }
    return {"source": None, "T1_us": None, "T2_us": None}


def ramsey_p0x(t, V0, T2s, w, phi):
    t = np.asarray(t, float)
    return 0.5 * (1.0 + V0 * np.exp(-t / np.maximum(T2s, 1e-9)) * np.cos(w * t + phi))


def ramsey_p0y(t, V0, T2s, w, phi):
    """If <X>+i<Y> ~ V e^{-t/T} e^{-i(wt+phi)}, then <Y> = -V e^{-..} sin(wt+phi)
    so P0_Y = (1+<Y>)/2. Sign convention locked to X fit: Y = -sin branch matching arctan2.
    """
    t = np.asarray(t, float)
    # From X = V e^{-..} cos(wt+phi), Y = V e^{-..} sin(wt+phi) if ang=wt+phi = atan2(Y,X)
    return 0.5 * (1.0 + V0 * np.exp(-t / np.maximum(T2s, 1e-9)) * np.sin(w * t + phi))


def fit_ramsey_train(tr: dict) -> dict:
    ts = tr["t_us"]
    ex, ey = tr["ex"], tr["ey"]
    amp = np.sqrt(ex**2 + ey**2)
    p0x, p0y = tr["p0x"], tr["p0y"]

    def amp_model(t, V0, T2s):
        return V0 * np.exp(-np.asarray(t) / np.maximum(T2s, 1e-9))

    try:
        p_amp, _ = curve_fit(
            amp_model,
            ts,
            amp,
            p0=[float(np.clip(amp[0], 0.1, 1.2)), 50.0],
            bounds=([0.0, 1.0], [1.5, 800.0]),
            maxfev=30000,
        )
    except Exception:
        p_amp = np.array([float(np.clip(amp[0], 0, 1.5)), 50.0])

    ang = np.unwrap(np.arctan2(ey, ex))
    if len(ts) >= 2:
        coef = np.polyfit(ts, ang, 1)
        w0, phi0 = float(coef[0]), float(coef[1])
    else:
        w0, phi0 = 0.0, float(ang[0]) if len(ang) else 0.0

    # Joint fit on X and Y P0
    def resid(theta):
        V0, T2s, w, phi = theta
        rx = ramsey_p0x(ts, V0, T2s, w, phi) - p0x
        ry = ramsey_p0y(ts, V0, T2s, w, phi) - p0y
        return np.concatenate([rx, ry])

    x0 = np.array([p_amp[0], p_amp[1], w0, phi0], float)
    # wrap phi
    x0[3] = (x0[3] + np.pi) % (2 * np.pi) - np.pi
    try:
        sol = least_squares(
            resid,
            x0,
            bounds=([0.0, 1.0, -3.0, -np.pi], [1.5, 800.0, 3.0, np.pi]),
            max_nfev=50000,
        )
        popt = sol.x
        ok = bool(sol.success)
    except Exception:
        popt = x0
        ok = False

    # also X-only curve_fit for reference
    try:
        p_x, pcov = curve_fit(
            ramsey_p0x,
            ts,
            p0x,
            p0=popt,
            bounds=([0.0, 1.0, -3.0, -np.pi], [1.5, 800.0, 3.0, np.pi]),
            maxfev=30000,
        )
        x_only = {
            "V0": float(p_x[0]),
            "T2_star_us": float(p_x[1]),
            "omega_rad_per_us": float(p_x[2]),
            "phi": float(p_x[3]),
        }
    except Exception:
        x_only = None
        pcov = None

    return {
        "V0": float(popt[0]),
        "T2_star_us": float(popt[1]),
        "omega_rad_per_us": float(popt[2]),
        "omega_Hz": float(popt[2] / (2 * np.pi) * 1e6),
        "phi": float(popt[3]),
        "amp_init_T2_star_us": float(p_amp[1]),
        "joint_success": ok,
        "x_only_fit": x_only,
        "train_amp": amp.tolist(),
        "train_angle": ang.tolist(),
    }


def fit_echo_T2(tr: dict) -> dict:
    """Hahn echo: fit |<X>| (and |transverse| if Y present) to V0 exp(-t/T2)."""
    ts = tr["t_us"]
    ex = tr["ex"]
    ey = tr["ey"]
    # Prefer transverse amp when Y finite
    amp = np.where(np.isfinite(ey), np.sqrt(ex**2 + ey**2), np.abs(ex))

    def em(t, V0, T2):
        return V0 * np.exp(-np.asarray(t) / np.maximum(T2, 1e-9))

    try:
        ep, pcov = curve_fit(
            em, ts, amp, p0=[float(np.clip(amp[0], 0.1, 1.2)), 100.0], bounds=([0.0, 1.0], [1.5, 800.0]), maxfev=30000
        )
        se = np.sqrt(np.clip(np.diag(pcov), 0, 1e18))
        return {
            "V0": float(ep[0]),
            "T2_echo_us": float(ep[1]),
            "se_V0": float(se[0]),
            "se_T2_us": float(se[1]),
            "train_amp": amp.tolist(),
        }
    except Exception as e:
        return {"error": str(e), "T2_echo_us": None}


def fit_stretched(tr: dict, w: float, phi: float) -> dict:
    """Stretched exponential envelope: V0 exp(-(t/T)^beta) with locked w,phi from Ramsey joint fit."""
    ts, p0x, p0y = tr["t_us"], tr["p0x"], tr["p0y"]

    def pred_x(t, V0, T, beta):
        return 0.5 * (1.0 + V0 * np.exp(-((np.asarray(t) / np.maximum(T, 1e-9)) ** beta)) * np.cos(w * np.asarray(t) + phi))

    def pred_y(t, V0, T, beta):
        return 0.5 * (1.0 + V0 * np.exp(-((np.asarray(t) / np.maximum(T, 1e-9)) ** beta)) * np.sin(w * np.asarray(t) + phi))

    def resid(theta):
        V0, T, beta = theta
        return np.concatenate([pred_x(ts, V0, T, beta) - p0x, pred_y(ts, V0, T, beta) - p0y])

    try:
        sol = least_squares(resid, [1.0, 50.0, 1.5], bounds=([0.0, 1.0, 0.5], [1.5, 800.0, 3.0]), max_nfev=40000)
        V0, T, beta = map(float, sol.x)
        return {"V0": V0, "T_us": T, "beta": beta, "success": bool(sol.success), "omega_locked": w, "phi_locked": phi}
    except Exception as e:
        return {"error": str(e)}


def fit_gaussian(tr: dict, w: float, phi: float) -> dict:
    """Gaussian envelope: V0 exp(-(t/Tg)^2)."""
    ts, p0x, p0y = tr["t_us"], tr["p0x"], tr["p0y"]

    def pred_x(t, V0, Tg):
        return 0.5 * (1.0 + V0 * np.exp(-((np.asarray(t) / np.maximum(Tg, 1e-9)) ** 2)) * np.cos(w * np.asarray(t) + phi))

    def pred_y(t, V0, Tg):
        return 0.5 * (1.0 + V0 * np.exp(-((np.asarray(t) / np.maximum(Tg, 1e-9)) ** 2)) * np.sin(w * np.asarray(t) + phi))

    def resid(theta):
        V0, Tg = theta
        return np.concatenate([pred_x(ts, V0, Tg) - p0x, pred_y(ts, V0, Tg) - p0y])

    try:
        sol = least_squares(resid, [1.0, 60.0], bounds=([0.0, 1.0], [1.5, 800.0]), max_nfev=40000)
        V0, Tg = map(float, sol.x)
        return {"V0": V0, "Tg_us": Tg, "success": bool(sol.success), "omega_locked": w, "phi_locked": phi}
    except Exception as e:
        return {"error": str(e)}


def fit_bloch_ode(tr: dict) -> dict:
    """Fit linear ODE dr/dt = A r + b on transverse Bloch (ex, ey); optional ez~0.
    Prereg Part B names continuous-time A,b; scored here as Part A surrogate on Ramsey XY.
    """
    ts = tr["t_us"]
    rs = np.stack([tr["ex"], tr["ey"]], axis=1)  # (n,2)

    # Parameterize A (2x2) and b (2,)
    def simulate(theta):
        A = theta[:4].reshape(2, 2)
        b = theta[4:6]
        r0 = theta[6:8]
        out = []
        for t in ts:
            # r(t) = expm(At) r0 + A^{-1}(expm(At)-I) b
            Mt = expm(A * t)
            try:
                # particular solution
                if abs(np.linalg.det(A)) < 1e-12:
                    particular = b * t
                else:
                    particular = np.linalg.inv(A) @ (Mt - np.eye(2)) @ b
            except Exception:
                particular = b * t
            out.append(Mt @ r0 + particular)
        return np.asarray(out)

    def resid(theta):
        pred = simulate(theta)
        return (pred - rs).ravel()

    # init: pure dephasing + small detuning rotation
    # A0 = [[-1/T, -w],[w, -1/T]]
    T0, w0 = 50.0, 0.01
    A0 = np.array([[-1 / T0, -w0], [w0, -1 / T0]])
    x0 = np.concatenate([A0.ravel(), np.zeros(2), rs[0]])
    try:
        sol = least_squares(resid, x0, max_nfev=60000)
        theta = sol.x
        A = theta[:4].reshape(2, 2)
        b = theta[4:6]
        r0 = theta[6:8]
        return {
            "A": A.tolist(),
            "b": b.tolist(),
            "r0": r0.tolist(),
            "success": bool(sol.success),
            "cost": float(sol.cost),
            "n_params": 8,
        }
    except Exception as e:
        return {"error": str(e)}


def predict_ode_p0x(ode: dict, t: np.ndarray) -> np.ndarray:
    A = np.asarray(ode["A"], float)
    b = np.asarray(ode["b"], float)
    r0 = np.asarray(ode["r0"], float)
    preds = []
    for tt in np.asarray(t, float):
        Mt = expm(A * tt)
        if abs(np.linalg.det(A)) < 1e-12:
            particular = b * tt
        else:
            particular = np.linalg.inv(A) @ (Mt - np.eye(2)) @ b
        r = Mt @ r0 + particular
        preds.append(0.5 * (1.0 + r[0]))
    return np.asarray(preds)


def nll_binomial(p_hat, n0, n):
    p = float(np.clip(p_hat, 1e-9, 1 - 1e-9))
    # -log Binomial likelihood (drop comb constant for model compare; include for absolute)
    # Use full NLL including comb via Stirling approx optional; for compare drop comb.
    return float(-(n0 * math.log(p) + (n - n0) * math.log(1 - p)))


def tvd(p_hat, p_obs):
    return float(abs(p_hat - p_obs))


def bootstrap_held_metrics(held: dict, p0x_hat: np.ndarray, seed: int = SEED):
    """Bootstrap over shots at each held delay using binomial resampling of empirical p0.
    Returns mean NLL-sum, mean TVD, and 95% CIs.
    """
    rng = np.random.default_rng(seed)
    ts = held["t_us"]
    nlls_point = []
    tvds_point = []
    for i, t in enumerate(ts):
        n = int(held["nx"][i])
        n0 = int(held["n0x"][i])
        p_obs = n0 / n
        nlls_point.append(nll_binomial(p0x_hat[i], n0, n))
        tvds_point.append(tvd(p0x_hat[i], p_obs))

    # bootstrap: resample counts ~ Binomial(n, p_obs), recompute NLL of fixed p_hat vs resampled
    boot_nll_sum = []
    boot_tvd_mean = []
    for _ in range(N_BOOT):
        nll_s = 0.0
        tvd_s = []
        for i in range(len(ts)):
            n = int(held["nx"][i])
            p_obs = held["n0x"][i] / n
            n0_b = int(rng.binomial(n, p_obs))
            nll_s += nll_binomial(p0x_hat[i], n0_b, n)
            tvd_s.append(tvd(p0x_hat[i], n0_b / n))
        boot_nll_sum.append(nll_s)
        boot_tvd_mean.append(float(np.mean(tvd_s)))
    lo_n, hi_n = np.percentile(boot_nll_sum, [2.5, 97.5])
    lo_t, hi_t = np.percentile(boot_tvd_mean, [2.5, 97.5])
    return {
        "held_nll_sum": float(sum(nlls_point)),
        "held_nll_sum_ci95": [float(lo_n), float(hi_n)],
        "held_tvd_mean": float(np.mean(tvds_point)),
        "held_tvd_mean_ci95": [float(lo_t), float(hi_t)],
        "per_delay_nll": nlls_point,
        "per_delay_tvd": tvds_point,
        "per_delay_t_us": ts.tolist(),
        "n_boot": N_BOOT,
        "seed": seed,
    }


def bic_from_nll(nll_sum: float, k: int, n_shots_total: int) -> float:
    # BIC = -2 ln L + k ln n  with ln L = -nll_sum (up to common comb constants)
    return 2.0 * nll_sum + k * math.log(max(n_shots_total, 1))


def main():
    log_lines = []
    def log(msg: str):
        line = f"[{now_et()}] {msg}"
        log_lines.append(line)
        print(line)

    log("Part A Ramsey/echo analysis start (no QPU)")
    counts = json.loads((DATA / "counts_A_ramsey.json").read_text())
    job = json.loads((DATA / "job_A_ramsey.json").read_text())
    cal = load_cal_T2()
    log(f"cal T2 source={cal.get('source')} T2_us={cal.get('T2_us')} T1_us={cal.get('T1_us')}")

    ramsey = load_series(counts, "ramsey")
    echo = load_series(counts, "echo")
    log(f"ramsey train t={ramsey['train']['t_us'].tolist()} held t={ramsey['held']['t_us'].tolist()}")
    log(f"echo train t={echo['train']['t_us'].tolist()} held t={echo['held']['t_us'].tolist()} (held Y may be absent)")

    fit = fit_ramsey_train(ramsey["train"])
    log(
        f"Ramsey fit: V0={fit['V0']:.4f} T2*={fit['T2_star_us']:.2f} us "
        f"omega={fit['omega_rad_per_us']:.6f} rad/us ({fit['omega_Hz']:.1f} Hz) phi={fit['phi']:.4f}"
    )

    echo_fit = fit_echo_T2(echo["train"])
    log(f"Echo fit: {echo_fit}")

    w, phi = fit["omega_rad_per_us"], fit["phi"]
    stretched = fit_stretched(ramsey["train"], w, phi)
    gaussian = fit_gaussian(ramsey["train"], w, phi)
    ode = fit_bloch_ode(ramsey["train"])
    log(f"stretched: {stretched}")
    log(f"gaussian: {gaussian}")
    log(f"ode success={ode.get('success')} cost={ode.get('cost')}")

    held = ramsey["held"]
    # Predictions on held X
    preds = {}
    # (a) calibration-only: V0 from t=0 train amp, T2=cal T2, omega/phi from fit (coherent from data; decay from cal)
    V0_t0 = float(np.sqrt(ramsey["train"]["ex"][0] ** 2 + ramsey["train"]["ey"][0] ** 2))
    T2_cal = float(cal["T2_us"]) if cal.get("T2_us") else 100.0
    preds["cal_T2"] = ramsey_p0x(held["t_us"], V0_t0, T2_cal, w, phi)
    # also pure cal with omega=0, phi=0 (strict cal-only envelope at +X)
    preds["cal_T2_no_detuning"] = ramsey_p0x(held["t_us"], V0_t0, T2_cal, 0.0, 0.0)
    # ideal no decay
    preds["ideal"] = ramsey_p0x(held["t_us"], V0_t0, 1e9, 0.0, 0.0)
    # (b) fitted exponential Ramsey
    preds["fitted_exp"] = ramsey_p0x(held["t_us"], fit["V0"], fit["T2_star_us"], w, phi)
    # (c) stretched / gaussian
    if "error" not in stretched:
        preds["stretched"] = 0.5 * (
            1.0
            + stretched["V0"]
            * np.exp(-((held["t_us"] / stretched["T_us"]) ** stretched["beta"]))
            * np.cos(w * held["t_us"] + phi)
        )
    if "error" not in gaussian:
        preds["gaussian"] = 0.5 * (
            1.0
            + gaussian["V0"] * np.exp(-((held["t_us"] / gaussian["Tg_us"]) ** 2)) * np.cos(w * held["t_us"] + phi)
        )
    # (d) ODE
    if ode.get("success"):
        preds["bloch_ode"] = predict_ode_p0x(ode, held["t_us"])

    metrics = {}
    n_shots_held = int(held["nx"].sum())
    k_params = {
        "ideal": 0,
        "cal_T2": 2,  # uses fitted w,phi + cal T2 + V0_t0 observed
        "cal_T2_no_detuning": 0,
        "fitted_exp": 4,
        "stretched": 5,  # V0,T,beta + locked w,phi counted: prereg-ish 3 free + 2 locked from train joint
        "gaussian": 4,
        "bloch_ode": 8,
    }
    # fairer: stretched free params on train were 3 (V0,T,beta) with w,phi locked from fitted_exp
    k_params["stretched"] = 3 + 2  # report as 5 total generative
    k_params["gaussian"] = 2 + 2

    for name, phat in preds.items():
        m = bootstrap_held_metrics(held, np.asarray(phat, float), seed=SEED)
        m["k_params"] = k_params.get(name, None)
        m["bic"] = bic_from_nll(m["held_nll_sum"], k_params.get(name, 0) or 0, n_shots_held)
        m["p0x_hat"] = [float(x) for x in phat]
        metrics[name] = m
        log(
            f"held {name}: NLL_sum={m['held_nll_sum']:.2f} CI={m['held_nll_sum_ci95']} "
            f"TVD_mean={m['held_tvd_mean']:.4f} CI={m['held_tvd_mean_ci95']} BIC={m['bic']:.2f}"
        )

    # ranking by held NLL
    ranking = sorted(metrics.keys(), key=lambda n: metrics[n]["held_nll_sum"])
    log(f"held NLL ranking (best first): {ranking}")

    # discrepancy with calibration
    T2_star = fit["T2_star_us"]
    T2_echo = echo_fit.get("T2_echo_us")
    discrepancy = {
        "cal_T2_us": T2_cal,
        "fitted_T2_star_us": T2_star,
        "fitted_T2_echo_us": T2_echo,
        "T2_star_over_cal": float(T2_star / T2_cal) if T2_cal else None,
        "T2_echo_over_cal": float(T2_echo / T2_cal) if (T2_echo and T2_cal) else None,
        "note": (
            "IBM backend T2 is typically Hahn-echo T2. Ramsey T2* is usually shorter (low-frequency noise). "
            "Snapshot qubits[] had BackendPropertyError; T2 taken from qec_map calibration_current_fez / share prior."
        ),
    }
    # Honest pass/fail vs prereg win signal: fitted Ramsey vs ideal and vs cal T2 on held NLL/TVD
    fit_nll = metrics["fitted_exp"]["held_nll_sum"]
    ideal_nll = metrics["ideal"]["held_nll_sum"]
    cal_nll = metrics["cal_T2"]["held_nll_sum"]
    fit_tvd = metrics["fitted_exp"]["held_tvd_mean"]
    ideal_tvd = metrics["ideal"]["held_tvd_mean"]
    cal_tvd = metrics["cal_T2"]["held_tvd_mean"]
    # CI non-overlap / mean improvement
    beats_ideal = fit_nll < ideal_nll and fit_tvd < ideal_tvd
    beats_cal = fit_nll < cal_nll
    # bootstrap: does fitted CI upper < cal mean?
    fit_ci = metrics["fitted_exp"]["held_nll_sum_ci95"]
    cal_ci = metrics["cal_T2"]["held_nll_sum_ci95"]
    prereg = {
        "win_signal": "held-out NLL/TVD of fitted Ramsey vs ideal (no decay) and vs cal T2 exponential",
        "fitted_beats_ideal_on_held": bool(beats_ideal),
        "fitted_beats_cal_T2_on_held_nll": bool(beats_cal),
        "fitted_nll_ci95": fit_ci,
        "cal_nll_ci95": cal_ci,
        "cis_overlap": not (fit_ci[1] < cal_ci[0] or cal_ci[1] < fit_ci[0]),
        "pass_prereg_primary": bool(beats_ideal),  # must beat ideal
        "cal_comparison_status": (
            "fitted better NLL than cal-T2 envelope with same w,phi"
            if beats_cal
            else "fitted does NOT beat cal-T2 envelope on held NLL"
        ),
    }
    log(f"prereg: {prereg}")

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(ramsey["train"]["t_us"], ramsey["train"]["p0x"], "o", color="C0", label="train P0(X)")
    ax.plot(held["t_us"], held["p0x"], "s", color="C1", label="held P0(X)")
    tt = np.linspace(0, 105, 300)
    ax.plot(tt, ramsey_p0x(tt, fit["V0"], fit["T2_star_us"], w, phi), "-", color="C0", label="fitted exp")
    ax.plot(tt, ramsey_p0x(tt, V0_t0, T2_cal, w, phi), "--", color="C2", label=f"cal T2={T2_cal:.0f}µs")
    if "gaussian" in preds:
        ax.plot(
            tt,
            0.5
            * (
                1.0
                + gaussian["V0"] * np.exp(-((tt / gaussian["Tg_us"]) ** 2)) * np.cos(w * tt + phi)
            ),
            ":",
            color="C3",
            label="gaussian",
        )
    ax.set_xlabel("t (µs)")
    ax.set_ylabel("P0 (X)")
    ax.set_title(f"A: Ramsey q{QUBIT} (ibm_fez)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    amp_tr = np.sqrt(ramsey["train"]["ex"] ** 2 + ramsey["train"]["ey"] ** 2)
    amp_h = np.sqrt(held["ex"] ** 2 + np.nan_to_num(held["ey"], nan=0.0) ** 2)
    # for held use full amp
    amp_h = np.array(
        [
            math.sqrt(held["ex"][i] ** 2 + (held["ey"][i] ** 2 if np.isfinite(held["ey"][i]) else 0.0))
            for i in range(len(held["t_us"]))
        ]
    )
    ax.plot(ramsey["train"]["t_us"], amp_tr, "o", label="train |r_xy|")
    ax.plot(held["t_us"], amp_h, "s", label="held |r_xy|")
    ax.plot(tt, fit["V0"] * np.exp(-tt / fit["T2_star_us"]), "-", label=f"T2*={fit['T2_star_us']:.1f}µs")
    if echo_fit.get("T2_echo_us"):
        eamp = np.where(
            np.isfinite(echo["train"]["ey"]),
            np.sqrt(echo["train"]["ex"] ** 2 + echo["train"]["ey"] ** 2),
            np.abs(echo["train"]["ex"]),
        )
        ax.plot(echo["train"]["t_us"], eamp, "^", color="C4", label="echo train amp")
        ax.plot(
            tt,
            echo_fit["V0"] * np.exp(-tt / echo_fit["T2_echo_us"]),
            "--",
            color="C4",
            label=f"T2(echo)={echo_fit['T2_echo_us']:.1f}µs",
        )
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("t (µs)")
    ax.set_ylabel("transverse amp")
    ax.set_title(f"decay vs cal T2={T2_cal:.1f}µs")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_path = FIGS / "A_ramsey.png"
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)
    log(f"wrote {fig_path}")

    # echo held score (X only) for T2(echo) model
    echo_held_metrics = None
    if echo_fit.get("T2_echo_us") and len(echo["held"]["t_us"]):
        # predict P0_X ≈ 0.5*(1+V0 exp(-t/T2)) assuming echo refocuses to +X
        ph = 0.5 * (1.0 + echo_fit["V0"] * np.exp(-echo["held"]["t_us"] / echo_fit["T2_echo_us"]))
        echo_held_metrics = bootstrap_held_metrics(echo["held"], ph, seed=SEED + 1)
        log(f"echo held NLL_sum={echo_held_metrics['held_nll_sum']:.2f}")

    result = {
        "analyzed_at_et": now_et(),
        "prereg_locked_et": "2026-11-03 ~10:42 America/New_York",
        "job": {
            "job_id": job.get("job_id"),
            "backend": job.get("backend"),
            "shots": job.get("shots"),
            "n_circuits": job.get("n_circuits"),
            "qpu_charge_time_seconds": (job.get("metrics") or {}).get("usage", {}).get("qpu_charge_time_seconds"),
            "completed_et": job.get("completed_et"),
        },
        "qubit": QUBIT,
        "seeds": {"bootstrap": SEED, "n_boot": N_BOOT},
        "delays_us": {"train": TRAIN_US.tolist(), "held": HELD_US.tolist()},
        "calibration": cal,
        "ramsey_fit": fit,
        "echo_fit": echo_fit,
        "stretched_fit": stretched,
        "gaussian_fit": gaussian,
        "bloch_ode_fit": {k: v for k, v in ode.items() if k != "error"} if "error" not in ode else ode,
        "held_metrics": metrics,
        "held_nll_ranking": ranking,
        "echo_held_metrics": echo_held_metrics,
        "calibration_discrepancy": discrepancy,
        "prereg_eval": prereg,
        "series": {
            "ramsey_train": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ramsey["train"].items()},
            "ramsey_held": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ramsey["held"].items()},
            "echo_train": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in echo["train"].items()},
            "echo_held": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in echo["held"].items()},
        },
        "figure": str(fig_path),
        "notes": [
            "Fit on train delays only; scored on held {7,30,60,100} µs.",
            "No QPU used for this analysis.",
            "collect_qdr.py / job B not modified.",
            "Y sign convention: P0_Y = 0.5*(1+V exp(-t/T) sin(wt+phi)) matching atan2(Y,X).",
        ],
    }

    out_path = RES / "A_ramsey.json"
    out_path.write_text(json.dumps(result, indent=2, default=float))
    log(f"wrote {out_path}")

    log_path = RES / "A_ramsey.log"
    log_path.write_text("\n".join(log_lines) + "\n")
    log(f"wrote {log_path}")

    # also copy figure path note
    return result


if __name__ == "__main__":
    main()

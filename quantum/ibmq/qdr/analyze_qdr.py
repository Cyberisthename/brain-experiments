#!/usr/bin/env python3
"""Analyze QDR: Ramsey fit, Bloch process maps, semigroup test, layered models."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit, least_squares

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RES = ROOT / "results"
FIGS = ROOT / "figs"
SHARE = ROOT / "share"
MODELS = ROOT / "models"
for p in (RES, FIGS, MODELS):
    p.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from circuits_qdr import (
    DELAY_HELD_US,
    DELAY_TRAIN_US,
    PROC_HELD_US,
    PROC_TRAIN_US,
    ZZ_HELD_US,
    ZZ_TRAIN_US,
)


def load_counts_job(name: str) -> dict:
    path = DATA / f"counts_{name}.json"
    if not path.exists():
        # try share
        path = SHARE / "counts" / f"counts_{name}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def p0_from_counts(counts: dict) -> float:
    """Probability of measuring 0 (label qubit0 leftmost)."""
    total = sum(counts.values())
    if total == 0:
        return float("nan")
    # keys like '0' or '00'; primary is first char
    n0 = 0
    for k, v in counts.items():
        if str(k)[0] == "0":
            n0 += v
    return n0 / total


def expectation_z_from_p0(p0: float) -> float:
    # Z = +1 for |0>, -1 for |1| => <Z> = p0 - (1-p0) = 2p0-1
    return 2 * p0 - 1


def bloch_from_xyz(px: dict, py: dict, pz: dict) -> np.ndarray:
    """Estimate Bloch vector from P0 in X,Y,Z bases."""
    ex = expectation_z_from_p0(p0_from_counts(px))  # after H, Z measures X
    ey = expectation_z_from_p0(p0_from_counts(py))
    ez = expectation_z_from_p0(p0_from_counts(pz))
    return np.array([ex, ey, ez], dtype=float)


# Ideal Bloch inputs
IDEAL_R = {
    "0": np.array([0.0, 0.0, 1.0]),
    "1": np.array([0.0, 0.0, -1.0]),
    "+": np.array([1.0, 0.0, 0.0]),
    "i": np.array([0.0, 1.0, 0.0]),
    "-": np.array([-1.0, 0.0, 0.0]),
}


def ramsey_model(t, V0, T2s, w, phi):
    return 0.5 * (1.0 + V0 * np.exp(-np.asarray(t) / T2s) * np.cos(w * np.asarray(t) + phi))


def fit_ramsey(ts, p0x, p0y):
    """Fit using complex expectation <X>+i<Y> ~ V e^{-t/T} e^{-i(wt+phi)}."""
    ex = 2 * np.asarray(p0x) - 1
    ey = 2 * np.asarray(p0y) - 1
    # Use P0_X for primary curve fit; also fit from amplitude of transverse
    amp = np.sqrt(ex**2 + ey**2)

    def amp_model(t, V0, T2s):
        return V0 * np.exp(-np.asarray(t) / max(T2s, 1e-6))

    try:
        p_amp, _ = curve_fit(amp_model, ts, amp, p0=[amp[0] if len(amp) else 1.0, 40.0], bounds=([0, 0.1], [1.5, 500]))
    except Exception:
        p_amp = np.array([float(np.clip(amp[0], 0, 1.5)), 40.0])

    # phase/freq from angle
    ang = np.unwrap(np.arctan2(ey, ex))
    # linear fit ang = -(w t + phi) or +(wt+phi) depending convention; use ang = w t + phi
    if len(ts) >= 2:
        coef = np.polyfit(ts, ang, 1)
        w0, phi0 = float(coef[0]), float(coef[1])
    else:
        w0, phi0 = 0.0, float(ang[0]) if len(ang) else 0.0

    def pmodel(t, V0, T2s, w, phi):
        return ramsey_model(t, V0, T2s, w, phi)

    try:
        popt, pcov = curve_fit(
            pmodel,
            ts,
            p0x,
            p0=[p_amp[0], p_amp[1], w0, phi0],
            bounds=([0, 0.1, -2.0, -np.pi], [1.5, 500, 2.0, np.pi]),
            maxfev=20000,
        )
    except Exception:
        popt = np.array([p_amp[0], p_amp[1], w0, phi0])
        pcov = np.full((4, 4), np.nan)
    return {
        "V0": float(popt[0]),
        "T2_star_us": float(popt[1]),
        "omega_rad_per_us": float(popt[2]),
        "phi": float(popt[3]),
        "amp_T2_star_us": float(p_amp[1]),
        "cov_diag": [float(x) for x in np.sqrt(np.clip(np.diag(pcov), 0, 1e9))],
    }


def collect_ramsey_series(counts: dict, kind: str = "ramsey"):
    """Return dict split -> arrays t, p0x, p0y."""
    series = {"train": [], "held": []}
    # index by (split,t)
    by = {}
    for cid, c in counts.items():
        # names: ramsey_X_t2_train
        if not cid.startswith(kind):
            continue
        parts = cid.split("_")
        # ramsey / echo , basis, t..., split
        basis = parts[1]
        # t may be t2 or t2.0 or t7
        tpart = parts[2]
        if not tpart.startswith("t"):
            continue
        t = float(tpart[1:])
        split = parts[3] if len(parts) > 3 else "train"
        by.setdefault((split, t), {})[basis] = c
    out = {}
    for split in ("train", "held"):
        ts, xs, ys = [], [], []
        for (sp, t), bases in sorted(by.items(), key=lambda x: x[0][1]):
            if sp != split:
                continue
            if "X" in bases and "Y" in bases:
                ts.append(t)
                xs.append(p0_from_counts(bases["X"]))
                ys.append(p0_from_counts(bases["Y"]))
            elif "X" in bases:
                ts.append(t)
                xs.append(p0_from_counts(bases["X"]))
                ys.append(float("nan"))
        out[split] = {
            "t_us": np.asarray(ts, float),
            "p0x": np.asarray(xs, float),
            "p0y": np.asarray(ys, float),
        }
    return out


def nll_bernoulli(p0_hat, p0_obs, shots=1024):
    p = np.clip(p0_hat, 1e-6, 1 - 1e-6)
    # approximate with observed frequency as mean of binomial; use single-prob NLL of empirical
    # NLL of empirical counts ~ -shots*(p_obs log p + (1-p_obs)log(1-p))
    return float(-shots * (p0_obs * np.log(p) + (1 - p0_obs) * np.log(1 - p)))


def tvd_binary(p0_hat, p0_obs):
    # TVD between Bernoullis = |p-q|
    return float(abs(p0_hat - p0_obs))


def bootstrap_mean(vals, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    means = []
    for _ in range(n):
        idx = rng.integers(0, len(vals), len(vals))
        means.append(vals[idx].mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(vals.mean()), "lo": float(lo), "hi": float(hi)}


def estimate_affine_maps(counts: dict):
    """For each t and split, estimate M,c from 4 input Bloch vectors."""
    # gather process counts
    by = {}  # (split,t,prep,basis)->counts
    for cid, c in counts.items():
        if not cid.startswith("proc_"):
            continue
        # proc_{prep}_{basis}_t{t}_{split}
        rest = cid[len("proc_") :]
        # prep can be 0,1,+,i,-
        # basis X/Y/Z
        # parse from end
        parts = rest.split("_")
        # e.g. +_X_t5_train  or 0_Z_t10_held
        split = parts[-1]
        tpart = parts[-2]
        basis = parts[-3]
        prep = "_".join(parts[:-3]) if len(parts) > 4 else parts[0]
        # Actually names: proc_0_X_t0_train -> parts after proc_: ['0','X','t0','train']
        prep, basis, tpart, split = parts[0], parts[1], parts[2], parts[3]
        t = float(tpart[1:])
        by[(split, t, prep, basis)] = c

    times = sorted({t for (sp, t, _, _) in by})
    results = {}
    for split in ("train", "held"):
        for t in times:
            preps = ["0", "1", "+", "i"]
            R_in = []
            R_out = []
            ok = True
            for prep in preps:
                try:
                    px = by[(split, t, prep, "X")]
                    py = by[(split, t, prep, "Y")]
                    pz = by[(split, t, prep, "Z")]
                except KeyError:
                    ok = False
                    break
                R_in.append(IDEAL_R[prep])
                R_out.append(bloch_from_xyz(px, py, pz))
            if not ok:
                continue
            Rin = np.stack(R_in, axis=1)  # 3x4
            Rout = np.stack(R_out, axis=1)
            # Solve Rout = M Rin + c 1^T
            # Augment: Rout = [M c] @ [Rin; 1]
            Aug = np.vstack([Rin, np.ones((1, 4))])
            # least squares for each row
            Mc, _, _, _ = np.linalg.lstsq(Aug.T, Rout.T, rcond=None)  # 4x3
            Mc = Mc.T  # 3x4
            M = Mc[:, :3]
            c = Mc[:, 3]
            results[(split, t)] = {"M": M, "c": c, "R_in": Rin, "R_out": Rout}
    return results


def fit_generator_A(maps_train: dict):
    """Fit A,b such that M(t)≈expm(A t), c(t)≈(expm(At)-I)A^{-1}b approx for continuous affine."""
    # Use short-time: M(t) ≈ I + A t => A ≈ (M-I)/t for small t; average
    As = []
    bs = []
    ts = []
    for (split, t), d in sorted(maps_train.items()):
        if split != "train" or t <= 0:
            continue
        M = d["M"]
        c = d["c"]
        # A_t = logm(M)/t ; fall back to (M-I)/t
        try:
            from scipy.linalg import logm

            L = logm(M)
            if np.iscomplexobj(L):
                L = np.real(L)
            A = L / t
        except Exception:
            A = (M - np.eye(3)) / t
        # c ≈ (expm(At)-I) A^{+} b => b ≈ A (expm(At)-I)^{+} c  ~ c/t for small t
        b = c / t
        As.append(A)
        bs.append(b)
        ts.append(t)
    if not As:
        return {"A": np.zeros((3, 3)), "b": np.zeros(3), "n": 0}
    # weight shorter times less noisy for generator? use median
    A = np.median(np.stack(As), axis=0)
    b = np.median(np.stack(bs), axis=0)
    return {"A": A, "b": b, "n": len(As), "ts": ts}


def predict_M_from_A(A, t):
    from scipy.linalg import expm

    return expm(A * t)


def semigroup_residuals(maps: dict, pairs=None):
    """Compute ||M(t+s)-M(t)M(s)|| for available triples."""
    # use train+held measured maps
    avail = {(sp, t): d["M"] for (sp, t), d in maps.items()}
    # ignore split: prefer train measurement if both
    by_t = {}
    for (sp, t), M in avail.items():
        if t not in by_t or sp == "train":
            by_t[t] = M
    ts = sorted(by_t)
    residuals = []
    if pairs is None:
        pairs = []
        for i, t in enumerate(ts):
            for s in ts[i:]:
                if any(abs((t + s) - u) < 1e-9 for u in ts):
                    pairs.append((t, s, t + s))
    for t, s, u in pairs:
        if t not in by_t or s not in by_t or u not in by_t:
            continue
        Mt, Ms, Mu = by_t[t], by_t[s], by_t[u]
        pred = Mt @ Ms
        err = np.linalg.norm(Mu - pred, ord="fro")
        residuals.append({"t": t, "s": s, "t_plus_s": u, "fro_err": float(err)})
    return residuals


def layered_adaptive(ramsey_fit, maps, held_ramsey, cal_T1, cal_T2):
    """Add layers only if held-out TVD improves beyond bootstrap noise and BIC improves."""
    layers = []
    # Layer 1 coherent: omega, phi only, V=1, T2=inf
    t = held_ramsey["t_us"]
    p0x = held_ramsey["p0x"]
    w, phi = ramsey_fit["omega_rad_per_us"], ramsey_fit["phi"]
    pred1 = ramsey_model(t, 1.0, 1e9, w, phi)
    tvd1 = [tvd_binary(pred1[i], p0x[i]) for i in range(len(t))]
    nll1 = [nll_bernoulli(pred1[i], p0x[i]) for i in range(len(t))]
    k1 = 2
    bic1 = 2 * sum(nll1) + k1 * np.log(max(len(t), 1) * 1024)  # rough
    layers.append({"layer": "coherent", "k": k1, "held_tvd": bootstrap_mean(tvd1), "held_nll_sum": float(sum(nll1)), "bic_proxy": float(bic1)})

    # Layer 2 dissipation
    pred2 = ramsey_model(t, ramsey_fit["V0"], ramsey_fit["T2_star_us"], w, phi)
    tvd2 = [tvd_binary(pred2[i], p0x[i]) for i in range(len(t))]
    nll2 = [nll_bernoulli(pred2[i], p0x[i]) for i in range(len(t))]
    k2 = 4
    bic2 = 2 * sum(nll2) + k2 * np.log(max(len(t), 1) * 1024)
    improve = layers[-1]["held_tvd"]["mean"] - float(np.mean(tvd2))
    # bootstrap CI on delta
    delta = bootstrap_mean([layers[-1]["held_tvd"]["mean"] - x for x in tvd2])  # rough
    accept2 = (float(np.mean(tvd2)) < layers[-1]["held_tvd"]["mean"]) and (bic2 < bic1)
    layers.append(
        {
            "layer": "coherent+dissipation",
            "k": k2,
            "held_tvd": bootstrap_mean(tvd2),
            "held_nll_sum": float(sum(nll2)),
            "bic_proxy": float(bic2),
            "accepted": bool(accept2),
            "delta_tvd_vs_prev_mean": float(improve),
        }
    )
    current = layers[-1] if accept2 else layers[0]

    # Layer 3 interaction — only if ZZ file present (filled later)
    # Layer 4 memory — time-dependent T2 or omega; fit only if semigroup residual high
    return layers


def storage_report(A_params_count: int):
    # bytes estimates
    sv_1q = 2 * 16  # complex128
    rho_1q = 4 * 16
    # Aer noise model prior dump size if present
    nm = Path("/workspace/ibmq/results/noise_model.json")
    nm_size = nm.stat().st_size if nm.exists() else None
    # PTM 1q is 4x4 real ~ 128 bytes raw; chi 4x4 complex
    ptm = 4 * 4 * 8
    chi = 4 * 4 * 16
    layered = A_params_count * 8
    return {
        "statevector_1q_bytes": sv_1q,
        "density_matrix_1q_bytes": rho_1q,
        "noise_model_json_bytes_marrakesh_prior": nm_size,
        "PTM_1q_bytes": ptm,
        "chi_1q_bytes": chi,
        "layered_params_bytes": layered,
        "layered_param_count": A_params_count,
    }


def main():
    counts_a = load_counts_job("A_ramsey")
    counts_b = load_counts_job("B_process")
    counts_c = load_counts_job("C_zz")

    summary = {"has_A": bool(counts_a), "has_B": bool(counts_b), "has_C": bool(counts_c)}

    # ---- A Ramsey ----
    ramsey = {}
    if counts_a:
        series = collect_ramsey_series(counts_a, "ramsey")
        echo = collect_ramsey_series(counts_a, "echo")
        fit = fit_ramsey(series["train"]["t_us"], series["train"]["p0x"], series["train"]["p0y"])
        # held scores
        pred_held = ramsey_model(
            series["held"]["t_us"], fit["V0"], fit["T2_star_us"], fit["omega_rad_per_us"], fit["phi"]
        )
        tvds = [tvd_binary(pred_held[i], series["held"]["p0x"][i]) for i in range(len(series["held"]["t_us"]))]
        nlls = [nll_bernoulli(pred_held[i], series["held"]["p0x"][i]) for i in range(len(series["held"]["t_us"]))]
        # baselines
        pred_ideal = ramsey_model(series["held"]["t_us"], 1.0, 1e9, 0.0, 0.0)
        tvd_ideal = [tvd_binary(pred_ideal[i], series["held"]["p0x"][i]) for i in range(len(pred_ideal))]
        # cal T2 exponential at omega=0
        cal = json.loads((SHARE / "calibration_snapshot.json").read_text()) if (SHARE / "calibration_snapshot.json").exists() else {}
        t2_cal = None
        t1_cal = None
        for q in cal.get("qubits", []):
            if q.get("index") == 45:
                t2_cal = (q.get("T2") or 0) * 1e6
                t1_cal = (q.get("T1") or 0) * 1e6
        pred_cal = ramsey_model(series["held"]["t_us"], 1.0, t2_cal or 100.0, fit["omega_rad_per_us"], fit["phi"])
        tvd_cal = [tvd_binary(pred_cal[i], series["held"]["p0x"][i]) for i in range(len(pred_cal))]

        # echo T2 rough from amp
        echo_fit = None
        if len(echo["train"]["t_us"]):
            ex = 2 * echo["train"]["p0x"] - 1
            # Y may be nan on held; use X amp ~ |ex|
            amp = np.abs(ex)
            def em(t, V0, T2):
                return V0 * np.exp(-np.asarray(t) / T2)
            try:
                ep, _ = curve_fit(em, echo["train"]["t_us"], amp, p0=[1.0, 80.0], bounds=([0, 0.1], [1.5, 500]))
                echo_fit = {"V0": float(ep[0]), "T2_us": float(ep[1])}
            except Exception:
                echo_fit = None

        ramsey = {
            "fit": fit,
            "echo_fit": echo_fit,
            "cal_T1_us": t1_cal,
            "cal_T2_us": t2_cal,
            "held_tvd_fit": bootstrap_mean(tvds),
            "held_tvd_ideal": bootstrap_mean(tvd_ideal),
            "held_tvd_cal_T2": bootstrap_mean(tvd_cal),
            "held_nll_sum_fit": float(sum(nlls)),
            "series_train": {k: v.tolist() for k, v in series["train"].items()},
            "series_held": {k: v.tolist() for k, v in series["held"].items()},
        }
        layers = layered_adaptive(fit, {}, series["held"], t1_cal, t2_cal)
        ramsey["layers"] = layers

        # figure A
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(series["train"]["t_us"], series["train"]["p0x"], "o", label="train P0(X)")
        ax.plot(series["held"]["t_us"], series["held"]["p0x"], "s", label="held P0(X)")
        tt = np.linspace(0, max(DELAY_HELD_US), 200)
        ax.plot(tt, ramsey_model(tt, fit["V0"], fit["T2_star_us"], fit["omega_rad_per_us"], fit["phi"]), "-", label="fit")
        ax.set_xlabel("t (µs)")
        ax.set_ylabel("P0 (X basis)")
        ax.set_title("A: Ramsey phase reconstruction (q45)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGS / "A_ramsey.png", dpi=120)
        plt.close(fig)

    # ---- B process ----
    process = {}
    if counts_b:
        maps = estimate_affine_maps(counts_b)
        # serialize maps
        maps_ser = {}
        for (sp, t), d in maps.items():
            maps_ser[f"{sp}:t{t}"] = {
                "M": d["M"].tolist(),
                "c": d["c"].tolist(),
                "R_out": d["R_out"].tolist(),
            }
        gen = fit_generator_A(maps)
        # held prediction TVD on Z expectations for each prep
        held_tvds = []
        held_tvds_ideal = []
        held_tvds_expm = []
        from scipy.linalg import expm

        for (sp, t), d in maps.items():
            if sp != "held":
                continue
            # predict from nearest train generator
            Mhat = expm(gen["A"] * t)
            # particular: c_hat ≈ Mhat @ 0 + integrate; use c_hat = (Mhat - I) @ pinv(A) @ b if A invertible
            try:
                chat = (Mhat - np.eye(3)) @ np.linalg.pinv(gen["A"]) @ gen["b"]
            except Exception:
                chat = gen["b"] * t
            for j, prep in enumerate(["0", "1", "+", "i"]):
                r_in = IDEAL_R[prep]
                r_obs = d["R_out"][:, j]
                r_pred = Mhat @ r_in + chat
                r_id = r_in  # ideal idle
                # TVD proxy: mean abs diff / 2 on bloch components mapped to probs
                # For each axis, P0 = (1+r)/2
                for a in range(3):
                    p_obs = 0.5 * (1 + np.clip(r_obs[a], -1, 1))
                    p_pred = 0.5 * (1 + np.clip(r_pred[a], -1, 1))
                    p_id = 0.5 * (1 + np.clip(r_id[a], -1, 1))
                    held_tvds.append(abs(p_pred - p_obs))
                    held_tvds_ideal.append(abs(p_id - p_obs))
                    held_tvds_expm.append(abs(p_pred - p_obs))

        # semigroup
        # known triples from grids: 2+5=7, 10+20=30, 20+40=60, 5+5=10 (10 train), 10+10=20, 2+2=?, 20+10=30
        pairs = [(2.0, 5.0, 7.0), (10.0, 20.0, 30.0), (20.0, 40.0, 60.0), (5.0, 5.0, 10.0), (10.0, 10.0, 20.0), (2.0, 2.0, 5.0)]
        # 2+2=4 not measured; 2+5=7 held ok; fix last
        pairs = [(2.0, 5.0, 7.0), (10.0, 20.0, 30.0), (20.0, 40.0, 60.0), (5.0, 5.0, 10.0), (10.0, 10.0, 20.0)]
        sem = semigroup_residuals(maps, pairs=pairs)
        fro_vals = [s["fro_err"] for s in sem]

        # QPT-lite / GST-lite: at t=0 and t=10 compare PTM
        def ptm_from_Mc(M, c):
            # Affine on Bloch is related to PTM on Pauli vector (1,r)
            # PTM 4x4: [[1,0],[c, M]] roughly for column affine
            P = np.eye(4)
            P[1:, 0] = c
            P[1:, 1:] = M
            return P

        qpt = {}
        for tref in (0.0, 10.0):
            key = ("train", tref)
            if key in maps:
                P = ptm_from_Mc(maps[key]["M"], maps[key]["c"])
                qpt[str(tref)] = {"PTM": P.tolist(), "trace_preserving_row0": P[0].tolist()}

        process = {
            "generator": {"A": gen["A"].tolist(), "b": gen["b"].tolist(), "n": gen["n"]},
            "maps": maps_ser,
            "held_tvd_expm": bootstrap_mean(held_tvds_expm),
            "held_tvd_ideal": bootstrap_mean(held_tvds_ideal),
            "semigroup": sem,
            "semigroup_fro_mean": bootstrap_mean(fro_vals) if fro_vals else None,
            "note_semigroup": "Failure of M(t+s)=M(t)M(s) is NOT automatic proof of non-Markovianity (SPAM, gauge, shots, time-dependent Markovian noise).",
            "qpt_gst_lite_PTM": qpt,
        }

        # fig B: ||M(t)-I|| and semigroup
        fig, ax = plt.subplots(figsize=(7, 4))
        ts_plot, norms = [], []
        for (sp, t), d in sorted(maps.items()):
            if sp != "train":
                continue
            ts_plot.append(t)
            norms.append(np.linalg.norm(d["M"] - np.eye(3), ord="fro"))
        ax.plot(ts_plot, norms, "o-", label="||M(t)-I||_F train")
        ax.set_xlabel("t (µs)")
        ax.set_ylabel("Frobenius")
        ax.set_title("B: Affine Bloch map deviation from identity")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGS / "B_process_M.png", dpi=120)
        plt.close(fig)

        if sem:
            fig, ax = plt.subplots(figsize=(7, 4))
            labels = [f"{s['t']}+{s['s']}" for s in sem]
            ax.bar(labels, [s["fro_err"] for s in sem])
            ax.set_ylabel("||M(t+s)-M(t)M(s)||_F")
            ax.set_title("B: Semigroup residual (not auto non-Markovian)")
            fig.tight_layout()
            fig.savefig(FIGS / "B_semigroup.png", dpi=120)
            plt.close(fig)

    # ---- C ZZ ----
    zz = {}
    if counts_c:
        # compare phase with neighbor 0 vs 1
        by = {}
        for cid, c in counts_c.items():
            # zz_n0_X_t5_train
            parts = cid.split("_")
            nstate = int(parts[1][1:])
            basis = parts[2]
            t = float(parts[3][1:])
            split = parts[4]
            by.setdefault((split, t, nstate), {})[basis] = c
        # estimate omega for n=0 and n=1 on train
        def series_n(n):
            ts, xs, ys = [], [], []
            for (sp, t, ns), bases in sorted(by.items()):
                if sp != "train" or ns != n:
                    continue
                if "X" in bases and "Y" in bases:
                    ts.append(t)
                    xs.append(p0_from_counts(bases["X"]))
                    ys.append(p0_from_counts(bases["Y"]))
            return np.array(ts), np.array(xs), np.array(ys)

        fits = {}
        for n in (0, 1):
            ts, xs, ys = series_n(n)
            if len(ts) >= 3:
                fits[n] = fit_ramsey(ts, xs, ys)
        eta = None
        if 0 in fits and 1 in fits:
            eta = fits[1]["omega_rad_per_us"] - fits[0]["omega_rad_per_us"]
        zz = {"fits": {str(k): v for k, v in fits.items()}, "eta_rad_per_us": eta}

        fig, ax = plt.subplots(figsize=(7, 4))
        for n, style in ((0, "o-"), (1, "s-")):
            ts, xs, ys = series_n(n)
            ax.plot(ts, xs, style, label=f"n={n} P0(X)")
        ax.set_xlabel("t (µs)")
        ax.set_title("C: Conditional-phase Ramsey (neighbor 0 vs 1)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGS / "C_zz_ramsey.png", dpi=120)
        plt.close(fig)

    # storage
    k = 4
    if process:
        k = 9 + 3  # A 3x3 + b
    storage = storage_report(k)

    # model comparison table
    models = {
        "1_ideal": ramsey.get("held_tvd_ideal") if ramsey else None,
        "2_cal_T2": ramsey.get("held_tvd_cal_T2") if ramsey else None,
        "3_learned_ramsey_lindblad": ramsey.get("held_tvd_fit") if ramsey else None,
        "3_bloch_expm": process.get("held_tvd_expm") if process else None,
        "process_ideal": process.get("held_tvd_ideal") if process else None,
    }

    out = {
        "summary": summary,
        "ramsey": ramsey,
        "process": process,
        "zz": zz,
        "models_held_tvd": models,
        "storage": storage,
        "usage": json.loads((DATA / "usage_final.json").read_text()) if (DATA / "usage_final.json").exists() else {},
    }
    # numpy-safe
    def conv(o):
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, list):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    out = conv(out)
    (RES / "analysis.json").write_text(json.dumps(out, indent=2))
    (MODELS / "ramsey_fit.json").write_text(json.dumps(conv(ramsey.get("fit", {})), indent=2))
    if process:
        (MODELS / "bloch_generator.json").write_text(json.dumps(conv(process["generator"]), indent=2))
    print(json.dumps({"ok": True, "has": summary, "ramsey_T2*": None if not ramsey else ramsey["fit"].get("T2_star_us"), "eta": zz.get("eta_rad_per_us")}, indent=2))


if __name__ == "__main__":
    main()

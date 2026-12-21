#!/usr/bin/env python3
"""Compass v4 official run. Refuse to start unless PREREG.md is frozen.

Stage 1: amplitude-preserving ωΔt rotator + recurrent cleanup.
Stage 2: only if Stage 1 official gate AND synthetic ω-range check pass.
"""
from __future__ import annotations
import os, sys, json, math, time, hashlib
from pathlib import Path
from collections import defaultdict

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CF = HERE.parent
sys.path.insert(0, str(CF / "scripts"))
sys.path.insert(0, str(CF / "v3"))
import run_experiment as v1
import run_experiment_v3 as v3

OUT = Path(os.environ.get("COMPASS_FIT_V4_OUT", str(HERE / "out")))
PREREG = HERE / "PREREG.md"
FREEZE = HERE / "PREREG.freeze"
FROZEN = HERE / "PREREG.frozen.md"

RNG_ROOT = 20261113
RHO = 0.95
A0 = 0.8
RING_N = 16
RING_JEE = 2.5
RING_WE = 0.5
RING_JIE = 0.8
TAU_GRID = (0.05, 0.15, 0.30, 0.60)
JSCALE_GRID = (0.5, 1.0, 1.5, 2.0)
P_GRID = (+1, -1)
SYN_OMEGAS = (0.2, 0.5, 1.0, 2.0, 4.0)
SYN_DT = 0.092
SYN_T = 20.0
SYN_BURN = 3.0
SYN_R_MIN = 0.3
NOISE_SIGMA = 0.25
R_PATH_MIN = 0.15
Q_R_FLOOR = 0.05
SEEDS = list(range(8))
ARMS = ["REAL_SIGNED", "REAL_UNSIGNED", "DEG", "RANDSIGN"]
N_BOOT = 1000
ALPHA = 0.05
N_CTRL = 3
MAX_CPU_S = 3300

# reuse v3 priors / init types
PRIOR = v3.PRIOR
INIT_TYPES = v3.INIT_TYPES


def log(*a):
    print(*a, flush=True)


def require_freeze():
    if not FREEZE.exists() or not FROZEN.exists():
        raise SystemExit("v4 PREREG.freeze / PREREG.frozen.md missing; refuse to run.")
    h = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    h2 = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    rec = FREEZE.read_text().strip()
    expect = None
    for line in rec.splitlines():
        if line.startswith("sha256"):
            expect = line.split()[1]
    if expect != h or h2 != h:
        raise SystemExit(f"PREREG hash mismatch: file {h} frozen copy {h2} freeze {expect}")
    return rec, h


def build_W0():
    phi = 2.0 * math.pi * np.arange(RING_N) / RING_N
    dphi = 2.0 * math.pi / RING_N
    W = np.zeros((RING_N, RING_N))
    for i in range(RING_N):
        for j in range(RING_N):
            W[i, j] += RING_JEE * math.exp((math.cos(phi[i] - phi[j]) - 1.0) / RING_WE)
        W[i, :] -= RING_JIE
    return W, phi, dphi


def relu_mass(x):
    return float(np.sum(np.maximum(x, 0.0)))


def preserve_amp(x, mass):
    m = relu_mass(x)
    if m > 1e-12 and mass > 0.0:
        return x * (mass / m)
    return x


def rotate_ring(x, dtheta, dphi):
    return v3.roll_frac(x, dtheta, dphi)


def simulate_ring(omega, dt, tau_n, pol, j_scale, tau_ca_s, theta0=0.0, noise_sigma=0.0, rng=None):
    W0, phi, dphi = build_W0()
    W = float(j_scale) * W0
    T = len(omega)
    alpha = 1.0 - math.exp(-dt / tau_n)
    om = np.nan_to_num(np.asarray(omega, float), nan=0.0)
    x = A0 * np.maximum(0.0, np.cos(phi - theta0))
    X = np.empty((T, RING_N))
    for t in range(T):
        mass = relu_mass(x)
        dtheta = float(pol) * float(om[t]) * dt
        x = rotate_ring(x, dtheta, dphi)
        x = preserve_amp(x, mass)
        if noise_sigma and rng is not None:
            x = x + noise_sigma * rng.normal(size=x.shape)
        x = (1.0 - alpha) * x + alpha * np.tanh(W @ x)
        X[t] = x
    if tau_ca_s is None or tau_ca_s <= 1e-8:
        C = np.maximum(X, 0.0)
    else:
        C = v1.calcium_filter(X, dt, tau_ca_s)
    th, R = v1.pva(C, phi)
    thr, Rr = v1.pva(np.maximum(X, 0.0), phi)
    return th, R, thr, Rr


def attach_v4_metrics(met, dec):
    met = v3.attach_v3_metrics(met, dec)
    use = (~dec["excl"]) & np.isfinite(dec["amp"])
    met["R_mean"] = float(np.mean(dec["amp"][use])) if int(use.sum()) >= 1 else float("nan")
    return met


def metrics_from_model_trace(tr, align, th, R):
    dec_data = v1.decode_te_trial(tr, align)
    om_bump = v1.omega_from_angle(th, tr["t"])
    dec_m = dict(t=tr["t"], angle=tr["angle"], theta=th, amp=R,
                 om_fly=dec_data["om_fly"], om_bump=om_bump,
                 excl=dec_data["excl"], dt=tr["dt"])
    return attach_v4_metrics(v1.trial_metrics(dec_m), dec_m)


def ring_metrics_for_trial(tr, align, tau_n, pol, j_scale):
    dec_data = v1.decode_te_trial(tr, align)
    ind = tr["cmap"]["epg_indicator"]
    if ind not in v1.HALF_LIFE:
        ind = "GCaMP6f"
    th, R, _, _ = simulate_ring(
        dec_data["om_fly"], tr["dt"], tau_n, pol, j_scale,
        v1.tau_ca(ind), theta0=v3.theta0_from_trial(tr),
    )
    return metrics_from_model_trace(tr, align, th, R)


def fly_means(df, keys=("gain_slope", "corr_w", "gain", "rms_w", "delay_s",
                         "tau_amp", "drift_dark", "R_mean")):
    return v3.fly_means(df, keys=keys)


def nanmean(xs):
    return v3.nanmean(xs)


def summary_from_fm(fm):
    return dict(
        n_flies=int(len(fm)),
        gain_slope=nanmean(fm["gain_slope"]),
        corr_w=nanmean(fm["corr_w"]),
        gain=nanmean(fm["gain"]),
        rms_w=nanmean(fm["rms_w"]),
        delay_s=nanmean(fm["delay_s"]),
        tau_amp=nanmean(fm["tau_amp"]),
        drift_dark=nanmean(fm["drift_dark"]),
        R_mean=nanmean(fm["R_mean"]) if "R_mean" in fm.columns else float("nan"),
    )


def Q_from_summary(sm):
    r = sm.get("R_mean", float("nan"))
    d = sm.get("drift_dark", float("nan"))
    if not np.isfinite(d):
        return float("nan")
    denom = r if (np.isfinite(r) and r > Q_R_FLOOR) else Q_R_FLOOR
    return float(d / denom)


def Q_from_fly(row):
    r = row["R_mean"] if "R_mean" in row else float("nan")
    d = row["drift_dark"]
    if not np.isfinite(d):
        return float("nan")
    denom = r if (np.isfinite(r) and r > Q_R_FLOOR) else Q_R_FLOOR
    return float(d / denom)


def select_grid_stage1(rows, data_gs_train):
    def key(r):
        gs = r.get("gain_slope", float("nan"))
        cw = r.get("corr_w", float("nan"))
        in_win = int(np.isfinite(gs) and np.isfinite(cw) and 0.5 <= gs <= 2.0 and cw > 0)
        d_gs = abs(gs - data_gs_train) if (np.isfinite(gs) and np.isfinite(data_gs_train)) else 1e9
        d_int = v3.interval_dist(gs)
        cw_s = cw if np.isfinite(cw) else -1e9
        j = r["j_scale"]
        return (
            -in_win,
            d_int,
            -cw_s,
            d_gs,
            r["tau_n"],
            abs(j - 1.0),
            0 if r["pol"] == 1 else 1,
        )
    return min(rows, key=key)


def select_grid_stage2(rows):
    def key(r):
        cw = r.get("corr_w", float("nan"))
        rm = r.get("R_mean", float("nan"))
        q = r.get("Q", float("nan"))
        ok = int(np.isfinite(cw) and cw > 0 and np.isfinite(rm) and rm > R_PATH_MIN and np.isfinite(q))
        q_s = q if np.isfinite(q) else 1e9
        return (
            -ok,
            q_s,
            r["tau_n"],
            abs(r["j_scale"] - 1.0),
        )
    return min(rows, key=key)


def eval_ring_on_trials(trials, alignments, tau_n, pol, j_scale):
    rows = []
    for tr in trials:
        met = ring_metrics_for_trial(tr, alignments[tr["fly"]], tau_n, pol, j_scale)
        met.update(fly=tr["fly"], trial=tr["trial"], split=tr["split"])
        rows.append(met)
    df = pd.DataFrame(rows)
    fm = fly_means(df)
    sm = summary_from_fm(fm)
    sm["Q"] = Q_from_summary(sm)
    return df, fm, sm


def synthetic_omega_range(tau_n, pol, j_scale):
    dt = SYN_DT
    T = int(SYN_T / dt)
    t = np.arange(T) * dt
    burn = t >= SYN_BURN
    rows = []
    all_ok = True
    for tau_ca, label in ((1e-6, "no_ca"), (v1.tau_ca("GCaMP6f"), "gcamp6f")):
        for om0 in SYN_OMEGAS:
            om = np.full(T, om0)
            th, R, thr, Rr = simulate_ring(om, dt, tau_n, pol, j_scale, tau_ca, theta0=0.0)
            # official synthetic uses rate-PVA when no_ca
            th_use, R_use = (thr, Rr) if label == "no_ca" else (th, R)
            om_b = v1.omega_from_angle(th_use, t)
            gs, cc = v3.gain_slope_corr(om_b, om, burn)
            rmean = float(np.nanmean(R_use[burn]))
            ok = bool(np.isfinite(gs) and 0.5 <= gs <= 2.0 and np.isfinite(rmean) and rmean > SYN_R_MIN)
            if label == "no_ca" and not ok:
                all_ok = False
            rows.append(dict(omega=om0, label=label, gain_slope=gs, corr_w=cc,
                             R_mean=rmean, passed=ok, tau_n=tau_n, pol=pol, j_scale=j_scale))
    return rows, all_ok


def noise_probe_ring(tau_n, pol, j_scale, seed=0):
    dt = SYN_DT
    T = int(SYN_T / dt)
    t = np.arange(T) * dt
    burn = t >= SYN_BURN
    out = {}
    for c, om0 in ((0, 0.0), (1, 1.0)):
        rng = np.random.default_rng(RNG_ROOT + 1009 * int(seed) + c)
        om = np.full(T, om0)
        th, R, thr, Rr = simulate_ring(om, dt, tau_n, pol, j_scale, 1e-6, theta0=0.0,
                                       noise_sigma=NOISE_SIGMA, rng=rng)
        om_b = v1.omega_from_angle(thr, t)
        out[f"omega_{om0:g}"] = dict(
            R_mean=float(np.nanmean(Rr[burn])),
            rms_w=float(np.sqrt(np.nanmean(om_b[burn] ** 2))) if burn.any() else float("nan"),
        )
    return out


def load_eb_trials():
    return v3.load_eb_trials()


def data_rows(trials, alignments):
    rows = []
    for tr in trials:
        dec = v1.decode_te_trial(tr, alignments[tr["fly"]])
        met = attach_v4_metrics(v1.trial_metrics(dec), dec)
        met.update(region=tr["region"], fly=tr["fly"], trial=tr["trial"],
                   split=tr["split"], dt=tr["dt"], n_frames=len(tr["t"]),
                   epg_indicator=tr["cmap"]["epg_indicator"],
                   align_R=alignments[tr["fly"]]["resultant"])
        rows.append(met)
    return pd.DataFrame(rows)


# -------------------- Stage 2 connectome --------------------

def load_core_v4(sex):
    return v3.load_core_v3(sex)


def build_arm(core, arm, seed, j_scale):
    W, b = v3.build_arm(core, arm, seed)
    W = np.asarray(W, float) * float(j_scale)
    return W, b


def rotate_epg_profile(x, dtheta, core):
    idx = core["epg_idx"]
    if len(idx) == 0 or abs(dtheta) < 1e-18:
        return x
    y = x.copy()
    a = x[idx]
    mass = relu_mass(a)
    phi = core["phi"][idx]
    a2 = v3.interp_circle(phi, a, phi - dtheta)
    a2 = preserve_amp(a2, mass)
    y[idx] = a2
    return y


def simulate_core(W, b, core, omega, dt, tau_n, pol, tau_ca_s, theta0=0.0,
                  noise_sigma=0.0, rng=None):
    N = W.shape[0]
    T = len(omega)
    alpha = 1.0 - math.exp(-dt / tau_n)
    om = np.nan_to_num(np.asarray(omega, float), nan=0.0)
    x = v3.initial_state_core(core, theta0)
    X = np.empty((T, N))
    for t in range(T):
        dtheta = float(pol) * float(om[t]) * dt
        x = rotate_epg_profile(x, dtheta, core)
        if noise_sigma and rng is not None:
            x = x + noise_sigma * rng.normal(size=x.shape)
        x = (1.0 - alpha) * x + alpha * np.tanh(W @ x + b)
        X[t] = x
    C = v1.calcium_filter(X, dt, tau_ca_s) if (tau_ca_s and tau_ca_s > 1e-8) else np.maximum(X, 0.0)
    idx = core["epg_idx"]
    th, R = v1.pva(C[:, idx], core["phi"][idx])
    return th, R


def core_metrics_for_trial(tr, align, W, b, core, tau_n, pol):
    dec_data = v1.decode_te_trial(tr, align)
    ind = tr["cmap"]["epg_indicator"]
    if ind not in v1.HALF_LIFE:
        ind = "GCaMP6f"
    th, R = simulate_core(W, b, core, dec_data["om_fly"], tr["dt"], tau_n, pol,
                          v1.tau_ca(ind), theta0=v3.theta0_from_trial(tr))
    return metrics_from_model_trace(tr, align, th, R)


def eval_arm_on_trials(trials, alignments, W, b, core, tau_n, pol):
    rows = []
    for tr in trials:
        met = core_metrics_for_trial(tr, alignments[tr["fly"]], W, b, core, tau_n, pol)
        met.update(fly=tr["fly"], trial=tr["trial"], split=tr["split"])
        rows.append(met)
    df = pd.DataFrame(rows)
    fm = fly_means(df)
    sm = summary_from_fm(fm)
    sm["Q"] = Q_from_summary(sm)
    return df, fm, sm


def noise_probe_core(W, b, core, tau_n, pol, seed):
    dt = SYN_DT
    T = int(SYN_T / dt)
    t = np.arange(T) * dt
    burn = t >= SYN_BURN
    out = {}
    for c, om0 in ((0, 0.0), (1, 1.0)):
        rng = np.random.default_rng(RNG_ROOT + 1009 * int(seed) + c)
        om = np.full(T, om0)
        th, R = simulate_core(W, b, core, om, dt, tau_n, pol, 1e-6, theta0=0.0,
                              noise_sigma=NOISE_SIGMA, rng=rng)
        om_b = v1.omega_from_angle(th, t)
        out[f"omega_{om0:g}"] = dict(
            R_mean=float(np.nanmean(R[burn])),
            rms_w=float(np.sqrt(np.nanmean(om_b[burn] ** 2))) if burn.any() else float("nan"),
        )
    return out


def write_results(path, rec, h, stage1, stage2=None):
    lines = []
    lines.append("# RESULTS: Compass v4 (ωΔt rotator + cleanup)")
    lines.append("")
    lines.append("Official one-shot run after freezing `v4/PREREG.md`.")
    lines.append(f"- Freeze: `sha256 {h}`")
    lines.append(f"- `{rec}`")
    lines.append("- Exploratory STUDY.md / v3-undertrack numbers were not official and were not used as held-out scores.")
    lines.append("- All numbers below follow the frozen plan. No post-hoc retune.")
    lines.append("- Honesty: the imposed ωΔt rotation partly hard-codes integration. Stage 2, if run, does not take credit for tracking.")
    lines.append("")
    s1 = stage1
    ch = s1["chosen"]
    lines.append("## Stage 1 — rotator ring (official gate = held-out Dark EB + synthetic ω range)")
    lines.append(f"- Selected (train only): τ_n={ch['tau_n']} s, j_scale={ch['j_scale']}, p={ch['pol']}")
    lines.append(f"- Train Dark EB fly-mean: gain_slope={s1['train']['gain_slope']:.4f}, "
                 f"corr_w={s1['train']['corr_w']:.4f}, n_flies={s1['train']['n_flies']}")
    lines.append("- Synthetic constant-ω (no Ca, rate-PVA, burn-in 3 s):")
    for r in s1["synthetic_rows"]:
        if r["label"] != "no_ca":
            continue
        flag = "PASS" if r["passed"] else "FAIL"
        lines.append(f"  - ω={r['omega']} rad/s: gain_slope={r['gain_slope']:.4f}, "
                     f"R_mean={r['R_mean']:.4f}, {flag}")
    lines.append(f"- Synthetic ω-range check (all of 0.2–4 rad/s): "
                 f"{'PASS' if s1['synthetic_passed'] else 'FAIL'}")
    if s1.get("synthetic_gcamp"):
        lines.append("- Descriptive GCaMP6f synthetic (not a gate):")
        for r in s1["synthetic_rows"]:
            if r["label"] != "gcamp6f":
                continue
            lines.append(f"  - ω={r['omega']} rad/s: gain_slope={r['gain_slope']:.4f}, R_mean={r['R_mean']:.4f}")
    lines.append(f"- Held-out Dark EB fly-mean: gain_slope={s1['test']['gain_slope']:.4f}, "
                 f"corr_w={s1['test']['corr_w']:.4f}, n_flies={s1['test']['n_flies']}")
    lines.append(f"- Descriptive held-out: ratio-gain={s1['test']['gain']:.4f}, "
                 f"rms_w={s1['test']['rms_w']:.4f}, delay_s={s1['test'].get('delay_s', float('nan')):.4f}, "
                 f"R_mean={s1['test'].get('R_mean', float('nan')):.4f}, "
                 f"drift_dark={s1['test'].get('drift_dark', float('nan')):.4f}")
    gate = s1["gate_passed"]
    lines.append(f"- Official Stage 1 gate: **{'PASS' if gate else 'FAIL'}** "
                 f"(need gain_slope in [0.5, 2] and corr_w > 0 on held-out; synthetic ω-range must also pass).")
    if s1.get("noise_probe"):
        npb = s1["noise_probe"]
        lines.append(f"- Descriptive Stage 1 noise probe (σ=0.25): "
                     f"ω=0 R={npb['omega_0']['R_mean']:.4f}, rms_w={npb['omega_0']['rms_w']:.4f}; "
                     f"ω=1 R={npb['omega_1']['R_mean']:.4f}, rms_w={npb['omega_1']['rms_w']:.4f}")
    lines.append("")
    if stage2 is None:
        if not gate:
            lines.append("## Verdict")
            lines.append("**MODEL BUG.** Stage 1 failed the locked held-out gate and/or the synthetic ω-range check. "
                         "Stage 2 was not run. This is not a connectome / wiring result.")
        else:
            lines.append("## Verdict")
            lines.append("Stage 1 passed; Stage 2 was not recorded.")
    else:
        lines.append("## Stage 2 — cleanup / stability (tracking metrics descriptive only)")
        lines.append("Primary endpoint Q = drift_dark / max(R_mean, 0.05), lower is better. "
                     "gain_slope/corr_w cannot declare a wiring win.")
        for sex in ("male", "female"):
            if sex not in stage2:
                continue
            block = stage2[sex]
            lines.append(f"### {sex}")
            for arm, val in block.get("arms", {}).items():
                chs = val.get("chosen", {})
                sm = val.get("test_seedmean", {})
                lines.append(f"- {arm}: τ_n={chs.get('tau_n')} s, j_scale={chs.get('j_scale')}, "
                             f"Q={sm.get('Q', float('nan')):.4f}, R_mean={sm.get('R_mean', float('nan')):.4f}, "
                             f"drift_dark={sm.get('drift_dark', float('nan')):.4f} "
                             f"(descriptive gain_slope={sm.get('gain_slope', float('nan')):.4f})")
            if sex == "male":
                lines.append(f"- Official male win: **{'YES' if block.get('win') else 'NO'}**")
                if block.get("comparisons"):
                    for ctrl, boot in block["comparisons"].items():
                        lines.append(f"  - vs {ctrl}: mean ΔQ={boot.get('mean', float('nan')):.4f}, "
                                     f"CI=[{boot.get('lo', float('nan')):.4f}, {boot.get('hi', float('nan')):.4f}], "
                                     f"signed_better={boot.get('signed_better')}")
                lines.append(f"- Pathology clause (REAL_SIGNED R_mean>0.15 and noise ω=0 R>0.15): "
                             f"{'PASS' if block.get('pathology_ok') else 'FAIL'}")
        lines.append("")
        lines.append("## Verdict")
        win = bool(stage2.get("male", {}).get("win"))
        if win:
            lines.append("**Stage 1 PASS and Stage 2 WIN** (real signed cleanup/stability beat all three controls on Q, Bonferroni, pathology ok). Tracking is still partly hard-coded and is not the wiring claim.")
        else:
            lines.append("**Stage 1 PASS, Stage 2 no win.** Real signed recurrence did not officially beat all controls on cleanup/stability. No tracking-based wiring claim.")
    lines.append("")
    path.write_text("\n".join(lines) + "\n")
    (HERE / "RESULTS.md").write_text(path.read_text())


def main():
    t0 = time.time()
    rec, h = require_freeze()
    OUT.mkdir(parents=True, exist_ok=True)
    log("v4 freeze ok", rec.replace("\n", " | "))
    trials, alignments = load_eb_trials()
    train = [tr for tr in trials if tr["split"] == "train"]
    test = [tr for tr in trials if tr["split"] == "test"]
    data_df = data_rows(trials, alignments)
    data_df.to_csv(OUT / "data_trial_metrics.csv", index=False)
    data_train = fly_means(data_df[data_df["split"] == "train"])
    data_test = fly_means(data_df[data_df["split"] == "test"])
    data_train.to_csv(OUT / "data_train_fly_means.csv", index=False)
    data_test.to_csv(OUT / "data_test_fly_means.csv", index=False)
    data_gs_train = nanmean(data_train["gain_slope"])
    log("DATA train gain_slope", data_gs_train, "corr", nanmean(data_train["corr_w"]))
    log("DATA test gain_slope", nanmean(data_test["gain_slope"]), "corr", nanmean(data_test["corr_w"]))

    grid_rows = []
    n_done = 0
    n_tot = len(TAU_GRID) * len(JSCALE_GRID) * len(P_GRID)
    for tau_n in TAU_GRID:
        for j_scale in JSCALE_GRID:
            for pol in P_GRID:
                _, fm, sm = eval_ring_on_trials(train, alignments, tau_n, pol, j_scale)
                row = dict(tau_n=tau_n, j_scale=j_scale, pol=pol, **sm)
                grid_rows.append(row)
                n_done += 1
                if n_done == 1:
                    # crude remaining-time check
                    elapsed = time.time() - t0
                    est = elapsed * (n_tot / max(n_done, 1)) * 3  # allow stage2 factor
                    log("smoke first grid point", elapsed, "s; rough full-run est", est, "s")
                    if est > MAX_CPU_S:
                        raise SystemExit(f"estimated wall {est:.0f}s > {MAX_CPU_S}s; package for Kaggle instead.")
                if n_done % 4 == 0 or n_done == n_tot:
                    log("  grid", n_done, "/", n_tot, "last gs", sm["gain_slope"], "corr", sm["corr_w"])
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(OUT / "stage1_train_grid.csv", index=False)
    chosen = select_grid_stage1(grid_rows, data_gs_train)
    log("chosen", {k: chosen[k] for k in ("tau_n", "j_scale", "pol", "gain_slope", "corr_w")})

    syn_rows, syn_ok = synthetic_omega_range(chosen["tau_n"], chosen["pol"], chosen["j_scale"])
    pd.DataFrame(syn_rows).to_csv(OUT / "stage1_synthetic.csv", index=False)
    log("synthetic range passed", syn_ok)
    for r in syn_rows:
        if r["label"] == "no_ca":
            log("  syn", r["omega"], "gs", r["gain_slope"], "R", r["R_mean"], "pass", r["passed"])

    probe = noise_probe_ring(chosen["tau_n"], chosen["pol"], chosen["j_scale"], seed=0)
    log("stage1 noise probe", probe)

    # held-out once after selection + synthetic
    _, train_fm, train_sm = eval_ring_on_trials(train, alignments, chosen["tau_n"], chosen["pol"], chosen["j_scale"])
    test_df, test_fm, test_sm = eval_ring_on_trials(test, alignments, chosen["tau_n"], chosen["pol"], chosen["j_scale"])
    train_fm.to_csv(OUT / "stage1_train_fly_means.csv", index=False)
    test_fm.to_csv(OUT / "stage1_test_fly_means.csv", index=False)
    test_df.to_csv(OUT / "stage1_test_trial_metrics.csv", index=False)
    gate = bool(
        syn_ok
        and np.isfinite(test_sm["gain_slope"]) and 0.5 <= test_sm["gain_slope"] <= 2.0
        and np.isfinite(test_sm["corr_w"]) and test_sm["corr_w"] > 0
    )
    log("Stage 1 official gate", gate, "test gs", test_sm["gain_slope"], "corr", test_sm["corr_w"], "syn", syn_ok)

    stage1 = dict(
        chosen=dict(tau_n=chosen["tau_n"], j_scale=chosen["j_scale"], pol=chosen["pol"]),
        train=train_sm,
        test=test_sm,
        synthetic_rows=syn_rows,
        synthetic_passed=syn_ok,
        synthetic_gcamp=True,
        noise_probe=probe,
        gate_passed=gate,
        data_train=dict(gain_slope=float(data_gs_train), corr_w=float(nanmean(data_train["corr_w"]))),
        data_test=dict(gain_slope=float(nanmean(data_test["gain_slope"])),
                       corr_w=float(nanmean(data_test["corr_w"]))),
    )
    (OUT / "stage1_summary.json").write_text(json.dumps(stage1, indent=2, default=str))

    stage2 = None
    if gate:
        log("Stage 1 passed; running Stage 2")
        stage2 = {}
        for sex in ("male", "female"):
            core = load_core_v4(sex)
            block = dict(arms={}, comparisons={}, win=False, pathology_ok=False)
            fly_Q = {}
            for arm in ARMS:
                # select tau_n, j_scale on train, seed 0, p frozen
                sel_rows = []
                W0s, b0 = build_arm(core, arm, 0, 1.0)  # will rescale per j_scale below via rebuild
                for tau_n in TAU_GRID:
                    for j_scale in JSCALE_GRID:
                        W, b = build_arm(core, arm, 0, j_scale)
                        _, fm, sm = eval_arm_on_trials(train, alignments, W, b, core, tau_n, chosen["pol"])
                        sel_rows.append(dict(tau_n=tau_n, j_scale=j_scale, pol=chosen["pol"], **sm))
                pick = select_grid_stage2(sel_rows)
                pd.DataFrame(sel_rows).to_csv(OUT / f"stage2_{sex}_{arm}_train_grid.csv", index=False)
                # evaluate seeds 0..7 on held-out
                seed_sms = []
                seed_fms = []
                noise = []
                for seed in SEEDS:
                    W, b = build_arm(core, arm, seed, pick["j_scale"])
                    _, fm, sm = eval_arm_on_trials(test, alignments, W, b, core, pick["tau_n"], chosen["pol"])
                    fm = fm.copy()
                    fm["seed"] = seed
                    seed_fms.append(fm)
                    seed_sms.append(sm)
                    noise.append(noise_probe_core(W, b, core, pick["tau_n"], chosen["pol"], seed))
                fmc = pd.concat(seed_fms, ignore_index=True)
                # seed-mean per fly, then fly-mean
                fly_seed_mean = fmc.groupby("fly")[["gain_slope", "corr_w", "gain", "rms_w",
                                                    "delay_s", "tau_amp", "drift_dark", "R_mean"]].mean()
                sm_mean = summary_from_fm(fly_seed_mean.reset_index())
                sm_mean["Q"] = Q_from_summary(sm_mean)
                q_per_fly = {fly: Q_from_fly(row) for fly, row in fly_seed_mean.iterrows()}
                fly_Q[arm] = q_per_fly
                noise_R0 = float(np.nanmean([n["omega_0"]["R_mean"] for n in noise]))
                block["arms"][arm] = dict(
                    chosen=dict(tau_n=pick["tau_n"], j_scale=pick["j_scale"], pol=chosen["pol"]),
                    train_selected=pick,
                    test_seedmean=sm_mean,
                    noise_R_mean_omega0=noise_R0,
                    q_per_fly=q_per_fly,
                )
                fly_seed_mean.to_csv(OUT / f"stage2_{sex}_{arm}_test_fly_seedmean.csv", index=True)
                log(sex, arm, "Q", sm_mean["Q"], "R", sm_mean["R_mean"], "gs", sm_mean["gain_slope"])
            if sex == "male":
                signed_q = block["arms"]["REAL_SIGNED"]["test_seedmean"]["Q"]
                signed_R = block["arms"]["REAL_SIGNED"]["test_seedmean"]["R_mean"]
                signed_noise_R0 = block["arms"]["REAL_SIGNED"]["noise_R_mean_omega0"]
                pathology_ok = bool(np.isfinite(signed_R) and signed_R > R_PATH_MIN
                                    and np.isfinite(signed_noise_R0) and signed_noise_R0 > R_PATH_MIN)
                block["pathology_ok"] = pathology_ok
                flies = list(fly_Q["REAL_SIGNED"].keys())
                q_sig = np.array([fly_Q["REAL_SIGNED"][f] for f in flies], float)
                all_better = True
                for ctrl in ("REAL_UNSIGNED", "DEG", "RANDSIGN"):
                    q_c = np.array([fly_Q[ctrl][f] for f in flies], float)
                    boot = v3.bootstrap_diff(q_c, q_sig, n=N_BOOT, seed=RNG_ROOT, level=1.0 - ALPHA / N_CTRL)
                    block["comparisons"][ctrl] = boot
                    if not boot.get("signed_better"):
                        all_better = False
                block["win"] = bool(pathology_ok and all_better)
                log("male pathology", pathology_ok, "win", block["win"])
            stage2[sex] = block
        (OUT / "stage2_summary.json").write_text(json.dumps(stage2, indent=2, default=str))
    else:
        log("Stage 1 failed; Stage 2 not run")

    elapsed = time.time() - t0
    log("wall_s", elapsed)
    write_results(OUT / "RESULTS.md", rec, h, stage1, stage2)
    with open(OUT / "run.log", "w") as f:
        f.write(f"wall_s {elapsed}\ngate {gate}\n")
    log("wrote RESULTS.md")


if __name__ == "__main__":
    main()

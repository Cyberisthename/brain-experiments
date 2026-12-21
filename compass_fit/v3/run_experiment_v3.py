#!/usr/bin/env python3
"""Compass v3 official run. Refuse to start unless PREREG.md is frozen.

Stage 1: hand-built EB ring, fit on TE Dark train, gate on held-out.
Stage 2: only if Stage 1 official gate passes.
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
import run_experiment as v1

OUT = Path(os.environ.get("COMPASS_FIT_V3_OUT", str(HERE / "out")))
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
PSI_DEG = (4.0, 7.0, 10.0, 15.0)
TAU_GRID = (0.05, 0.15, 0.30, 0.60)
GABS_GRID = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
P_GRID = (+1, -1)
SEEDS = list(range(8))
ARMS = ["REAL_SIGNED", "REAL_UNSIGNED", "DEG", "RANDSIGN"]
SEXES = ["male", "female"]  # male primary
PRIOR = {
    "acetylcholine": 1.0,
    "gaba": -1.0,
    "glutamate": -0.5,
    "dopamine": 0.0,
    "serotonin": 0.0,
    "octopamine": 0.0,
}
INIT_TYPES = {"EPG", "EPGt", "PEG", "PEN_a(PEN1)", "PEN_b(PEN2)"}
N_BOOT = 1000
ALPHA = 0.05
N_CTRL = 3  # Bonferroni


def require_freeze():
    if not FREEZE.exists() or not FROZEN.exists():
        raise SystemExit("v3 PREREG.freeze / PREREG.frozen.md missing; refuse to run.")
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


def roll_frac(a, psi, dphi):
    """Circular linear interpolation. Positive psi shifts the bump toward +phi."""
    n = a.shape[0]
    s = float(psi) / dphi
    i0 = int(math.floor(s))
    f = s - i0
    return (1.0 - f) * np.roll(a, i0) + f * np.roll(a, i0 + 1)


def build_ring_W():
    phi = 2.0 * math.pi * np.arange(RING_N) / RING_N
    dphi = 2.0 * math.pi / RING_N
    W = np.zeros((RING_N, RING_N))
    for i in range(RING_N):
        for j in range(RING_N):
            W[i, j] += RING_JEE * math.exp((math.cos(phi[i] - phi[j]) - 1.0) / RING_WE)
        W[i, :] -= RING_JIE
    return W, phi, dphi


def simulate_ring(omega, dt, tau_n, g_w, pol, psi, tau_ca_s, theta0=0.0):
    W, phi, dphi = build_ring_W()
    T = len(omega)
    alpha = 1.0 - math.exp(-dt / tau_n)
    om = np.nan_to_num(np.asarray(omega, float), nan=0.0)
    x = A0 * np.maximum(0.0, np.cos(phi - theta0))
    X = np.empty((T, RING_N))
    for t in range(T):
        a = np.maximum(x, 0.0)
        o = om[t]
        L = g_w * max(pol * o, 0.0)
        R = g_w * max(-pol * o, 0.0)
        I = L * roll_frac(a, psi, dphi) + R * roll_frac(a, -psi, dphi)
        x = (1.0 - alpha) * x + alpha * np.tanh(W @ x + I)
        X[t] = x
    if tau_ca_s is None or tau_ca_s <= 1e-8:
        C = np.maximum(X, 0.0)
    else:
        C = v1.calcium_filter(X, dt, tau_ca_s)
    th, R = v1.pva(C, phi)
    thr, Rr = v1.pva(np.maximum(X, 0.0), phi)
    return th, R, thr, Rr


def theta0_from_trial(tr):
    ang = tr["angle"]
    m = np.isfinite(ang)
    if not m.any():
        return 0.0
    return float(ang[np.argmax(m)])


def gain_slope_corr(om_bump, om_fly, turning):
    a = om_bump[turning]
    b = om_fly[turning]
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    out_s, out_c = float("nan"), float("nan")
    if a.size < v1.MIN_TURN_FRAMES:
        return out_s, out_c
    denom = float(np.dot(b, b))
    if denom > 1e-12:
        out_s = float(np.dot(a, b) / denom)
    if a.std() > 1e-12 and b.std() > 1e-12:
        out_c = float(np.corrcoef(a, b)[0, 1])
    return out_s, out_c


def attach_v3_metrics(met, dec):
    met = dict(met)
    use = (~dec["excl"]) & np.isfinite(dec["om_fly"]) & np.isfinite(dec["om_bump"])
    turning = use & (np.abs(dec["om_fly"]) > v1.TURN_TH)
    gs, _c = gain_slope_corr(dec["om_bump"], dec["om_fly"], turning)
    met["gain_slope"] = gs
    # corr_w from v1 trial_metrics is already Pearson on turning frames
    quiet = use & (np.abs(dec["om_fly"]) <= v1.TURN_TH)
    if int(quiet.sum()) >= 5:
        met["drift_dark"] = float(np.mean(np.abs(dec["om_bump"][quiet])))
    else:
        met["drift_dark"] = float("nan")
    return met


def metrics_from_model_trace(tr, align, th, R):
    dec_data = v1.decode_te_trial(tr, align)
    om_bump = v1.omega_from_angle(th, tr["t"])
    dec_m = dict(t=tr["t"], angle=tr["angle"], theta=th, amp=R,
                 om_fly=dec_data["om_fly"], om_bump=om_bump,
                 excl=dec_data["excl"], dt=tr["dt"])
    return attach_v3_metrics(v1.trial_metrics(dec_m), dec_m)


def ring_metrics_for_trial(tr, align, tau_n, g_w, pol, psi):
    dec_data = v1.decode_te_trial(tr, align)
    ind = tr["cmap"]["epg_indicator"]
    if ind not in v1.HALF_LIFE:
        ind = "GCaMP6f"
    th, R, _, _ = simulate_ring(
        dec_data["om_fly"], tr["dt"], tau_n, g_w, pol, psi,
        v1.tau_ca(ind), theta0=theta0_from_trial(tr),
    )
    return metrics_from_model_trace(tr, align, th, R)


def synthetic_check(tau_n, g_w, pol, psi):
    dt = 0.092
    T = int(20.0 / dt)
    t = np.arange(T) * dt
    om = np.full(T, 1.0)
    th, _, thr, Rr = simulate_ring(om, dt, tau_n, g_w, pol, psi, tau_ca_s=1e-6, theta0=0.0)
    om_b = v1.omega_from_angle(thr, t)
    m = np.isfinite(om_b) & (t > 3.0)
    gs, cc = gain_slope_corr(om_b, om, m)
    # also abs-ratio descriptive
    ratio = float(np.mean(np.abs(om_b[m])) / (np.mean(np.abs(om[m])) + 1e-12)) if m.sum() else float("nan")
    Rmean = float(Rr[t > 3.0].mean())
    passed = bool(np.isfinite(gs) and 0.5 <= gs <= 2.0 and Rmean > 0.3)
    return dict(gain_slope=gs, corr_w=cc, gain_ratio=ratio, R_mean=Rmean,
                passed=passed, dt=dt, T_s=20.0, omega=1.0,
                tau_n=tau_n, g_w=g_w, pol=pol, psi_deg=math.degrees(psi))


def load_eb_trials():
    trials = [tr for tr in v1.load_te_trials() if tr["region"] == "PEN1-EB" and tr["cond"] == "Dark"]
    # alignments: all Dark trials of that fly (EB)
    by = defaultdict(list)
    for tr in trials:
        by[tr["fly"]].append(tr)
    alignments = {}
    for fly, flist in by.items():
        alignments[fly] = v1.fly_alignment(flist)
    return trials, alignments


def data_rows(trials, alignments):
    rows = []
    for tr in trials:
        dec = v1.decode_te_trial(tr, alignments[tr["fly"]])
        met = attach_v3_metrics(v1.trial_metrics(dec), dec)
        met.update(region=tr["region"], fly=tr["fly"], trial=tr["trial"],
                   split=tr["split"], dt=tr["dt"], n_frames=len(tr["t"]),
                   epg_indicator=tr["cmap"]["epg_indicator"],
                   align_R=alignments[tr["fly"]]["resultant"])
        rows.append(met)
    return pd.DataFrame(rows)


def fly_means(df, keys=("gain_slope", "corr_w", "gain", "rms_w", "delay_s", "tau_amp", "drift_dark")):
    if df is None or len(df) == 0:
        return pd.DataFrame()
    g = df.groupby("fly", sort=False)
    out = g[list(keys)].mean().reset_index()
    out["n_trials"] = g.size().values
    if "split" in df.columns:
        out["split"] = g["split"].first().values
    return out


def nanmean(xs):
    a = np.asarray(xs, float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


def interval_dist(x, lo=0.5, hi=2.0):
    if not np.isfinite(x):
        return 1e9
    if lo <= x <= hi:
        return 0.0
    if x < lo:
        return lo - x
    return x - hi


def select_grid(rows, data_gs_train):
    """rows: list of dicts with tau_n, g_w, pol, psi_deg, gain_slope, corr_w."""
    def key(r):
        gs = r.get("gain_slope", float("nan"))
        cw = r.get("corr_w", float("nan"))
        in_win = int(np.isfinite(gs) and np.isfinite(cw) and 0.5 <= gs <= 2.0 and cw > 0)
        # sort: in_win first (higher better) => use negative
        d_gs = abs(gs - data_gs_train) if (np.isfinite(gs) and np.isfinite(data_gs_train)) else 1e9
        d_int = interval_dist(gs)
        cw_s = cw if np.isfinite(cw) else -1e9
        return (
            -in_win,
            d_int,          # 0 if in window; else used when no in-window point
            -cw_s,
            d_gs,
            abs(r["g_w"]),
            r["tau_n"],
            abs(r["psi_deg"] - 7.0),
            0 if r["pol"] == 1 else 1,
        )
    return min(rows, key=key)


def eval_ring_on_trials(trials, alignments, tau_n, g_w, pol, psi):
    rows = []
    for tr in trials:
        met = ring_metrics_for_trial(tr, alignments[tr["fly"]], tau_n, g_w, pol, psi)
        met.update(fly=tr["fly"], trial=tr["trial"], split=tr["split"])
        rows.append(met)
    df = pd.DataFrame(rows)
    fm = fly_means(df)
    summary = dict(
        n_flies=int(len(fm)),
        gain_slope=nanmean(fm["gain_slope"]),
        corr_w=nanmean(fm["corr_w"]),
        gain=nanmean(fm["gain"]),
        rms_w=nanmean(fm["rms_w"]),
        delay_s=nanmean(fm["delay_s"]),
        tau_amp=nanmean(fm["tau_amp"]),
        drift_dark=nanmean(fm["drift_dark"]),
    )
    return df, fm, summary


# -------------------- Stage 2 connectome --------------------

def v3_sign(label, conf):
    lab = str(label).lower() if label is not None else ""
    prior = 0.0
    for k, v in PRIOR.items():
        if k in lab:
            prior = v
            break
    c = float(conf) if np.isfinite(conf) else 0.0
    return prior * c


def spectral_scale(W, rho=RHO):
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigs
    M = sp.csr_matrix(W)
    try:
        r = abs(eigs(M, k=1, which="LM", return_eigenvectors=False, maxiter=8000, tol=1e-6)[0])
        r = float(r)
    except Exception:
        ev = np.linalg.eigvals(np.asarray(W))
        r = float(np.max(np.abs(ev)))
    if not np.isfinite(r) or r <= 1e-12:
        r = 1.0
    return np.asarray(W, float) * (rho / r), r


def load_core_v3(sex):
    z = np.load(CF / "data" / f"{sex}_compass_prob.npz", allow_pickle=True)
    types = np.asarray(z["types"]).astype(str)
    labels = np.asarray(z["nt_label"]).astype(str)
    conf = z["nt_conf"].astype(float)
    signs = np.array([v3_sign(l, c) for l, c in zip(labels, conf)], float)
    pre = z["pre"].astype(int)
    post = z["post"].astype(int)
    count = z["count"].astype(float)
    w_signed = count * signs[pre]
    N = len(types)
    W_s = np.zeros((N, N), float)
    W_u = np.zeros((N, N), float)
    np.add.at(W_s, (post, pre), w_signed)
    np.add.at(W_u, (post, pre), count)
    W_s, r_s = spectral_scale(W_s)
    W_u, r_u = spectral_scale(W_u)
    phi = z["phi"].astype(float)
    epg = z["epg_mask"].astype(bool) & np.isfinite(phi)
    core = dict(
        W_signed=W_s, W_unsigned=W_u,
        pre=pre, post=post, count=count, w_signed=w_signed,
        signs=signs, phi=phi, epg=epg, types=types,
        expected_sign=signs,
        epg_idx=np.where(epg)[0],
        raw_radius_signed=r_s, raw_radius_unsigned=r_u,
        sex=sex,
    )
    return core


def build_arm(core, arm, seed):
    N = core["W_signed"].shape[0]
    rng = np.random.default_rng(RNG_ROOT + seed)
    if arm == "REAL_SIGNED":
        W = core["W_signed"].copy()
    elif arm == "REAL_UNSIGNED":
        W = core["W_unsigned"].copy()
    elif arm == "DEG":
        pre, post, w, _ = v1.deg(N, core["pre"].copy(), core["post"].copy(),
                                 core["w_signed"].copy(), rng)
        M = np.zeros((N, N), float)
        np.add.at(M, (post, pre), w)
        W, _ = spectral_scale(M)
    elif arm == "RANDSIGN":
        p_inh = float((core["signs"] < 0).mean())
        signs = np.where(rng.random(N) < p_inh, -1.0, 1.0)
        w = core["count"] * signs[core["pre"]]
        M = np.zeros((N, N), float)
        np.add.at(M, (core["post"], core["pre"]), w)
        W, _ = spectral_scale(M)
    else:
        raise ValueError(arm)
    b = rng.uniform(-0.1, 0.1, N)
    return W, b


def interp_circle(phi_src, a_src, phi_q):
    order = np.argsort(phi_src)
    p = phi_src[order]
    a = a_src[order]
    twopi = 2.0 * math.pi
    p_ext = np.concatenate([p - twopi, p, p + twopi])
    a_ext = np.concatenate([a, a, a])
    qq = np.mod(phi_q + math.pi, twopi) - math.pi
    # phi_src is already in [-pi, pi] typically; interp needs matching wrap
    return np.interp(qq, p_ext, a_ext)


def shift_current_core(x, omega, g_w, pol, psi, core):
    N = x.shape[0]
    if not np.isfinite(omega) or g_w == 0.0:
        return np.zeros(N)
    L = g_w * max(pol * omega, 0.0)
    R = g_w * max(-pol * omega, 0.0)
    if L == 0.0 and R == 0.0:
        return np.zeros(N)
    idx = core["epg_idx"]
    a = np.maximum(x[idx], 0.0)
    phi = core["phi"][idx]
    I = np.zeros(N)
    I[idx] = (L * interp_circle(phi, a, phi - psi)
              + R * interp_circle(phi, a, phi + psi))
    return I


def initial_state_core(core, theta0):
    N = core["phi"].shape[0]
    x = np.zeros(N)
    m = np.isin(core["types"], list(INIT_TYPES)) & np.isfinite(core["phi"])
    x[m] = A0 * np.maximum(0.0, np.cos(core["phi"][m] - theta0))
    return x


def simulate_core(W, b, core, omega, dt, tau_n, g_w, pol, psi, tau_ca_s, theta0=0.0):
    N = W.shape[0]
    T = len(omega)
    alpha = 1.0 - math.exp(-dt / tau_n)
    om = np.nan_to_num(np.asarray(omega, float), nan=0.0)
    x = initial_state_core(core, theta0)
    X = np.empty((T, N))
    for t in range(T):
        I = shift_current_core(x, om[t], g_w, pol, psi, core)
        x = (1.0 - alpha) * x + alpha * np.tanh(W @ x + I + b)
        X[t] = x
    C = v1.calcium_filter(X, dt, tau_ca_s)
    idx = core["epg_idx"]
    th, R = v1.pva(C[:, idx], core["phi"][idx])
    return th, R


def core_metrics_for_trial(tr, align, W, b, core, tau_n, g_w, pol, psi):
    dec_data = v1.decode_te_trial(tr, align)
    ind = tr["cmap"]["epg_indicator"]
    if ind not in v1.HALF_LIFE:
        ind = "GCaMP6f"
    th, R = simulate_core(W, b, core, dec_data["om_fly"], tr["dt"], tau_n, g_w, pol, psi,
                          v1.tau_ca(ind), theta0=theta0_from_trial(tr))
    return metrics_from_model_trace(tr, align, th, R)


def eval_arm_on_trials(trials, alignments, W, b, core, tau_n, g_w, pol, psi):
    rows = []
    for tr in trials:
        met = core_metrics_for_trial(tr, alignments[tr["fly"]], W, b, core, tau_n, g_w, pol, psi)
        met.update(fly=tr["fly"], trial=tr["trial"], split=tr["split"])
        rows.append(met)
    df = pd.DataFrame(rows)
    fm = fly_means(df)
    summary = dict(
        n_flies=int(len(fm)),
        gain_slope=nanmean(fm["gain_slope"]),
        corr_w=nanmean(fm["corr_w"]),
        gain=nanmean(fm["gain"]),
        rms_w=nanmean(fm["rms_w"]),
        delay_s=nanmean(fm["delay_s"]),
        tau_amp=nanmean(fm["tau_amp"]),
        drift_dark=nanmean(fm["drift_dark"]),
    )
    return df, fm, summary


def bootstrap_diff(e_ctrl, e_sig, n=N_BOOT, seed=RNG_ROOT, level=1.0 - ALPHA / N_CTRL):
    rng = np.random.default_rng(seed)
    e_ctrl = np.asarray(e_sig) * 0 + np.asarray(e_ctrl)  # shape align
    e_ctrl = np.asarray(e_ctrl, float)
    e_sig = np.asarray(e_sig, float)
    d0 = e_ctrl - e_sig
    m = np.isfinite(d0)
    d0 = d0[m]
    if d0.size < 2:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"),
                    excludes0_bonferroni=False, n=int(d0.size))
    boots = np.empty(n)
    idx = np.arange(d0.size)
    for i in range(n):
        boots[i] = rng.choice(d0, size=d0.size, replace=True).mean()
    lo = float(np.quantile(boots, (1.0 - level) / 2.0))
    hi = float(np.quantile(boots, 1.0 - (1.0 - level) / 2.0))
    return dict(mean=float(d0.mean()), lo=lo, hi=hi,
                excludes0_bonferroni=bool(lo > 0.0 or hi < 0.0),
                signed_better=bool(lo > 0.0),
                n=int(d0.size), level=level)


def order_of_magnitude_off(model_gs, data_gs, model_rms, data_rms):
    """True if signed model is an order of magnitude off on gain_slope or RMS_ω."""
    flags = []
    if np.isfinite(model_gs) and np.isfinite(data_gs) and abs(data_gs) > 1e-6:
        flags.append(abs(model_gs) > 10.0 * max(abs(data_gs), 0.05) or
                     (abs(data_gs) > 0.05 and abs(model_gs) < 0.1 * abs(data_gs)))
    if np.isfinite(model_rms) and np.isfinite(data_rms) and data_rms > 1e-6:
        flags.append(model_rms > 10.0 * data_rms or model_rms < 0.1 * data_rms)
    return bool(any(flags))


def write_results(path, rec, h, stage1, stage2=None):
    lines = []
    lines.append("# RESULTS: Compass v3 (EB-only)")
    lines.append("")
    lines.append("Official one-shot run after freezing `v3/PREREG.md`.")
    lines.append(f"- Freeze: `sha256 {h}`")
    lines.append(f"- `{rec}`")
    lines.append("- Exploratory STUDY.md numbers were not official and were not used as held-out scores.")
    lines.append("- All numbers below follow the frozen plan. No post-hoc retune.")
    lines.append("")
    lines.append("## Stage 1 — hand-built ring (official gate = held-out Dark EB)")
    s1 = stage1
    lines.append(f"- Selected (train only): ψ={s1['chosen']['psi_deg']}°, τ_n={s1['chosen']['tau_n']} s, "
                 f"g_ω={s1['chosen']['g_w']}, p={s1['chosen']['pol']}")
    lines.append(f"- Train Dark EB fly-mean: gain_slope={s1['train']['gain_slope']:.4f}, "
                 f"corr_w={s1['train']['corr_w']:.4f}, n_flies={s1['train']['n_flies']}")
    syn = s1["synthetic"]
    lines.append(f"- Synthetic ω=+1 (selected params, no Ca): gain_slope={syn['gain_slope']:.4f}, "
                 f"R_mean={syn['R_mean']:.4f}, passed={syn['passed']}")
    lines.append(f"- Held-out Dark EB fly-mean: gain_slope={s1['test']['gain_slope']:.4f}, "
                 f"corr_w={s1['test']['corr_w']:.4f}, n_flies={s1['test']['n_flies']}")
    lines.append(f"- Descriptive held-out: ratio-gain={s1['test']['gain']:.4f}, "
                 f"rms_w={s1['test']['rms_w']:.4f}, delay_s={s1['test']['delay_s']:.4f}")
    lines.append(f"- Official Stage 1 gate: **{'PASS' if s1['gate_passed'] else 'FAIL'}** "
                 f"(need gain_slope in [0.5, 2] and corr_w > 0 on held-out; "
                 f"synthetic must also pass).")
    if not s1["gate_passed"]:
        lines.append("")
        lines.append("## Verdict")
        lines.append("**MODEL BUG.** Stage 1 failed the locked held-out gate. "
                     "Stage 2 was not run. This is not a connectome / wiring result.")
    else:
        lines.append("")
        lines.append("## Stage 2 — wiring contrast (male primary)")
        st = stage2
        for sex in SEXES:
            lines.append(f"### {sex}")
            ch = st["chosen"][sex]
            for arm, val in ch.items():
                lines.append(f"- {arm} train-selected: τ_n={val['tau_n']} s, g_ω={val['g_w']}, "
                             f"p={val['pol']}, train gain_slope={val['train_gain_slope']:.4f}, "
                             f"train corr_w={val['train_corr_w']:.4f}")
            lines.append("Held-out seed-mean fly means:")
            hm = st["heldout_summary"][sex]
            for arm, val in hm.items():
                lines.append(f"- {arm}: E={val['E']:.4f}, gain_slope={val['gain_slope']:.4f}, "
                             f"corr_w={val['corr_w']:.4f}, rms_w={val['rms_w']:.4f}")
        lines.append("")
        lines.append("Primary E = mean |gain_slope_model − gain_slope_data| on 7 held-out flies, male, seed-mean.")
        win = st["win"]
        for ctrl, bd in win["comparisons"].items():
            lines.append(f"- E({ctrl}) − E(REAL_SIGNED) = {bd['mean']:.4f} "
                         f"(Bonferroni interval [{bd['lo']:.4f}, {bd['hi']:.4f}], "
                         f"excludes 0: {bd['excludes0_bonferroni']}, signed better: {bd.get('signed_better')})")
        lines.append(f"- Order-of-magnitude-off caveat: {win['oom_off']}")
        lines.append(f"- Official Stage 2 win: **{win['official_win']}**")
        lines.append("")
        lines.append("## Verdict")
        if win["official_win"]:
            lines.append("Stage 1 passed. On the locked male held-out test, confidence-weighted "
                         "REAL_SIGNED beat all three controls on E after Bonferroni, and was not "
                         "an order of magnitude off. Female numbers are a robustness check only.")
        else:
            lines.append("Stage 1 passed (the integrator works), but REAL_SIGNED did not meet "
                         "the locked win rule against the controls (or hit the magnitude caveat). "
                         "That is a wiring-contrast result, not a model bug.")
    path.write_text("\n".join(lines) + "\n")


def main():
    t_wall0 = time.time()
    rec, h = require_freeze()
    OUT.mkdir(parents=True, exist_ok=True)
    logf = (OUT / "run.log").open("w")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log("freeze", rec)
    log("loading PEN1-EB Dark trials")
    trials, alignments = load_eb_trials()
    train = [tr for tr in trials if tr["split"] == "train"]
    test = [tr for tr in trials if tr["split"] == "test"]
    log("n trials", len(trials), "train", len(train), "test", len(test),
        "train flies", sorted({tr['fly'] for tr in train}),
        "test flies", sorted({tr['fly'] for tr in test}))

    data_df = data_rows(trials, alignments)
    data_df.to_csv(OUT / "data_trial_metrics.csv", index=False)
    data_fm = fly_means(data_df)
    data_fm.to_csv(OUT / "data_fly_means.csv", index=False)
    data_train = fly_means(data_df[data_df.split == "train"])
    data_test = fly_means(data_df[data_df.split == "test"])
    data_gs_train = nanmean(data_train["gain_slope"])
    data_gs_test = nanmean(data_test["gain_slope"])
    log("DATA train gain_slope", data_gs_train, "corr", nanmean(data_train["corr_w"]))
    log("DATA test gain_slope", data_gs_test, "corr", nanmean(data_test["corr_w"]))

    # ---- Stage 1 grid on train only ----
    log("Stage 1 grid", len(PSI_DEG) * len(TAU_GRID) * len(GABS_GRID) * len(P_GRID), "points")
    grid_rows = []
    t_grid0 = time.time()
    # smoke first point to estimate time
    n_done = 0
    for psi_deg in PSI_DEG:
        psi = math.radians(psi_deg)
        for tau_n in TAU_GRID:
            for g_w in GABS_GRID:
                for pol in P_GRID:
                    _, fm, sm = eval_ring_on_trials(train, alignments, tau_n, g_w, pol, psi)
                    row = dict(psi_deg=psi_deg, tau_n=tau_n, g_w=g_w, pol=pol, **sm)
                    grid_rows.append(row)
                    n_done += 1
                    if n_done == 1:
                        # estimate remaining
                        dt1 = time.time() - t_grid0
                        est = dt1 * (len(PSI_DEG) * len(TAU_GRID) * len(GABS_GRID) * len(P_GRID))
                        log(f"first grid point {dt1:.2f}s; estimated Stage 1 grid {est:.1f}s")
                        if est > 3300:
                            raise SystemExit(
                                f"Stage 1 grid estimate {est:.0f}s exceeds ~1h; package for Kaggle instead."
                            )
                    if n_done % 24 == 0:
                        log("  grid", n_done, "last gs", sm["gain_slope"], "corr", sm["corr_w"])
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(OUT / "stage1_train_grid.csv", index=False)
    chosen = select_grid(grid_rows, data_gs_train)
    log("Stage 1 chosen", chosen)
    psi = math.radians(chosen["psi_deg"])
    tau_n, g_w, pol = chosen["tau_n"], chosen["g_w"], chosen["pol"]

    syn = synthetic_check(tau_n, g_w, pol, psi)
    log("synthetic", syn)

    # official held-out, once
    _, train_fm, train_sm = eval_ring_on_trials(train, alignments, tau_n, g_w, pol, psi)
    test_df, test_fm, test_sm = eval_ring_on_trials(test, alignments, tau_n, g_w, pol, psi)
    train_fm.to_csv(OUT / "stage1_train_fly_means.csv", index=False)
    test_fm.to_csv(OUT / "stage1_test_fly_means.csv", index=False)
    test_df.to_csv(OUT / "stage1_test_trial_metrics.csv", index=False)
    gate = bool(
        syn["passed"]
        and np.isfinite(test_sm["gain_slope"]) and 0.5 <= test_sm["gain_slope"] <= 2.0
        and np.isfinite(test_sm["corr_w"]) and test_sm["corr_w"] > 0
    )
    log("Stage 1 official gate", gate, "test gs", test_sm["gain_slope"], "corr", test_sm["corr_w"])

    stage1 = dict(
        chosen=dict(psi_deg=chosen["psi_deg"], tau_n=tau_n, g_w=g_w, pol=pol),
        train=train_sm, test=test_sm, synthetic=syn, gate_passed=gate,
        data_train=dict(gain_slope=data_gs_train, corr_w=nanmean(data_train["corr_w"])),
        data_test=dict(gain_slope=data_gs_test, corr_w=nanmean(data_test["corr_w"])),
    )
    (OUT / "stage1_summary.json").write_text(json.dumps(stage1, indent=2))

    stage2 = None
    if not gate:
        log("Stage 1 FAILED. Stopping. MODEL BUG. Stage 2 not run.")
        write_results(HERE / "RESULTS.md", rec, h, stage1, None)
        write_results(OUT / "RESULTS.md", rec, h, stage1, None)
        log("wrote RESULTS.md; wall", round(time.time() - t_wall0, 1), "s")
        logf.close()
        return

    # ---- Stage 2 ----
    log("Stage 1 passed. Starting Stage 2.")
    cores = {sex: load_core_v3(sex) for sex in SEXES}
    for sex, c in cores.items():
        log(sex, "N", c["W_signed"].shape[0], "raw radius signed/unsigned",
            c["raw_radius_signed"], c["raw_radius_unsigned"],
            "n_inh_neurons", int((c["signs"] < 0).sum()))

    chosen_arms = {sex: {} for sex in SEXES}
    # time estimate: 2 sexes * 4 arms * 48 grid pts
    t2_0 = time.time()
    n2 = 0
    n2tot = len(SEXES) * len(ARMS) * len(TAU_GRID) * len(GABS_GRID) * len(P_GRID)
    for sex in SEXES:
        core = cores[sex]
        for arm in ARMS:
            rows = []
            W0, b0 = build_arm(core, arm, seed=0)
            for tn in TAU_GRID:
                for gw in GABS_GRID:
                    for pv in P_GRID:
                        _, fm, sm = eval_arm_on_trials(train, alignments, W0, b0, core, tn, gw, pv, psi)
                        rows.append(dict(tau_n=tn, g_w=gw, pol=pv, psi_deg=chosen["psi_deg"], **sm))
                        n2 += 1
                        if n2 == 1:
                            est = (time.time() - t2_0) * n2tot
                            log(f"Stage 2 first grid point; estimated {est:.1f}s for train grids")
                            if est > 3300:
                                raise SystemExit(
                                    f"Stage 2 grid estimate {est:.0f}s exceeds ~1h; package for Kaggle instead."
                                )
            pd.DataFrame(rows).to_csv(OUT / f"stage2_{sex}_{arm}_train_grid.csv", index=False)
            ch = select_grid(rows, data_gs_train)
            chosen_arms[sex][arm] = dict(
                tau_n=ch["tau_n"], g_w=ch["g_w"], pol=ch["pol"],
                train_gain_slope=ch["gain_slope"], train_corr_w=ch["corr_w"],
            )
            log("chosen", sex, arm, chosen_arms[sex][arm])

    # held-out, seeds 0-7, once
    heldout = {sex: {arm: [] for arm in ARMS} for sex in SEXES}
    for sex in SEXES:
        core = cores[sex]
        for arm in ARMS:
            par = chosen_arms[sex][arm]
            seed_fly = []
            for seed in SEEDS:
                W, b = build_arm(core, arm, seed=seed)
                _, fm, sm = eval_arm_on_trials(test, alignments, W, b, core,
                                               par["tau_n"], par["g_w"], par["pol"], psi)
                fm = fm.copy()
                fm["seed"] = seed
                fm["arm"] = arm
                fm["sex"] = sex
                seed_fly.append(fm)
                heldout[sex][arm].append(sm)
            pd.concat(seed_fly, ignore_index=True).to_csv(
                OUT / f"stage2_{sex}_{arm}_test_fly_seed.csv", index=False)

    def seed_mean_fly_table(sex, arm):
        parts = []
        for seed in SEEDS:
            # already written; re-read would be messy. Recompute from saved
            pass
        df = pd.read_csv(OUT / f"stage2_{sex}_{arm}_test_fly_seed.csv")
        # seed-mean per fly
        g = df.groupby("fly")[["gain_slope", "corr_w", "gain", "rms_w", "delay_s", "tau_amp", "drift_dark"]].mean()
        return g.reset_index()

    heldout_summary = {sex: {} for sex in SEXES}
    fly_E = {sex: {} for sex in SEXES}  # arm -> per-fly E array aligned to data_test flies
    test_flies = list(data_test["fly"])
    data_gs_by = dict(zip(data_test["fly"], data_test["gain_slope"]))
    data_rms_by = dict(zip(data_test["fly"], data_test["rms_w"]))
    for sex in SEXES:
        for arm in ARMS:
            fm = seed_mean_fly_table(sex, arm)
            e_map = {}
            for _, r in fm.iterrows():
                dg = data_gs_by.get(r["fly"], float("nan"))
                e_map[r["fly"]] = abs(r["gain_slope"] - dg) if (np.isfinite(r["gain_slope"]) and np.isfinite(dg)) else float("nan")
            E = nanmean([e_map[f] for f in test_flies])
            heldout_summary[sex][arm] = dict(
                E=E,
                gain_slope=nanmean(fm["gain_slope"]),
                corr_w=nanmean(fm["corr_w"]),
                rms_w=nanmean(fm["rms_w"]),
                delay_s=nanmean(fm["delay_s"]),
                tau_amp=nanmean(fm["tau_amp"]),
            )
            fly_E[sex][arm] = np.array([e_map[f] for f in test_flies], float)

    comparisons = {}
    all_better = True
    for ctrl in ["REAL_UNSIGNED", "DEG", "RANDSIGN"]:
        bd = bootstrap_diff(fly_E["male"][ctrl], fly_E["male"]["REAL_SIGNED"],
                            seed=RNG_ROOT)
        # signed better requires the interval above 0 at Bonferroni level
        bd["excludes0_bonferroni"] = bool(bd["lo"] > 0 or bd["hi"] < 0)
        bd["signed_better"] = bool(bd["lo"] > 0)
        comparisons[ctrl] = bd
        if not bd["signed_better"]:
            all_better = False
    gs_m = heldout_summary["male"]["REAL_SIGNED"]["gain_slope"]
    rms_m = heldout_summary["male"]["REAL_SIGNED"]["rms_w"]
    oom = order_of_magnitude_off(gs_m, data_gs_test, rms_m, nanmean(data_test["rms_w"]))
    official_win = bool(all_better and not oom)
    stage2 = dict(
        chosen=chosen_arms,
        heldout_summary=heldout_summary,
        win=dict(comparisons=comparisons, oom_off=oom, official_win=official_win,
                 data_test_gain_slope=data_gs_test, data_test_rms_w=nanmean(data_test["rms_w"])),
        test_flies=test_flies,
    )
    # json-friendly
    (OUT / "stage2_summary.json").write_text(json.dumps(stage2, indent=2, default=float))
    write_results(HERE / "RESULTS.md", rec, h, stage1, stage2)
    write_results(OUT / "RESULTS.md", rec, h, stage1, stage2)
    log("Stage 2 official win", official_win)
    log("wrote RESULTS.md; wall", round(time.time() - t_wall0, 1), "s")
    logf.close()


if __name__ == "__main__":
    main()

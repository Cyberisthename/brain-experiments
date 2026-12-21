#!/usr/bin/env python3
"""Compass v8 + CHEMFLY official run. Refuses to run unless PREREG.md is frozen and code hashes match.
Stage A: v8 measurement (pure delay, optionally + rise/decay indicator kernel; "none" = no filter; fitted on TRAIN flies only) + sanity checks.
Stage B: CHEMFLY vs preregistered controls on held-out dark flies (primary P1).
Stage C: visual anchoring on held-out 1x closed-loop trials (secondary P2).
Set COMPASS_V8_FAKE=1 for the crash-test on synthetic random trials (no TE data touched)."""
from __future__ import annotations
import os, sys, json, math, time, hashlib, pickle
from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd
from multiprocessing import get_context
from scipy.signal import lfilter

HERE = Path(__file__).resolve().parent
CF = HERE.parent
for p in (CF / "scripts", CF / "v3", CF / "v5", HERE):
    sys.path.insert(0, str(p))
import run_experiment as v1
import run_experiment_v3 as v3
import run_experiment_v5 as R5
import chemfly_model as CM

FAKE = os.environ.get("COMPASS_V8_FAKE") == "1"
OUT = Path(os.environ.get("COMPASS_V8_OUT", str(HERE / ("dev/out_fake" if FAKE else "out"))))
PREREG, FREEZE, FROZEN = HERE / "PREREG.md", HERE / "PREREG.freeze", HERE / "PREREG.frozen.md"
CODE_FILES = ("run_v8.py", "chemfly_model.py", "build_network.py")
RNG_ROOT = 20261116
N_WORKERS = 5
# ---- Stage A ----
D_GRID = (0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32)
TON_GRID = (0.02, 0.05, 0.10, 0.15)
TOFF_GRID = (0.15, 0.25, 0.40, 0.60, 0.80)
# v8: filter options = "none" (pure delay only, (ton,toff)=(0,0)) + the v7 rise/decay grid
FILTERS = ((0.0, 0.0),) + tuple((a, b) for a in TON_GRID for b in TOFF_GRID)
FIT_SCALE_GS, FIT_SCALE_DELAY = 0.10, 0.05
ORACLE_TOL = 0.15
NULL_ABS_MAX = 0.20
N_SHUF = 8
REL_LO, REL_HI = 0.85, 1.15
# ---- Stage B ----
POL_GRID = (+1, -1)
C_GRID = (0.25, 0.5, 1.0, 2.0)   # v8: 0.25 added (v7 lesson: strong chemistry breaks high-speed tracking)
SEEDED = {"SCRAMBLED_RECEPTORS": 4, "RANDOM_WIRING": 4, "PARAM_NUISANCE": 4}
SELECT_ARMS = ["CHEMFLY", "OLD_LABELS", "EM_LABELS", "SCRAMBLED_RECEPTORS", "SIGN_FLIP", "D7PEN_PLUS",
               "RANDOM_WIRING", "PARAM_NUISANCE"]
ABLATION_ARMS = ["KO_DA", "KO_OA", "KO_mAChRB", "KO_GABAB", "KO_mGluR", "KO_GLIA", "TIME_SHUFFLED_MOD",
                 "CONSTANT_MOD"]
CONTROLS = [a for a in SELECT_ARMS if a != "CHEMFLY"] + ABLATION_ARMS
REQUIRED_BEATS = ("OLD_LABELS", "SCRAMBLED_RECEPTORS", "PARAM_NUISANCE")
SYN_OMEGAS = (0.2, 0.5, 1.0, 2.0, 4.0)
SYN_DT, SYN_T, SYN_BURN, SYN_R_MIN = 0.0916, 15.0, 5.0, 0.3
CAL_T, CAL_BURN = 10.0, 3.0
N_BOOT = 10000
ALPHA = 0.05
# ---- Stage C ----
P2_ARMS = ["CHEMFLY", "NO_VISUAL", "KO_OA", "EM_LABELS", "OLD_LABELS"]
P2_NOISE = 0.05
P2_WARM_S = 30.0
PHI16 = 2 * np.pi * np.arange(16) / 16
KEYS = ("gain_slope", "corr_w", "gain", "rms_w", "delay_s", "drift_dark", "R_mean")
LPK = KEYS + ("gain_slope_lp", "corr_w_lp")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require_freeze():
    if FAKE:
        return "FAKE dry run (not frozen)", "fake"
    if not FREEZE.exists() or not FROZEN.exists():
        raise SystemExit("v8 PREREG not frozen; refuse to run.")
    rec = FREEZE.read_text()
    kv = dict(l.split(None, 1) for l in rec.strip().splitlines() if " " in l)
    h = sha(PREREG)
    if kv.get("sha256", "").strip() != h or sha(FROZEN) != h:
        raise SystemExit("PREREG hash mismatch")
    for f in CODE_FILES + ("data/chemfly_net_v783.npz",):
        if kv.get(f"code_{f}", "").strip() != sha(HERE / f):
            raise SystemExit(f"code/data hash mismatch for {f}")
    return rec.strip(), h


# ---------------- data ----------------

def load_all():
    if FAKE:
        return fake_trials()
    trials = [tr for tr in v1.load_te_trials() if tr["region"] == "PEN1-EB" and tr["cond"] in ("Dark", "1x")]
    by = {}
    for tr in trials:
        by.setdefault(tr["fly"], []).append(tr)
    al = {f: v1.fly_alignment(l) for f, l in by.items()}
    # walking speed for the glia state (forward + lateral position; same cleaning as v1)
    obj = pickle.load(open(v1.TE_PKL, "rb"))
    for tr in trials:
        df = v1.clean_trial_df(obj["PEN1-EB"][tr["fly"]][tr["cond"]][tr["trial"]])
        assert len(df) == len(tr["t"]) and np.allclose(df["t"].to_numpy(float), tr["t"])
        fw = df["forward position"].to_numpy(float); la = df["lateral position"].to_numpy(float)
        sp = np.concatenate([[0.0], np.hypot(np.diff(fw), np.diff(la)) / np.maximum(np.diff(tr["t"]), 1e-6)])
        tr["speed_raw"] = np.nan_to_num(sp, nan=0.0)
    return trials, al


def fake_trials():
    rng = np.random.default_rng(1)
    trials, al = [], {}
    for fi in range(19):
        fly = f"Fly {fi + 1}"
        split = "test" if fi < 7 else "train"
        al[fly] = dict(psi=0.0, pb=None, key=None, n=0, resultant=1.0)
        for cond in ("Dark", "1x"):
            for k in range(2 if cond == "Dark" else 1):
                T = 400
                t = np.arange(T) * 0.0916 + 0.1
                om = np.convolve(rng.normal(0, 2.0, T), np.ones(5) / 5, "same")
                ang = np.cumsum(om) * 0.0916
                th = ang + rng.normal(0, 0.3, T)
                epg = np.maximum(0, np.cos(PHI16[None] - th[:, None])) + 0.1 * rng.random((T, 16))
                trials.append(dict(region="PEN1-EB", fly=fly, cond=cond, trial=f"t{k}", split=split, dt=0.0916,
                                   t=t, angle=np.angle(np.exp(1j * ang)), epg=epg, pen=epg,
                                   cmap=dict(epg_indicator="GCaMP6f"), speed_raw=np.abs(rng.normal(1, 0.3, T))))
    return trials, al


def summarize(df, keys=KEYS):
    return R5.summarize(df, keys)


# ---------------- measurement kernel (v8) ----------------

def kernel_ir(dt, ton, toff):
    L = int(math.ceil(6 * toff / dt)) + 1
    t = np.arange(L) * dt
    k = (1 - np.exp(-t / ton)) * np.exp(-t / toff)
    k[0] = 0.0 if L > 1 else 1.0
    return k / k.sum()


def apply_kernel(X, dt, kp):
    """X (T, ..., n) rates. F(t) = (k_ind * rect(X))(t - d). kp = (d, ton, toff)."""
    d, ton, toff = kp
    Xp = np.maximum(X, 0.0)
    T = X.shape[0]
    flat = Xp.reshape(T, -1)
    if toff <= 0:   # v8 "no filter" option: identity (pure delay only)
        C = flat.copy()
    else:
        k = kernel_ir(dt, ton, toff)
        tail = np.zeros(T); L = min(T, len(k)); tail[:L] = (1 - np.cumsum(k))[:L]   # steady-state start
        C = lfilter(k, [1.0], flat, axis=0) + tail[:, None] * flat[0][None, :]
    if d > 0:
        s = d / dt
        idx = np.arange(T) - s
        lo = np.clip(np.floor(idx).astype(int), 0, T - 1); hi = np.clip(lo + 1, 0, T - 1)
        w = np.clip(idx - np.floor(idx), 0, 1)
        w = np.where(idx < 0, 0.0, w)
        C = (1 - w)[:, None] * C[lo] + w[:, None] * C[hi]
    return C.reshape(X.shape)


def oracle_rows(trials, al, kp, mode="real", seed=0):
    rows = []
    rng = np.random.default_rng(RNG_ROOT + 7919 * seed)
    for tr in trials:
        dec = v1.decode_te_trial(tr, al[tr["fly"]])
        om = np.nan_to_num(dec["om_fly"], nan=0.0)
        T = len(om)
        if mode == "shuffled":
            om = np.roll(om, int(rng.integers(int(0.2 * T), max(int(0.8 * T), int(0.2 * T) + 1))))
        elif mode == "zero":
            om = np.zeros_like(om)
        elif mode == "negated":
            om = -om
        th0 = v3.theta0_from_trial(tr)
        theta = th0 + np.concatenate([[0.0], np.cumsum(om[1:] * np.diff(tr["t"]))])
        X = 0.8 * np.maximum(0.0, np.cos(PHI16[None, :] - theta[:, None]))
        C = apply_kernel(X, tr["dt"], kp)
        a = np.maximum(C, 0); z = (a * np.exp(1j * PHI16)).sum(-1)
        th, R = np.angle(z), np.abs(z) / (a.sum(-1) + 1e-12)
        met = R5.metrics_from_theta(tr, dec, th, R, extra_smooth=True)
        met.update(fly=tr["fly"], trial=tr["trial"], split=tr["split"])
        rows.append(met)
    return pd.DataFrame(rows)


def _fit_job(kp):
    _fm, sm = summarize(oracle_rows(G_TRIALS["train"], G_AL, kp))
    return kp, sm


def fit_kernel(pool, dtr):
    grid = [(d, a, b) for d in D_GRID for (a, b) in FILTERS]
    rows = []
    for kp, sm in pool.map(_fit_job, grid):
        loss = ((sm["gain_slope"] - dtr["gain_slope"]) / FIT_SCALE_GS) ** 2 + ((sm["delay_s"] - dtr["delay_s"]) / FIT_SCALE_DELAY) ** 2
        rows.append(dict(d=kp[0], tau_on=kp[1], tau_off=kp[2], oracle_gain_slope=sm["gain_slope"], oracle_corr_w=sm["corr_w"],
                         oracle_delay_s=sm["delay_s"], loss=float(loss) if np.isfinite(loss) else 1e18))
    best = min(rows, key=lambda r: (r["loss"], r["d"], r["tau_on"], r["tau_off"]))
    return (best["d"], best["tau_on"], best["tau_off"]), pd.DataFrame(rows)


# ---------------- model evaluation ----------------
G_TRIALS, G_AL, G_KP, G_MOD = {}, {}, None, {}


def get_model(arm, seed):
    key = (arm, seed)
    if key not in G_MOD:
        G_MOD[key] = CM.Model(arm, seed)
    return G_MOD[key]


def syn_vel(m, k, pol, c, w, T_s, burn_s):
    dt = SYN_DT
    T = int(round(T_s / dt)); burn = int(round(burn_s / dt))
    X = m.simulate(np.full(T, w), dt, k, pol, c)
    out = []
    for b in range(X.shape[1]):
        th, R = m.pva(X[:, b])
        dth = np.angle(np.exp(1j * np.diff(th[burn:])))
        g = float(dth.sum() / (dt * (T - burn - 1)) / (pol[b] * w)) if w != 0 else float("nan")
        out.append((g, float(np.nanmean(R[burn:]))))
    return out


def calibrate(arm, seed):
    """Bisection (log space) per c so that synthetic rate-PVA velocity at omega=1, pol=+1 is 1 rad/s."""
    m = get_model(arm, seed)
    nc = len(C_GRID)
    lo = np.full(nc, 0.02); hi = np.full(nc, 4.0)
    for _ in range(14):
        k = np.sqrt(lo * hi)
        res = syn_vel(m, k, np.ones(nc), np.array(C_GRID), 1.0, CAL_T, CAL_BURN)
        for i, (g, _R) in enumerate(res):
            if not np.isfinite(g) or g < 1.0:
                lo[i] = k[i]
            else:
                hi[i] = k[i]
    k = np.sqrt(lo * hi)
    res = syn_vel(m, k, np.ones(nc), np.array(C_GRID), 1.0, CAL_T, CAL_BURN)
    cal = {}
    for i, c in enumerate(C_GRID):
        g, R = res[i]
        cal[c] = dict(k=float(k[i]), cal_gain=g, cal_R=R, cal_ok=bool(np.isfinite(g) and abs(g - 1) <= 0.05 and R > SYN_R_MIN))
    syn = {c: [] for c in C_GRID}
    kk = np.array([cal[c]["k"] for c in C_GRID])
    for w in SYN_OMEGAS:
        res = syn_vel(m, kk, np.ones(nc), np.array(C_GRID), w, SYN_T, SYN_BURN)
        for i, c in enumerate(C_GRID):
            syn[c].append(dict(omega=w, gain=res[i][0], R=res[i][1], ok=bool(0.5 <= res[i][0] <= 2.0 and res[i][1] > SYN_R_MIN)))
    for c in C_GRID:
        cal[c]["syn"] = syn[c]; cal[c]["syn_ok"] = all(r["ok"] for r in syn[c])
    return cal


def _calib_job(a):
    arm, seed = a
    return (arm, seed), calibrate(arm, seed)


def trial_drive(tr, arm_spec, shift_rng):
    spd = tr["speed_raw"] / G_SPEED_REF
    shift = 0
    if arm_spec["mod_time"] == "shuffled":
        T = len(tr["t"]); n10 = int(math.ceil(10.0 / tr["dt"]))
        shift = int(shift_rng.integers(n10, T - n10)) if T > 2 * n10 + 1 else T // 2
    return spd, shift


G_SPEED_REF = 1.0
G_DA_CONST = None


def eval_configs(arm, seed, configs, split, kp, visual=False, noise=0.0):
    """configs: list of dict(k, pol, c). Returns list of per-trial metric DataFrames."""
    m = get_model(arm, seed)
    trials = G_TRIALS[split]
    rows = [[] for _ in configs]
    k = np.array([c["k"] for c in configs]); pol = np.array([float(c["pol"]) for c in configs])
    cc = np.array([c["c"] for c in configs])
    for ti, tr in enumerate(trials):
        dec = v1.decode_te_trial(tr, G_AL[tr["fly"]])
        om = dec["om_fly"]
        th0 = v3.theta0_from_trial(tr)
        srng = np.random.default_rng(RNG_ROOT + 31 * ti + (0 if split.startswith("train") else 100000))
        spd, shift = trial_drive(tr, m.spec, srng)
        da_const = G_DA_CONST if m.spec["mod_time"] == "constant" else None
        stripe = None; T = len(om)
        omi, spdi = om, spd
        if visual:
            ang = tr["angle"]
            nw = min(int(P2_WARM_S / tr["dt"]), T // 2)
            idx = np.concatenate([np.arange(nw), np.arange(nw)[::-1], np.arange(T)])
            stripe = ang[idx]
            om_w = np.nan_to_num(om[:nw], nan=0.0)
            omi = np.concatenate([om_w, -om_w[::-1], np.nan_to_num(om, nan=0.0)])
            spdi = spd[idx]
            th0 = float(ang[0]) if np.isfinite(ang[0]) else th0
        nrng = np.random.default_rng(RNG_ROOT + 977 * ti) if noise else None
        X = m.simulate(omi, tr["dt"], k, pol, cc, theta0=th0, speed=spdi, stripe=stripe, mod_shift=shift,
                       da_const=da_const, noise_sigma=noise, rng=nrng)
        X = X[-T:]
        C = apply_kernel(X, tr["dt"], kp)
        for j in range(len(configs)):
            th, R = m.pva(C[:, j])
            met = R5.metrics_from_theta(tr, dec, th, R, extra_smooth=True)
            use = (~dec["excl"]) & np.isfinite(th) & np.isfinite(tr["angle"])
            met["R_off"] = float(np.abs(np.mean(np.exp(1j * (th[use] - tr["angle"][use]))))) if use.any() else float("nan")
            met.update(fly=tr["fly"], trial=tr["trial"], split=tr["split"])
            rows[j].append(met)
    return [pd.DataFrame(r) for r in rows]


def _eval_job(a):
    arm, seed, configs, split, kp, visual, noise = a
    return (arm, seed, split), eval_configs(arm, seed, configs, split, kp, visual, noise)


def boot_p(err_ctrl, err_chem, seed=RNG_ROOT):
    d = np.asarray(err_ctrl, float) - np.asarray(err_chem, float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return dict(n=int(len(d)), mean=float("nan"), lo=float("nan"), hi=float("nan"), p=1.0)
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, (N_BOOT, len(d)), replace=True).mean(1)
    p = (1 + int((bs <= 0).sum())) / (1 + N_BOOT)
    return dict(n=int(len(d)), mean=float(d.mean()), lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)), p=float(p))


def holm(pvals):
    names = list(pvals); ps = np.array([pvals[n] for n in names])
    order = np.argsort(ps); m = len(ps)
    adj = np.empty(m); running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * ps[i]))
        adj[i] = running
    return {n: float(a) for n, a in zip(names, adj)}


def select(rows, o_tr, data_gs_train):
    def key(r):
        gs, cw = r["gain_slope"], r["corr_w"]
        lo, hi = REL_LO * o_tr, REL_HI * o_tr
        inw = int(np.isfinite(gs) and np.isfinite(cw) and lo <= gs <= hi and cw > 0)
        dist = 1e9 if not np.isfinite(gs) else (0.0 if lo <= gs <= hi else (lo - gs if gs < lo else gs - hi))
        return (0 if r["syn_ok"] else 1, -inw, dist, -(cw if np.isfinite(cw) else -1e9),
                abs(gs - data_gs_train) if np.isfinite(gs) else 1e9, abs(math.log(r["c"])), 0 if r["pol"] == 1 else 1)
    return min(rows, key=key)


# ---------------- main ----------------

def main():
    global G_SPEED_REF, G_DA_CONST, G_KP
    rec, h = require_freeze()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    trials, al = load_all()
    G_AL.update(al)
    dark = [t for t in trials if t["cond"] == "Dark"]
    cl1 = [t for t in trials if t["cond"] == "1x"]
    G_TRIALS["train"] = [t for t in dark if t["split"] == "train"]
    G_TRIALS["test"] = [t for t in dark if t["split"] == "test"]
    G_TRIALS["test1x"] = [t for t in cl1 if t["split"] == "test"]
    G_SPEED_REF = float(np.mean(np.concatenate([t["speed_raw"] for t in G_TRIALS["train"]])))
    G_DA_CONST = float(np.mean(np.concatenate([np.abs(np.nan_to_num(v1.decode_te_trial(t, al[t["fly"]])["om_fly"], nan=0.0))
                                                for t in G_TRIALS["train"]])))
    if G_SPEED_REF <= 0:
        G_SPEED_REF = 1.0
    log("trials train", len(G_TRIALS["train"]), "test", len(G_TRIALS["test"]), "test1x", len(G_TRIALS["test1x"]),
        "speed_ref", G_SPEED_REF, "da_const", G_DA_CONST)
    ddf = v3.data_rows(dark, al)
    dtr_fm, dtr = summarize(ddf[ddf.split == "train"]); dte_fm, dte = summarize(ddf[ddf.split == "test"])
    log("data train", dtr); log("data test", dte)
    ctx = get_context("fork")
    with ctx.Pool(N_WORKERS) as pool:
        # ===== Stage A =====
        kp, fitdf = fit_kernel(pool, dtr)
        fitdf.to_csv(OUT / "kernel_fit_train.csv", index=False)
        G_KP = kp
        log("fitted kernel d/ton/toff", kp)
        orc_fm, orc = summarize(oracle_rows(G_TRIALS["test"], al, kp), LPK)
        orc_fm.to_csv(OUT / "oracle_test_fly_means.csv", index=False)
        _o, orc_tr = summarize(oracle_rows(G_TRIALS["train"], al, kp))
        shuf = [summarize(oracle_rows(G_TRIALS["test"], al, kp, "shuffled", s))[1] for s in range(N_SHUF)]
        shuf_gs = [s["gain_slope"] for s in shuf]
        zero = summarize(oracle_rows(G_TRIALS["test"], al, kp, "zero"))[1]
        neg = summarize(oracle_rows(G_TRIALS["test"], al, kp, "negated"))[1]
        g0 = lambda x: x if np.isfinite(x) else 0.0
        o_te, o_tr = orc["gain_slope"], orc_tr["gain_slope"]
        S1 = bool(np.isfinite(o_te) and abs(o_te - dte["gain_slope"]) <= ORACLE_TOL and orc["corr_w"] > 0)
        S2 = bool(abs(float(np.mean(shuf_gs))) < NULL_ABS_MAX and all(g < 0.5 * o_te for g in shuf_gs))
        S3 = bool(abs(g0(zero["gain_slope"])) < NULL_ABS_MAX)
        S4 = bool(np.isfinite(neg["gain_slope"]) and neg["gain_slope"] < 0)
        sanity = dict(S1_oracle_near_data=S1, S2_shuffled_fails=S2, S3_stationary_fails=S3, S4_negated_negative=S4,
                      oracle_test=orc, oracle_train=orc_tr, shuffled_seed_gain_slopes=shuf_gs, zero_test=zero,
                      negated_test=neg, valid=bool(S1 and S2 and S3 and S4))
        log("SANITY", {k: sanity[k] for k in ("S1_oracle_near_data", "S2_shuffled_fails", "S3_stationary_fails",
                                             "S4_negated_negative", "valid")}, "oracle te/tr", o_te, o_tr, "shuf", shuf_gs)
        # ===== Stage B =====
        jobs = [(a, s) for a in SELECT_ARMS for s in range(SEEDED.get(a, 1))]
        cal = dict(pool.map(_calib_job, jobs))
        log("calibrated", len(cal))
        train_jobs = []
        for (a, s), cs in cal.items():
            cfgs = [dict(k=cs[c]["k"], pol=p, c=c) for p in POL_GRID for c in C_GRID]
            train_jobs.append((a, s, cfgs, "train", kp, False, 0.0))
        train_res = dict(pool.map(_eval_job, train_jobs))
        log("train evals done")
        res = {}
        chosen = {}
        for a in SELECT_ARMS:
            seeds = range(SEEDED.get(a, 1))
            grid = []
            for p in POL_GRID:
                for c in C_GRID:
                    j = POL_GRID.index(p) * len(C_GRID) + C_GRID.index(c)
                    sms = [summarize(train_res[(a, s, "train")][j])[1] for s in seeds]
                    grid.append(dict(arm=a, pol=p, c=c, k=[cal[(a, s)][c]["k"] for s in seeds],
                                     syn_ok=all(cal[(a, s)][c]["syn_ok"] for s in seeds),
                                     cal_ok=all(cal[(a, s)][c]["cal_ok"] for s in seeds),
                                     gain_slope=float(np.nanmean([x["gain_slope"] for x in sms])),
                                     corr_w=float(np.nanmean([x["corr_w"] for x in sms])),
                                     R_mean=float(np.nanmean([x["R_mean"] for x in sms]))))
            pd.DataFrame(grid).to_csv(OUT / f"train_grid_{a}.csv", index=False)
            ch = select(grid, o_tr, dtr["gain_slope"])
            chosen[a] = ch
            log("chosen", a, {k: ch[k] for k in ("pol", "c", "syn_ok", "gain_slope", "corr_w")})
        chem = chosen["CHEMFLY"]
        test_jobs = []
        for a in SELECT_ARMS:
            ch = chosen[a]
            for i, s in enumerate(range(SEEDED.get(a, 1))):
                test_jobs.append((a, s, [dict(k=ch["k"][i], pol=ch["pol"], c=ch["c"])], "test", kp, False, 0.0))
        for a in ABLATION_ARMS:
            test_jobs.append((a, 0, [dict(k=chem["k"][0], pol=chem["pol"], c=chem["c"])], "test", kp, False, 0.0))
        test_res = dict(pool.map(_eval_job, test_jobs))
        dg = dte_fm.set_index("fly")["gain_slope"]
        flies = sorted(dg.index)
        for a in SELECT_ARMS + ABLATION_ARMS:
            seeds = range(SEEDED.get(a, 1)) if a in SELECT_ARMS else [0]
            fms = []
            for s in seeds:
                fm, _ = summarize(test_res[(a, s, "test")][0], LPK + ("R_off",))
                fm["seed"] = s; fms.append(fm)
            fmall = pd.concat(fms); fmall.to_csv(OUT / f"test_fly_means_{a}.csv", index=False)
            fsm = fmall.groupby("fly")[[k for k in LPK if k in fmall.columns]].mean()
            res[a] = dict(test={k: float(np.nanmean(fsm[k])) for k in fsm.columns},
                          fly_gain=fsm["gain_slope"].to_dict(),
                          seed_gain=[float(np.nanmean(f["gain_slope"])) for f in fms],
                          chosen=chosen.get(a, dict(pol=chem["pol"], c=chem["c"], k=chem["k"], note="CHEMFLY config (ablation)")),
                          syn=(cal[(a, 0)][chosen[a]["c"]]["syn"] if a in chosen else None))
        err = lambda a: [abs(res[a]["fly_gain"].get(f, np.nan) - dg[f]) for f in flies]
        e_chem = err("CHEMFLY")
        comp = {a: boot_p(err(a), e_chem) for a in CONTROLS}
        adj = holm({a: comp[a]["p"] for a in CONTROLS})
        for a in CONTROLS:
            comp[a]["p_holm"] = adj[a]; comp[a]["chem_better"] = bool(adj[a] < ALPHA)
        comp["ORACLE_descriptive"] = boot_p([abs(orc_fm.set_index("fly")["gain_slope"].get(f, np.nan) - dg[f]) for f in flies], e_chem)
        c = res["CHEMFLY"]["test"]
        window = bool(np.isfinite(c["gain_slope"]) and REL_LO * o_te <= c["gain_slope"] <= REL_HI * o_te and c["corr_w"] > 0)
        gate = bool(sanity["valid"] and window)   # synthetic range check is reported, not gating (PREREG §5)
        beats = {a: comp[a]["chem_better"] for a in REQUIRED_BEATS}
        success = bool(gate and all(beats.values()))
        log("P1 gate", gate, "window", window, "beats", beats, "SUCCESS", success)
        # ===== Stage C (secondary P2: visual anchoring, held-out 1x) =====
        p2_jobs = []
        for a in P2_ARMS:
            ch = chosen.get(a, chem)
            p2_jobs.append((a, 0, [dict(k=ch["k"][0], pol=ch["pol"], c=ch["c"])], "test1x", kp, True, P2_NOISE))
        p2_res = dict(pool.map(_eval_job, p2_jobs))
    # data R_off on held-out 1x and dark
    def data_roff(trs):
        rows = []
        for tr in trs:
            dec = v1.decode_te_trial(tr, al[tr["fly"]])
            use = (~dec["excl"]) & np.isfinite(dec["theta"]) & np.isfinite(tr["angle"])
            rows.append(dict(fly=tr["fly"], R_off=float(np.abs(np.mean(np.exp(1j * (dec["theta"][use] - tr["angle"][use])))))))
        return pd.DataFrame(rows).groupby("fly").R_off.mean()
    d1 = data_roff(G_TRIALS["test1x"]); d0 = data_roff(G_TRIALS["test"])
    p2 = dict(data_R_off_1x=float(d1.mean()), data_R_off_dark=float(d0.mean()), arms={}, comparisons={})
    for a in P2_ARMS:
        df = p2_res[(a, 0, "test1x")][0]
        fr = df.groupby("fly").R_off.mean()
        p2["arms"][a] = dict(R_off=float(fr.mean()), gain_slope=float(df.groupby("fly").gain_slope.mean().mean()),
                             fly_R_off=fr.to_dict())
    fl1 = sorted(d1.index)
    e2 = lambda a: [abs(p2["arms"][a]["fly_R_off"].get(f, np.nan) - d1[f]) for f in fl1]
    for a in P2_ARMS[1:]:
        p2["comparisons"][a] = boot_p(e2(a), e2("CHEMFLY"))
    adj2 = holm({a: p2["comparisons"][a]["p"] for a in P2_ARMS[1:]})
    for a in P2_ARMS[1:]:
        p2["comparisons"][a]["p_holm"] = adj2[a]; p2["comparisons"][a]["chem_better"] = bool(adj2[a] < ALPHA)
    p2["success"] = bool(p2["comparisons"]["NO_VISUAL"]["chem_better"] and p2["comparisons"]["KO_OA"]["chem_better"])
    log("P2", {a: round(p2["arms"][a]["R_off"], 3) for a in P2_ARMS}, "data", round(p2["data_R_off_1x"], 3), "success", p2["success"])
    summary = dict(prereg_sha=h, freeze=rec, kernel=dict(d=kp[0], tau_on=kp[1], tau_off=kp[2]), data_train=dtr, data_test=dte,
                   sanity=sanity, calibration={f"{a}|{s}": v for (a, s), v in cal.items()}, arms=res, chosen=chosen,
                   comparisons=comp, chem_window=window, gate=gate, required_beats=beats, success=success, p2=p2,
                   speed_ref=G_SPEED_REF, da_const=G_DA_CONST, wall_s=time.time() - t0)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log("wall_s", summary["wall_s"])


if __name__ == "__main__":
    main()

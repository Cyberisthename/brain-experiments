#!/usr/bin/env python3
"""CHEMFLY-STATE-1 official run. Refuses to run unless PREREG.md is frozen and code hashes match.
Train flies 1/2/3, held-out 5/6, DANDI:000289 contrast sessions.
Set COMPASS_STATE1_FAKE=1 for a crash test on shortened sessions (no held-out peek of the real metric)."""
from __future__ import annotations
import os, sys, json, math, time, hashlib
from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd
from multiprocessing import get_context
from scipy.signal import lfilter

HERE = Path(__file__).resolve().parent
CF = HERE.parent
sys.path.insert(0, str(CF / "scripts"))
sys.path.insert(0, str(HERE))
import run_experiment as v1
import chemfly_model as CM

FAKE = os.environ.get("COMPASS_STATE1_FAKE") == "1"
OUT = Path(os.environ.get("COMPASS_STATE1_OUT", str(HERE / ("dev/out_fake" if FAKE else "out"))))
PREREG, FREEZE, FROZEN = HERE / "PREREG.md", HERE / "PREREG.freeze", HERE / "PREREG.frozen.md"
DATA = CF / "data" / "d289"
CODE_FILES = ("run_state1.py", "chemfly_model.py", "build_network.py")
RNG_ROOT = 20261117
N_WORKERS = 5
TRAIN_IDS = ("1", "2", "3")
TEST_IDS = ("5", "6")
TRIM_S = 3.0
TURN_TH = np.deg2rad(30)
VIS_SCALE = {1: 0.0, 2: 0.5, 3: 1.0}
D_GRID = (0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32)
TON_GRID = (0.02, 0.05, 0.10, 0.15)
TOFF_GRID = (0.15, 0.25, 0.40, 0.60, 0.80)
FILTERS = ((0.0, 0.0),) + tuple((a, b) for a in TON_GRID for b in TOFF_GRID)
FIT_SCALE_GS, FIT_SCALE_DELAY = 0.10, 0.05
ORACLE_TOL = 0.15
NULL_ABS_MAX = 0.20
N_SHUF = 8
REL_LO, REL_HI = 0.85, 1.15
POL_GRID = (+1, -1)
C_GRID = (0.25, 0.5, 1.0, 2.0)
SEEDED = {"SCRAMBLED_RECEPTORS": 4, "PARAM_NUISANCE": 4}
SELECT_ARMS = ["CHEMFLY", "OLD_LABELS", "PARAM_NUISANCE", "SCRAMBLED_RECEPTORS"]
ABLATION_ARMS = ["NO_VISUAL", "CONSTANT_MOD", "TIME_SHUFFLED_MOD", "KO_DA", "KO_OA", "KO_mAChRB", "KO_GLIA"]
REQUIRED_BEATS = ("OLD_LABELS", "PARAM_NUISANCE", "SCRAMBLED_RECEPTORS")
P2_BEATS = ("NO_VISUAL", "OLD_LABELS", "PARAM_NUISANCE")
SYN_OMEGAS = (0.2, 0.5, 1.0, 2.0, 4.0)
SYN_DT, SYN_T, SYN_BURN, SYN_R_MIN = 0.1, 15.0, 5.0, 0.3
CAL_T, CAL_BURN = 10.0, 3.0
N_BOOT = 10000
PHI16 = 2 * np.pi * np.arange(16) / 16


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require_freeze():
    if FAKE:
        return "FAKE dry run (not frozen)", "fake"
    if not FREEZE.exists() or not FROZEN.exists():
        raise SystemExit("STATE-1 PREREG not frozen; refuse to run.")
    rec = FREEZE.read_text()
    kv = dict(l.split(None, 1) for l in rec.strip().splitlines() if " " in l)
    h = sha(PREREG)
    if kv.get("sha256", "").strip() != h or sha(FROZEN) != h:
        raise SystemExit("PREREG hash mismatch")
    for f in CODE_FILES + ("data/chemfly_net_v783.npz",):
        if kv.get(f"code_{f}", "").strip() != sha(HERE / f):
            raise SystemExit(f"code/data hash mismatch for {f}")
    return rec.strip(), h


def gs_corr(om_y, om_x, min_abs=TURN_TH):
    m = np.isfinite(om_y) & np.isfinite(om_x) & (np.abs(om_x) > min_abs)
    if m.sum() < 20:
        return float("nan"), float("nan"), int(m.sum())
    x, y = om_x[m], om_y[m]
    return float(np.dot(x, y) / np.dot(x, x)), float(np.corrcoef(x, y)[0, 1]), int(m.sum())


def roff(th, ref):
    m = np.isfinite(th) & np.isfinite(ref)
    if m.sum() < 10:
        return float("nan")
    return float(np.abs(np.mean(np.exp(1j * (th[m] - ref[m])))))


def delay_s(om_y, om_x, dt, t, max_lag_s=0.5):
    m = np.isfinite(om_y) & np.isfinite(om_x) & (np.abs(om_x) > TURN_TH)
    if m.sum() < 30:
        return float("nan")
    y, x = om_y[m], om_x[m]
    max_lag = int(round(max_lag_s / dt))
    best = (0.0, -1.0)
    for lag in range(0, max_lag + 1):
        if lag == 0:
            a, b = y, x
        else:
            if lag >= len(y) - 10:
                break
            a, b = y[lag:], x[:-lag]
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            continue
        c = float(np.corrcoef(a, b)[0, 1])
        if c > best[1]:
            best = (lag * dt, c)
    return float(best[0])


def apply_kernel(X, dt, kp):
    d, ton, toff = kp
    Xp = np.maximum(X, 0.0)
    T = X.shape[0]
    flat = Xp.reshape(T, -1)
    if toff <= 0:
        C = flat.copy()
    else:
        L = int(math.ceil(6 * toff / dt)) + 1
        tt = np.arange(L) * dt
        k = (1 - np.exp(-tt / ton)) * np.exp(-tt / toff)
        k[0] = 0.0 if L > 1 else 1.0
        k = k / k.sum()
        tail = np.zeros(T)
        LL = min(T, len(k))
        tail[:LL] = (1 - np.cumsum(k))[:LL]
        C = lfilter(k, [1.0], flat, axis=0) + tail[:, None] * flat[0][None, :]
    if d > 0:
        s = d / dt
        idx = np.arange(T) - s
        lo = np.clip(np.floor(idx).astype(int), 0, T - 1)
        hi = np.clip(lo + 1, 0, T - 1)
        w = np.clip(idx - np.floor(idx), 0, 1)
        w = np.where(idx < 0, 0.0, w)
        C = (1 - w)[:, None] * C[lo] + w[:, None] * C[hi]
    return C.reshape(X.shape)


def load_sessions():
    out = []
    # FAKE crash-test: train flies only (fly 3 held out as a dummy test). Never open 5/6.
    want = set(TRAIN_IDS) if FAKE else set(TRAIN_IDS + TEST_IDS)
    for p in sorted(DATA.glob("sub-*.npz")):
        z = np.load(p, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        subj = str(meta["subject_id"])
        if subj not in want:
            continue
        split = "test" if (FAKE and subj == "3") or ((not FAKE) and subj in TEST_IDS) else "train"
        ses = dict(
            path=str(p), subject=subj, split=split,
            fluorescence=z["fluorescence"].astype(float),
            t=z["fluor_timestamps"].astype(float),
            cue=z["cue"].astype(float),
            cue_contrast=z["cue_contrast"].astype(int),
            trial_start=z["trial_start"].astype(float),
            trial_stop=z["trial_stop"].astype(float),
            roi_centroids=z["roi_centroids"].astype(float),
            dt=float(np.median(np.diff(z["fluor_timestamps"].astype(float)))),
            meta=meta,
        )
        if FAKE:
            # ~10x fewer frames so the crash test finishes quickly; trial times are unchanged
            ses["fluorescence"] = ses["fluorescence"][::10]
            ses["t"] = ses["t"][::10]
            ses["cue"] = ses["cue"][::10]
            ses["dt"] = float(np.median(np.diff(ses["t"])))
        dec = v1.decode_d289(ses)
        om_c = v1.omega_from_angle(ses["cue"], ses["t"])
        ses["om_fly"] = -np.nan_to_num(om_c, nan=0.0)
        ses["dec"] = dec
        ses["om_bump"] = v1.omega_from_angle(dec["theta"], ses["t"])
        ses["vis_scale"] = np.zeros(len(ses["t"]))
        ses["trial_mask"] = {}
        zc = [i for i, c in enumerate(ses["cue_contrast"]) if int(c) == 1]
        for i, (st, en, c) in enumerate(zip(ses["trial_start"], ses["trial_stop"], ses["cue_contrast"])):
            m = (ses["t"] >= st + TRIM_S) & (ses["t"] < en) & (~dec["excl_align"])
            ses["trial_mask"][i] = dict(mask=m, contrast=int(c), start=float(st), stop=float(en),
                                        early_zc=bool(zc and i == zc[0]),
                                        late_zc=bool(zc and i == zc[-1] and zc[-1] != zc[0]))
            ses["vis_scale"][(ses["t"] >= st) & (ses["t"] < en)] = VIS_SCALE[int(c)]
        out.append(ses)
    return out


def trial_metrics_from_arrays(ses, th, R, trial_i):
    info = ses["trial_mask"][trial_i]
    m = info["mask"]
    om_b = v1.omega_from_angle(th, ses["t"])
    gs, cw, n = gs_corr(om_b[m], ses["om_fly"][m])
    heading_ref = -ses["cue"]
    return dict(
        subject=ses["subject"], split=ses["split"], trial=trial_i, contrast=info["contrast"],
        early_zc=info["early_zc"], late_zc=info["late_zc"],
        gain_slope=gs, corr_w=cw, n_turn=n,
        R_mean=float(np.nanmean(R[m])) if m.any() else float("nan"),
        R_off=roff(th[m], heading_ref[m]),
        delay_s=delay_s(om_b[m], ses["om_fly"][m], ses["dt"], ses["t"][m]),
        mean_abs_om_bump=float(np.nanmean(np.abs(om_b[m]))) if m.any() else float("nan"),
        mean_abs_om_fly=float(np.nanmean(np.abs(ses["om_fly"][m]))) if m.any() else float("nan"),
    )


def data_trial_rows(sessions):
    rows = []
    for ses in sessions:
        rows.extend(trial_metrics_from_arrays(ses, ses["dec"]["theta"], ses["dec"]["amp"], i)
                    for i in ses["trial_mask"])
    return pd.DataFrame(rows)


def pool_zero_contrast(df):
    """Per-fly mean of zero-contrast trial metrics (equal trial weight)."""
    z = df[df.contrast == 1]
    return z.groupby("subject")[["gain_slope", "corr_w", "R_mean", "R_off", "delay_s"]].mean()


def apply_oracle(ses, kp, om=None):
    o = ses["om_fly"] if om is None else om
    th0 = float(ses["dec"]["theta"][0])
    theta = th0 + np.concatenate([[0.0], np.cumsum(np.nan_to_num(o[1:], nan=0.0) * np.diff(ses["t"]))])
    X = 0.8 * np.maximum(0.0, np.cos(PHI16[None, :] - theta[:, None]))
    C = apply_kernel(X, ses["dt"], kp)
    a = np.maximum(C, 0.0)
    z = (a * np.exp(1j * PHI16)).sum(-1)
    th, R = np.angle(z), np.abs(z) / (a.sum(-1) + 1e-12)
    return th, R


def oracle_trial_rows(sessions, kp, mode="real", seed=0):
    rng = np.random.default_rng(RNG_ROOT + 7919 * seed)
    rows = []
    for ses in sessions:
        om = ses["om_fly"].copy()
        T = len(om)
        if mode == "shuffled":
            om = np.roll(om, int(rng.integers(int(0.2 * T), max(int(0.8 * T), int(0.2 * T) + 1))))
        elif mode == "zero":
            om = np.zeros_like(om)
        elif mode == "negated":
            om = -om
        th, R = apply_oracle(ses, kp, om)
        for i in ses["trial_mask"]:
            rec = trial_metrics_from_arrays(ses, th, R, i)
            rec["mode"] = mode
            rows.append(rec)
    return pd.DataFrame(rows)


# ----- model -----
G_SES = {}
G_SPEED_REF = 1.0
G_DA_CONST = 1.0
G_MOD = {}


def get_model(arm, seed):
    key = (arm, seed)
    if key not in G_MOD:
        G_MOD[key] = CM.Model(arm, seed)
    return G_MOD[key]


def syn_vel(m, k, pol, c, w, T_s, burn_s):
    dt = SYN_DT
    T = int(round(T_s / dt))
    burn = int(round(burn_s / dt))
    X = m.simulate(np.full(T, w), dt, k, pol, c)
    out = []
    for b in range(X.shape[1]):
        th, R = m.pva(X[:, b])
        dth = np.angle(np.exp(1j * np.diff(th[burn:])))
        g = float(dth.sum() / (dt * (T - burn - 1)) / (pol[b] * w)) if w != 0 else float("nan")
        out.append((g, float(np.nanmean(R[burn:]))))
    return out


def calibrate(arm, seed):
    m = get_model(arm, seed)
    nc = len(C_GRID)
    lo = np.full(nc, 0.02)
    hi = np.full(nc, 4.0)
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
        cal[c] = dict(k=float(k[i]), cal_gain=g, cal_R=R,
                      cal_ok=bool(np.isfinite(g) and abs(g - 1) <= 0.05 and R > SYN_R_MIN))
    syn = {c: [] for c in C_GRID}
    kk = np.array([cal[c]["k"] for c in C_GRID])
    for w in SYN_OMEGAS:
        res = syn_vel(m, kk, np.ones(nc), np.array(C_GRID), w, SYN_T, SYN_BURN)
        for i, c in enumerate(C_GRID):
            syn[c].append(dict(omega=w, gain=res[i][0], R=res[i][1],
                               ok=bool(0.5 <= res[i][0] <= 2.0 and res[i][1] > SYN_R_MIN)))
    for c in C_GRID:
        cal[c]["syn"] = syn[c]
        cal[c]["syn_ok"] = all(r["ok"] for r in syn[c])
    return cal


def _calib_job(a):
    arm, seed = a
    return (arm, seed), calibrate(arm, seed)


def eval_session(arm, seed, configs, ses, kp):
    m = get_model(arm, seed)
    k = np.array([c["k"] for c in configs])
    pol = np.array([float(c["pol"]) for c in configs])
    cc = np.array([c["c"] for c in configs])
    shift = 0
    if m.spec.get("mod_time") == "shuffled":
        T = len(ses["t"])
        n10 = int(math.ceil(10.0 / ses["dt"]))
        rng = np.random.default_rng(RNG_ROOT + 31 * int(ses["subject"]))
        shift = int(rng.integers(n10, T - n10)) if T > 2 * n10 + 1 else T // 2
    da_const = G_DA_CONST if m.spec.get("mod_time") == "constant" else None
    speed = np.abs(ses["om_fly"]) / G_SPEED_REF
    stripe = ses["cue"]
    vis = ses["vis_scale"]
    if arm == "NO_VISUAL" or not m.spec.get("visual", True):
        vis = np.zeros_like(vis)
    th0 = float(ses["dec"]["theta"][0])
    X = m.simulate(ses["om_fly"], ses["dt"], k, pol, cc, theta0=th0, speed=speed,
                   stripe=stripe, mod_shift=shift, da_const=da_const, vis_scale=vis)
    C = apply_kernel(X, ses["dt"], kp)
    out = [[] for _ in configs]
    for j in range(len(configs)):
        th, R = m.pva(C[:, j])
        for i in ses["trial_mask"]:
            rec = trial_metrics_from_arrays(ses, th, R, i)
            rec.update(arm=arm, seed=seed, c=configs[j]["c"], pol=configs[j]["pol"])
            out[j].append(rec)
    return [pd.DataFrame(r) for r in out]


def _eval_job(a):
    arm, seed, configs, split, kp = a
    frames = []
    for ses in G_SES[split]:
        frames.append(eval_session(arm, seed, configs, ses, kp))
    # concat per config across sessions
    return (arm, seed, split), [pd.concat([f[j] for f in frames], ignore_index=True) for j in range(len(configs))]


def select(rows, o_tr, data_gs_train):
    def key(r):
        gs, cw = r["gain_slope"], r["corr_w"]
        lo, hi = REL_LO * o_tr, REL_HI * o_tr
        inw = int(np.isfinite(gs) and np.isfinite(cw) and lo <= gs <= hi and cw > 0)
        dist = 1e9 if not np.isfinite(gs) else (0.0 if lo <= gs <= hi else (lo - gs if gs < lo else gs - hi))
        return (0 if r["syn_ok"] else 1, -inw, dist, -(cw if np.isfinite(cw) else -1e9),
                abs(gs - data_gs_train) if np.isfinite(gs) else 1e9, abs(math.log(r["c"])), 0 if r["pol"] == 1 else 1)
    return min(rows, key=key)


def beats(err_ctrl, err_chem):
    """err_* aligned lists over flies. Beats iff mean Δerr > 0 and every fly Δerr >= 0."""
    d = np.asarray(err_ctrl, float) - np.asarray(err_chem, float)
    ok = bool(np.all(np.isfinite(d)) and float(d.mean()) > 0 and np.all(d >= -1e-15))
    rng = np.random.default_rng(RNG_ROOT)
    if np.all(np.isfinite(d)) and len(d) >= 1:
        bs = rng.choice(d, (N_BOOT, len(d)), replace=True).mean(1)
        p = (1 + int((bs <= 0).sum())) / (1 + N_BOOT)
        lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    else:
        p, lo, hi = 1.0, float("nan"), float("nan")
    return dict(n=int(len(d)), mean=float(np.nanmean(d)), lo=lo, hi=hi, p=float(p),
                per_fly=d.tolist(), beats=ok)


def fly_zero_gs(df):
    return pool_zero_contrast(df)["gain_slope"]


def high_roff(df):
    h = df[df.contrast == 3]
    return h.groupby("subject")["R_off"].mean()


def main():
    global G_SPEED_REF, G_DA_CONST
    rec, h = require_freeze()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sessions = load_sessions()
    trn = [s for s in sessions if s["split"] == "train"]
    tes = [s for s in sessions if s["split"] == "test"]
    G_SES["train"] = trn
    G_SES["test"] = tes
    G_SPEED_REF = float(np.mean(np.concatenate([np.abs(s["om_fly"]) for s in trn])))
    G_DA_CONST = float(np.mean(np.concatenate([np.abs(s["om_fly"]) for s in trn])))
    if G_SPEED_REF <= 0:
        G_SPEED_REF = 1.0
    log("sessions train", [s["subject"] for s in trn], "test", [s["subject"] for s in tes],
        "speed_ref", G_SPEED_REF, "da_const", G_DA_CONST)

    ddf = data_trial_rows(sessions)
    ddf.to_csv(OUT / "data_trials.csv", index=False)
    dtr_f = pool_zero_contrast(ddf[ddf.split == "train"])
    dte_f = pool_zero_contrast(ddf[ddf.split == "test"])
    dtr = {k: float(dtr_f[k].mean()) for k in dtr_f.columns}
    dte = {k: float(dte_f[k].mean()) for k in dte_f.columns}
    log("data train zc", dtr)
    log("data test zc", dte)

    # Stage A: kernel fit on train zero-contrast
    grid = [(d, a, b) for d in D_GRID for (a, b) in FILTERS]
    krows = []
    for kp in grid:
        orc = oracle_trial_rows(trn, kp)
        z = orc[orc.contrast == 1]
        gs = float(z.groupby("subject")["gain_slope"].mean().mean())
        cw = float(z.groupby("subject")["corr_w"].mean().mean())
        dl = float(z.groupby("subject")["delay_s"].mean().mean())
        loss = ((gs - dtr["gain_slope"]) / FIT_SCALE_GS) ** 2 + ((dl - dtr["delay_s"]) / FIT_SCALE_DELAY) ** 2
        krows.append(dict(d=kp[0], tau_on=kp[1], tau_off=kp[2], oracle_gain_slope=gs, oracle_corr_w=cw,
                          oracle_delay_s=dl, loss=float(loss) if np.isfinite(loss) else 1e18))
    kdf = pd.DataFrame(krows)
    kdf.to_csv(OUT / "kernel_fit_train.csv", index=False)
    best = min(krows, key=lambda r: (r["loss"], r["d"], r["tau_on"], r["tau_off"]))
    kp = (best["d"], best["tau_on"], best["tau_off"])
    log("fitted kernel", kp, "loss", best["loss"], "oracle train gs", best["oracle_gain_slope"])

    def zc_summary(sessions, kp, mode="real", seed=0):
        df = oracle_trial_rows(sessions, kp, mode, seed)
        fm = pool_zero_contrast(df)
        return fm, {k: float(fm[k].mean()) for k in fm.columns}

    orc_te_f, orc_te = zc_summary(tes, kp)
    orc_tr_f, orc_tr = zc_summary(trn, kp)
    orc_te_f.to_csv(OUT / "oracle_test_fly_means.csv")
    shuf = [zc_summary(tes, kp, "shuffled", s)[1] for s in range(N_SHUF)]
    shuf_gs = [s["gain_slope"] for s in shuf]
    zero = zc_summary(tes, kp, "zero")[1]
    neg = zc_summary(tes, kp, "negated")[1]
    g0 = lambda x: x if np.isfinite(x) else 0.0
    o_te, o_tr = orc_te["gain_slope"], orc_tr["gain_slope"]
    S1 = bool(np.isfinite(o_te) and abs(o_te - dte["gain_slope"]) <= ORACLE_TOL and orc_te["corr_w"] > 0)
    S2 = bool(abs(float(np.mean(shuf_gs))) < NULL_ABS_MAX and all(g < 0.5 * o_te for g in shuf_gs))
    S3 = bool(abs(g0(zero["gain_slope"])) < NULL_ABS_MAX)
    S4 = bool(np.isfinite(neg["gain_slope"]) and neg["gain_slope"] < 0)
    sanity = dict(S1_oracle_near_data=S1, S2_shuffled_fails=S2, S3_stationary_fails=S3, S4_negated_negative=S4,
                  oracle_test=orc_te, oracle_train=orc_tr, shuffled_seed_gain_slopes=shuf_gs,
                  zero_test=zero, negated_test=neg, valid=bool(S1 and S2 and S3 and S4))
    log("SANITY", {k: sanity[k] for k in ("S1_oracle_near_data", "S2_shuffled_fails", "S3_stationary_fails",
                                         "S4_negated_negative", "valid")}, "oracle te/tr", o_te, o_tr)

    ctx = get_context("fork")
    with ctx.Pool(N_WORKERS) as pool:
        jobs = [(a, s) for a in SELECT_ARMS for s in range(SEEDED.get(a, 1))]
        cal = dict(pool.map(_calib_job, jobs))
        log("calibrated", len(cal))
        train_jobs = []
        for (a, s), cs in cal.items():
            cfgs = [dict(k=cs[c]["k"], pol=p, c=c) for p in POL_GRID for c in C_GRID]
            train_jobs.append((a, s, cfgs, "train", kp))
        train_res = dict(pool.map(_eval_job, train_jobs))
        log("train evals done")
        res, chosen = {}, {}
        for a in SELECT_ARMS:
            seeds = list(range(SEEDED.get(a, 1)))
            grid = []
            for p in POL_GRID:
                for c in C_GRID:
                    j = POL_GRID.index(p) * len(C_GRID) + C_GRID.index(c)
                    sms = [pool_zero_contrast(train_res[(a, s, "train")][j]) for s in seeds]
                    gs = float(np.nanmean([x["gain_slope"].mean() for x in sms]))
                    cw = float(np.nanmean([x["corr_w"].mean() for x in sms]))
                    grid.append(dict(arm=a, pol=p, c=c, k=[cal[(a, s)][c]["k"] for s in seeds],
                                     syn_ok=all(cal[(a, s)][c]["syn_ok"] for s in seeds),
                                     cal_ok=all(cal[(a, s)][c]["cal_ok"] for s in seeds),
                                     gain_slope=gs, corr_w=cw))
            pd.DataFrame(grid).to_csv(OUT / f"train_grid_{a}.csv", index=False)
            ch = select(grid, o_tr, dtr["gain_slope"])
            chosen[a] = ch
            log("chosen", a, {k: ch[k] for k in ("pol", "c", "syn_ok", "gain_slope", "corr_w")})
        chem = chosen["CHEMFLY"]
        test_jobs = []
        for a in SELECT_ARMS:
            ch = chosen[a]
            for i, s in enumerate(range(SEEDED.get(a, 1))):
                test_jobs.append((a, s, [dict(k=ch["k"][i], pol=ch["pol"], c=ch["c"])], "test", kp))
        for a in ABLATION_ARMS:
            test_jobs.append((a, 0, [dict(k=chem["k"][0], pol=chem["pol"], c=chem["c"])], "test", kp))
        test_res = dict(pool.map(_eval_job, test_jobs))
        log("test evals done")

    # gather held-out
    flies = list(dte_f.index)
    arms_out = {}
    test_trials = []
    for a in SELECT_ARMS + ABLATION_ARMS:
        seeds = list(range(SEEDED.get(a, 1))) if a in SELECT_ARMS else [0]
        dfs = [test_res[(a, s, "test")][0] for s in seeds]
        df = pd.concat(dfs).groupby(["subject", "trial", "contrast", "early_zc", "late_zc"], as_index=False).mean(numeric_only=True)
        df["arm"] = a
        test_trials.append(df)
        z = pool_zero_contrast(df)
        h = high_roff(df)
        zc0 = df[(df.contrast == 1) & (df.early_zc)].groupby("subject")["gain_slope"].mean()
        zc1 = df[(df.contrast == 1) & (df.late_zc)].groupby("subject")["gain_slope"].mean()
        arms_out[a] = dict(
            gain_slope=float(z["gain_slope"].mean()), corr_w=float(z["corr_w"].mean()),
            R_off_high=float(h.mean()) if len(h) else float("nan"),
            R_off_zero=float(pool_zero_contrast(df)["R_off"].mean()),
            fly_gs=z["gain_slope"].to_dict(), fly_corr=z["corr_w"].to_dict(),
            fly_R_off_high=h.to_dict(),
            fly_gs_early=zc0.to_dict(), fly_gs_late=zc1.to_dict(),
        )
        log(a, "gs", arms_out[a]["gain_slope"], "corr", arms_out[a]["corr_w"],
            "Roff_hi", arms_out[a]["R_off_high"])
    pd.concat(test_trials, ignore_index=True).to_csv(OUT / "test_trials.csv", index=False)

    # P1 comparisons
    dg = dte_f["gain_slope"]
    e_chem = [abs(arms_out["CHEMFLY"]["fly_gs"].get(f, np.nan) - dg[f]) for f in flies]
    comps = {}
    for a in [x for x in SELECT_ARMS + ABLATION_ARMS if x != "CHEMFLY"]:
        e = [abs(arms_out[a]["fly_gs"].get(f, np.nan) - dg[f]) for f in flies]
        comps[a] = beats(e, e_chem)
        comps[a]["flies"] = list(flies)
    window = bool(np.isfinite(arms_out["CHEMFLY"]["gain_slope"]) and
                  REL_LO * o_te <= arms_out["CHEMFLY"]["gain_slope"] <= REL_HI * o_te and
                  arms_out["CHEMFLY"]["corr_w"] > 0)
    gate = bool(sanity["valid"] and window)
    p1_success = bool(gate and all(comps[a]["beats"] for a in REQUIRED_BEATS))

    # P2
    dh = ddf[(ddf.split == "test") & (ddf.contrast == 3)].groupby("subject")["R_off"].mean()
    p2_flies = [f for f in flies if f in dh.index]
    e2c = [abs(arms_out["CHEMFLY"]["fly_R_off_high"].get(f, np.nan) - dh[f]) for f in p2_flies]
    p2_comps = {}
    for a in P2_BEATS:
        e = [abs(arms_out[a]["fly_R_off_high"].get(f, np.nan) - dh[f]) for f in p2_flies]
        p2_comps[a] = beats(e, e2c)
    p2_success = bool(all(p2_comps[a]["beats"] for a in P2_BEATS))
    data_high = float(dh.mean())
    data_zero_roff = float(ddf[(ddf.split == "test") & (ddf.contrast == 1)].groupby("subject")["R_off"].mean().mean())

    # early vs late descriptive
    early_late = {}
    for a in ["DATA"] + SELECT_ARMS + ABLATION_ARMS:
        if a == "DATA":
            e = ddf[(ddf.split == "test") & (ddf.contrast == 1) & (ddf.early_zc)].groupby("subject")["gain_slope"].mean()
            l = ddf[(ddf.split == "test") & (ddf.contrast == 1) & (ddf.late_zc)].groupby("subject")["gain_slope"].mean()
        else:
            e = pd.Series(arms_out[a]["fly_gs_early"])
            l = pd.Series(arms_out[a]["fly_gs_late"])
        early_late[a] = dict(early=e.to_dict(), late=l.to_dict(),
                             d_late_minus_early={f: float(l[f] - e[f]) for f in e.index if f in l.index})

    summary = dict(
        prereg_sha=h, freeze=rec, kernel=dict(d=kp[0], tau_on=kp[1], tau_off=kp[2]),
        data_train=dtr, data_test=dte,
        data_test_R_off_high=data_high, data_test_R_off_zero=data_zero_roff,
        sanity=sanity, chosen=chosen, arms=arms_out,
        p1_comparisons=comps, p1_window=window, p1_gate=gate, p1_success=p1_success,
        p2_comparisons=p2_comps, p2_success=p2_success,
        early_late=early_late, speed_ref=G_SPEED_REF, da_const=G_DA_CONST,
        wall_s=time.time() - t0, fake=FAKE,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log("P1 gate", gate, "P1 success", p1_success, "P2 success", p2_success, "wall_s", summary["wall_s"])


if __name__ == "__main__":
    main()

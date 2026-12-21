#!/usr/bin/env python3
"""CHEMFLY-NOORMAN-1 official run. Refuses to run unless PREREG.md is frozen and code hashes match.

Train flies 377/378/387/388/389, held-out 390–394, Noorman 2024 dark walking.
Per-fly drive scale α on trial A; evaluation on trials B–E; early=B, late=E.

Set COMPASS_NOORMAN1_FAKE=1 for a crash test that never opens flies 390–394.
"""
from __future__ import annotations
import os, sys, json, math, time, hashlib, traceback
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd
from multiprocessing import get_context
from scipy.signal import lfilter

HERE = Path(__file__).resolve().parent
CF = HERE.parent
for p in (CF / "scripts", HERE / "scripts", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
sys.path.insert(0, str(HERE))
import run_experiment as v1
import chemfly_model as CM

FAKE = os.environ.get("COMPASS_NOORMAN1_FAKE") == "1"
OUT = Path(os.environ.get("COMPASS_NOORMAN1_OUT", str(HERE / ("dev/out_fake" if FAKE else "out"))))
PREREG, FREEZE, FROZEN = HERE / "PREREG.md", HERE / "PREREG.freeze", HERE / "PREREG.frozen.md"
_BOX_DATA = Path("/workspace/flybrain/data_sources/noorman2024/compact/flies")


def _resolve_dir(marker, env_var, box_path, rels=()):
    """Path-only lookup for a directory that contains marker: env, script dir, /kaggle/input/**, box path."""
    cands = []
    env = os.environ.get(env_var, "").strip()
    if env:
        p = Path(env)
        cands.append(p)
        if p.is_file():
            cands.append(p.parent)
    here = Path(__file__).resolve().parent
    for r in rels:
        cands.append(here / r)
    kin = Path("/kaggle/input")
    if kin.exists():
        cands.extend(p.parent for p in sorted(kin.glob(f"**/{marker}")))
    cands.append(Path(box_path))
    seen = set()
    for p in cands:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        try:
            if p.is_dir() and (p / marker).is_file():
                return p
        except OSError:
            continue
    raise FileNotFoundError(
        f"directory containing {marker} not found (tried env {env_var}, script dir, /kaggle/input/**, {box_path})"
    )


DATA = _resolve_dir(
    "fly_377.npz",
    "COMPASS_NOORMAN1_DATA",
    _BOX_DATA,
    rels=("compact_flies", Path("..") / "compact_flies", Path("data") / "flies"),
)
CODE_FILES = ("run_noorman1.py", "chemfly_model.py", "build_network.py")
RNG_ROOT = 20261118
N_WORKERS = int(os.environ.get("COMPASS_NOORMAN1_WORKERS", "5"))
TRAIN_IDS = (377, 378, 387, 388, 389)
TEST_IDS = (390, 391, 392, 393, 394)
TRIM_S = 3.0
TURN_TH = np.deg2rad(30)
STILL_TH = np.deg2rad(5)
MIN_TURN = 30
R_CLEAR = 0.125
MIN_STILL = 10
OMEGA_SIGN = -1.0  # locked on train
ALPHA_LO, ALPHA_HI = 0.25, 2.0
D_GRID = (0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32)
TON_GRID = (0.02, 0.05, 0.10, 0.15)
TOFF_GRID = (0.15, 0.25, 0.40, 0.60, 0.80)
FILTERS = ((0.0, 0.0),) + tuple((a, b) for a in TON_GRID for b in TOFF_GRID)
FIT_SCALE_GS, FIT_SCALE_DELAY = 0.10, 0.05
ORACLE_TOL = 0.15
NULL_ABS_MAX = 0.20
N_SHUF = 8
POL_GRID = (+1, -1)
C_GRID = (0.25, 0.5, 1.0, 2.0)
SEEDED = {"SCRAMBLED_RECEPTORS": 4, "PARAM_NUISANCE": 4}
SELECT_ARMS = ["CHEMFLY", "OLD_LABELS", "PARAM_NUISANCE", "SCRAMBLED_RECEPTORS"]
ABLATION_ARMS = ["NO_VISUAL", "CONSTANT_MOD", "TIME_SHUFFLED_MOD", "KO_DA", "KO_OA", "KO_mAChRB", "KO_GLIA"]
REQUIRED_BEATS = ("OLD_LABELS", "PARAM_NUISANCE", "SCRAMBLED_RECEPTORS")
SYN_OMEGAS = (0.2, 0.5, 1.0, 2.0, 4.0)
SYN_DT, SYN_T, SYN_BURN, SYN_R_MIN = 0.1, 15.0, 5.0, 0.3
CAL_T, CAL_BURN = 10.0, 3.0
N_BOOT = 10000
PHI16 = 2 * np.pi * np.arange(16) / 16
FAKE_T = 20.0
FAKE_GAP_CAP = 2.0
EVAL_TRIALS = tuple("BCDE")
CHANGE_METRICS = ("dgs", "ddrift", "dR")
CHANGE_LABEL = dict(dgs="P1_gain", ddrift="P2_drift", dR="P3_amplitude")

G_FLIES = {}
G_SPEED_REF = 1.0
G_DA_CONST = 1.0
G_ALPHA = {}
G_MOD = {}
G_KP = (0.04, 0.15, 0.25)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require_freeze():
    if FAKE:
        return "FAKE dry run (not frozen)", "fake"
    if not FREEZE.exists() or not FROZEN.exists():
        raise SystemExit("NOORMAN-1 PREREG not frozen; refuse to run.")
    rec = FREEZE.read_text()
    kv = dict(l.split(None, 1) for l in rec.strip().splitlines() if " " in l)
    h = sha(PREREG)
    if kv.get("sha256", "").strip() != h or sha(FROZEN) != h:
        raise SystemExit("PREREG hash mismatch")
    for f in CODE_FILES + ("data/chemfly_net_v783.npz",):
        if kv.get(f"code_{f}", "").strip() != sha(HERE / f):
            raise SystemExit(f"code/data hash mismatch for {f}")
    return rec.strip(), h


def preflight_files():
    """Fail fast if RNA, net, or fly files are missing. Does not open held-out values."""
    need = [CM._rna_path(), CM._net_path()]
    ids = list(TRAIN_IDS) if FAKE else list(TRAIN_IDS) + list(TEST_IDS)
    need += [DATA / f"fly_{i}.npz" for i in ids]
    miss = [str(p) for p in need if not Path(p).is_file()]
    if miss:
        raise SystemExit("NOORMAN-1 missing required data files: " + "; ".join(miss))
    log("preflight ok", "rna", need[0], "net", need[1], "n_flies", len(ids), "data", DATA)


def gs_corr(om_y, om_x, min_abs=TURN_TH):
    m = np.isfinite(om_y) & np.isfinite(om_x) & (np.abs(om_x) > min_abs)
    if m.sum() < 20:
        return float("nan"), float("nan"), int(m.sum())
    x, y = om_x[m], om_y[m]
    return float(np.dot(x, y) / np.dot(x, x)), float(np.corrcoef(x, y)[0, 1]), int(m.sum())


def delay_s(om_y, om_x, dt, excl=None, max_lag_s=0.5, min_turn=MIN_TURN):
    """Positive delay: bump trails fly. Lag on the continuous series; turning mask at lagged times (v1/v8 / STATE-2)."""
    om_y = np.asarray(om_y, float)
    om_x = np.asarray(om_x, float)
    T = len(om_y)
    excl = np.zeros(T, dtype=bool) if excl is None else np.asarray(excl, bool)
    max_lag = int(round(max_lag_s / dt))
    best_l, best_c = 0, -np.inf
    for lag in range(0, max_lag + 1):
        if lag == 0:
            m = (~excl) & np.isfinite(om_y) & np.isfinite(om_x) & (np.abs(om_x) > TURN_TH)
            x, y = om_y[m], om_x[m]
        else:
            m = np.zeros(T, dtype=bool)
            m[lag:] = ((np.abs(om_x[:-lag]) > TURN_TH) & (~excl[lag:])
                       & np.isfinite(om_y[lag:]) & np.isfinite(om_x[:-lag]))
            if not m.any():
                continue
            x, y = om_y[m], om_x[np.where(m)[0] - lag]
        if len(x) < min_turn or np.std(x) < 1e-12 or np.std(y) < 1e-12:
            continue
        c = float(np.corrcoef(x, y)[0, 1])
        if c > best_c:
            best_c, best_l = c, lag
    return float("nan") if best_c == -np.inf else float(best_l * dt)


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


def drift_still(om_b, om_f, R, m):
    s = m & np.isfinite(om_b) & np.isfinite(om_f) & (np.abs(om_f) < STILL_TH)
    if R is not None:
        s = s & np.isfinite(R) & (R > R_CLEAR)
    if int(s.sum()) < MIN_STILL:
        return float("nan"), int(s.sum())
    return float(np.nanmean(np.abs(om_b[s]))), int(s.sum())


def metrics_on_mask(om_b, om_f, R, t, m):
    dt = float(np.median(np.diff(t[np.isfinite(t)]))) if m.sum() > 2 else 0.1
    gs, cw, n = gs_corr(om_b[m], om_f[m])
    d_s, n_still = drift_still(om_b, om_f, R, m)
    return dict(
        gain_slope=gs, corr_w=cw, n_turn=n,
        R_mean=float(np.nanmean(R[m])) if R is not None and np.any(m) else float("nan"),
        delay_s=delay_s(om_b, om_f, dt, excl=~m),
        drift_still=d_s, n_still=n_still, n_mask=int(np.asarray(m).sum()),
    )


def trial_windows(tr):
    tt = tr["t"]
    t0 = tt[0]
    raw = tt >= (t0 + TRIM_S)
    cal = raw if tr["label"] == "A" else np.zeros(len(tt), dtype=bool)
    ev = raw & (~cal)
    return raw, cal, ev


def load_fly(fid, split):
    z = np.load(DATA / f"fly_{fid}.npz", allow_pickle=True)
    t = z["t"].astype(float)
    rot = OMEGA_SIGN * np.deg2rad(z["rotate_deg_s"].astype(float))
    phase = z["bump_phase_rad"].astype(float)
    R = z["bump_R"].astype(float)
    fwd = z["forward"].astype(float)
    labels = [str(x) for x in z["trial_label"]]
    ntr, T = phase.shape
    if FAKE:
        nkeep = int(round(FAKE_T / float(np.median(np.diff(t[0])))))
        nkeep = max(50, min(T, nkeep))
    else:
        nkeep = T
    trials = []
    for i in range(ntr):
        tt, om, ph, rr, fw = t[i, :nkeep], rot[i, :nkeep], phase[i, :nkeep], R[i, :nkeep], fwd[i, :nkeep]
        dt = float(np.median(np.diff(tt)))
        om_b = v1.omega_from_angle(ph, tt)
        gap_before = 0.0
        if i > 0:
            gap_before = float(t[i, 0] - t[i - 1, nkeep - 1 if FAKE else -1])
            if FAKE:
                gap_before = float(min(max(gap_before, 0.0), FAKE_GAP_CAP))
        rec = dict(
            i=i, label=labels[i], t=tt, dt=dt, om_fly=om, om_bump=om_b,
            phase=ph, R=rr, forward=fw, gap_before=gap_before,
        )
        rec["raw"], rec["cal"], rec["ev"] = trial_windows(rec)
        trials.append(rec)
    return dict(fly_id=int(fid), subject=str(fid), split=split, trials=trials,
                theta0=float(trials[0]["phase"][0]), dt=float(trials[0]["dt"]))


def load_flies():
    out = []
    want = list(TRAIN_IDS) if FAKE else list(TRAIN_IDS) + list(TEST_IDS)
    for fid in want:
        split = "train" if fid in TRAIN_IDS else "test"
        out.append(load_fly(fid, split))
    return out


def build_concat(fl, alpha, speed_ref, mode="real", seed=0, use_alpha=True):
    """Concatenate A, gaps, B, … E. mode in {real, shuffled, zero, negated} applies to drive only."""
    rng = np.random.default_rng(RNG_ROOT + 7919 * seed + int(fl["fly_id"]))
    a = float(alpha if use_alpha else 1.0)
    t_parts, om_parts, spd_parts, is_gap = [], [], [], []
    slices = {}
    cursor = 0
    dt = fl["dt"]
    last_t = None
    for i, tr in enumerate(fl["trials"]):
        if i > 0 and tr["gap_before"] > dt / 2:
            n = max(1, int(round(tr["gap_before"] / dt)))
            t0 = (last_t + dt) if last_t is not None else 0.0
            t_gap = t0 + np.arange(n) * dt
            t_parts.append(t_gap)
            om_parts.append(np.zeros(n))
            spd_parts.append(np.zeros(n))
            is_gap.append(np.ones(n, dtype=bool))
            last_t = float(t_gap[-1])
            cursor += n
        sl = slice(cursor, cursor + len(tr["t"]))
        slices[tr["label"]] = sl
        t_parts.append(tr["t"])
        om_parts.append(a * tr["om_fly"].copy())
        denom = speed_ref if speed_ref > 0 else 1.0
        spd_parts.append(np.abs(tr["forward"]) / denom)
        is_gap.append(np.zeros(len(tr["t"]), dtype=bool))
        last_t = float(tr["t"][-1])
        cursor += len(tr["t"])
    t = np.concatenate(t_parts)
    om = np.concatenate(om_parts)
    spd = np.concatenate(spd_parts)
    gap = np.concatenate(is_gap)
    if mode == "shuffled":
        # shuffle only in-trial samples; keep gaps at 0
        idx = np.where(~gap)[0]
        if len(idx) > 4:
            T = len(idx)
            sh = int(rng.integers(max(1, int(0.2 * T)), max(int(0.8 * T), 2)))
            om[idx] = np.roll(om[idx], sh)
            spd[idx] = np.roll(spd[idx], sh)
    elif mode == "zero":
        om = np.zeros_like(om)
    elif mode == "negated":
        om = -om
    return dict(t=t, om_drive=om, speed=spd, gap=gap, slices=slices, dt=dt)


def apply_oracle_concat(fl, kp, alpha, mode="real", seed=0, use_alpha=True):
    cat = build_concat(fl, alpha, G_SPEED_REF if G_SPEED_REF > 0 else 1.0, mode=mode, seed=seed, use_alpha=use_alpha)
    th0 = float(fl["theta0"])
    theta = th0 + np.concatenate([[0.0], np.cumsum(np.nan_to_num(cat["om_drive"][1:], nan=0.0) * np.diff(cat["t"]))])
    X = 0.8 * np.maximum(0.0, np.cos(PHI16[None, :] - theta[:, None]))
    C = apply_kernel(X, cat["dt"], kp)
    a = np.maximum(C, 0.0)
    z = (a * np.exp(1j * PHI16)).sum(-1)
    th = np.angle(z)
    R = np.abs(z) / (a.sum(-1) + 1e-12)
    return th, R, cat


def fly_trial_table(fl, th_cat, R_cat, cat, kind="model"):
    rows = []
    for tr in fl["trials"]:
        sl = cat["slices"][tr["label"]]
        th = th_cat[sl]
        Rc = R_cat[sl]
        om_b = v1.omega_from_angle(th, tr["t"])
        for win, m in (("raw", tr["raw"]), ("cal", tr["cal"]), ("ev", tr["ev"])):
            rec = metrics_on_mask(om_b, tr["om_fly"], Rc, tr["t"], m)
            rec.update(subject=fl["subject"], fly=fl["fly_id"], split=fl["split"],
                       trial=tr["label"], window=win, kind=kind)
            rows.append(rec)
    return pd.DataFrame(rows)


def data_trial_table(flies):
    rows = []
    for fl in flies:
        for tr in fl["trials"]:
            for win, m in (("raw", tr["raw"]), ("cal", tr["cal"]), ("ev", tr["ev"])):
                rec = metrics_on_mask(tr["om_bump"], tr["om_fly"], tr["R"], tr["t"], m)
                rec.update(subject=fl["subject"], fly=fl["fly_id"], split=fl["split"],
                           trial=tr["label"], window=win, kind="data")
                rows.append(rec)
    return pd.DataFrame(rows)


def eval_means(tdf, fly_ids=None):
    ev = tdf[(tdf["window"] == "ev") & (tdf["trial"].isin(EVAL_TRIALS))]
    if fly_ids is not None:
        ev = ev[ev["fly"].isin(list(fly_ids))]
    if ev.empty:
        return ev, dict(gain_slope=float("nan"), corr_w=float("nan"), delay_s=float("nan"),
                        R_mean=float("nan"), drift_still=float("nan"))
    fly = ev.groupby("fly")[["gain_slope", "corr_w", "delay_s", "R_mean", "drift_still"]].mean()
    return fly, {k: float(fly[k].mean()) for k in fly.columns}


def fit_alpha(data_gs, orc_gs, n_turn):
    if n_turn < MIN_TURN:
        return 1.0
    if np.isfinite(orc_gs) and abs(orc_gs) > 0.2 and np.isfinite(data_gs):
        return float(np.clip(data_gs / orc_gs, ALPHA_LO, ALPHA_HI))
    return 1.0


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


def eval_fly(arm, seed, configs, fl, kp):
    m = get_model(arm, seed)
    k = np.array([c["k"] for c in configs])
    pol = np.array([float(c["pol"]) for c in configs])
    cc = np.array([c["c"] for c in configs])
    alpha = float(G_ALPHA[fl["fly_id"]])
    cat = build_concat(fl, alpha, G_SPEED_REF)
    shift = 0
    if m.spec.get("mod_time") == "shuffled":
        T = len(cat["om_drive"])
        n10 = int(math.ceil(10.0 / cat["dt"]))
        rng = np.random.default_rng(RNG_ROOT + 31 * int(fl["fly_id"]))
        shift = int(rng.integers(n10, T - n10)) if T > 2 * n10 + 1 else max(1, T // 2)
    da_const = G_DA_CONST if m.spec.get("mod_time") == "constant" else None
    speed = np.ones_like(cat["speed"]) if m.spec.get("mod_time") == "constant" else cat["speed"]
    X = m.simulate(cat["om_drive"], cat["dt"], k, pol, cc, theta0=fl["theta0"],
                   speed=speed, stripe=None, mod_shift=shift, da_const=da_const, vis_scale=None)
    C = apply_kernel(X, cat["dt"], kp)
    trial_out = []
    for j in range(len(configs)):
        th, R = m.pva(C[:, j])
        tdf = fly_trial_table(fl, th, R, cat, kind=f"{arm}:{seed}")
        tdf["arm"] = arm
        tdf["seed"] = seed
        tdf["c"] = configs[j]["c"]
        tdf["pol"] = configs[j]["pol"]
        trial_out.append(tdf)
    return trial_out


def _eval_job(a):
    arm, seed, configs, split, kp = a
    frames = []
    for fl in G_FLIES[split]:
        frames.append(eval_fly(arm, seed, configs, fl, kp))
    trials = [pd.concat([f[j] for f in frames], ignore_index=True) for j in range(len(configs))]
    return (arm, seed, split), trials


def select(rows, data_gs, data_dl):
    def key(r):
        gs, dl, cw = r["gain_slope"], r["delay_s"], r["corr_w"]
        loss = 1e18
        if np.isfinite(gs) and np.isfinite(dl):
            loss = ((gs - data_gs) / FIT_SCALE_GS) ** 2 + ((dl - data_dl) / FIT_SCALE_DELAY) ** 2
        return (0 if r["syn_ok"] else 1,
                0 if (np.isfinite(cw) and cw > 0) else 1,
                loss,
                abs(math.log(r["c"])) if r["c"] > 0 else 1e9,
                0 if r["pol"] == 1 else 1)
    return min(rows, key=key)


def change_scores(tdf):
    """Per-fly E-minus-B change scores from ev windows."""
    ev = tdf[(tdf["window"] == "ev") & (tdf["trial"].isin(("B", "E")))]
    rows = []
    for fly, g in ev.groupby("fly"):
        rec = dict(fly=int(fly), subject=str(int(fly)))
        ok = True
        try:
            b = g[g["trial"] == "B"].iloc[0]
            e = g[g["trial"] == "E"].iloc[0]
        except Exception:
            rec.update(dgs=np.nan, ddrift=np.nan, dR=np.nan,
                       eligible_dgs=False, eligible_ddrift=False, eligible_dR=False)
            rows.append(rec)
            continue
        rec["eligible_dgs"] = bool(b["n_turn"] >= MIN_TURN and e["n_turn"] >= MIN_TURN
                                   and np.isfinite(b["gain_slope"]) and np.isfinite(e["gain_slope"]))
        rec["dgs"] = float(e["gain_slope"] - b["gain_slope"]) if rec["eligible_dgs"] else float("nan")
        rec["eligible_ddrift"] = bool(b["n_still"] >= MIN_STILL and e["n_still"] >= MIN_STILL
                                      and np.isfinite(b["drift_still"]) and np.isfinite(e["drift_still"]))
        rec["ddrift"] = float(e["drift_still"] - b["drift_still"]) if rec["eligible_ddrift"] else float("nan")
        rec["eligible_dR"] = bool(b["n_mask"] > 0 and e["n_mask"] > 0
                                  and np.isfinite(b["R_mean"]) and np.isfinite(e["R_mean"]))
        rec["dR"] = float(e["R_mean"] - b["R_mean"]) if rec["eligible_dR"] else float("nan")
        rec["gs_B"], rec["gs_E"] = float(b["gain_slope"]), float(e["gain_slope"])
        rec["R_B"], rec["R_E"] = float(b["R_mean"]), float(e["R_mean"])
        rec["drift_B"], rec["drift_E"] = float(b["drift_still"]), float(e["drift_still"])
        rec["n_turn_B"], rec["n_turn_E"] = int(b["n_turn"]), int(e["n_turn"])
        # descriptive slopes across B-C-D-E
        ev_all = tdf[(tdf["window"] == "ev") & (tdf["fly"] == fly) & (tdf["trial"].isin(EVAL_TRIALS))]
        order = {lab: i for i, lab in enumerate(EVAL_TRIALS)}
        ev_all = ev_all.copy()
        ev_all["idx"] = ev_all["trial"].map(order)
        for name, col in (("slope_gs", "gain_slope"), ("slope_drift", "drift_still"), ("slope_R", "R_mean")):
            sub = ev_all[np.isfinite(ev_all[col])]
            if len(sub) >= 3:
                x = sub["idx"].to_numpy(float)
                y = sub[col].to_numpy(float)
                rec[name] = float(np.polyfit(x, y, 1)[0])
            else:
                rec[name] = float("nan")
        rows.append(rec)
        _ = ok
    return pd.DataFrame(rows)


def beats(err_ctrl, err_chem, fly_ids):
    d = np.asarray(err_ctrl, float) - np.asarray(err_chem, float)
    n = int(np.isfinite(d).sum())
    d_ok = d[np.isfinite(d)]
    n_nonneg = int((d_ok >= -1e-15).sum()) if n else 0
    med = float(np.median(d_ok)) if n else float("nan")
    ok = bool(n >= 4 and med > 0 and n_nonneg >= 4)
    rng = np.random.default_rng(RNG_ROOT)
    if n >= 1:
        bs = rng.choice(d_ok, (N_BOOT, n), replace=True).mean(1)
        p = (1 + int((bs <= 0).sum())) / (1 + N_BOOT)
        lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    else:
        p, lo, hi = 1.0, float("nan"), float("nan")
    return dict(n=n, flies=[int(f) for f in fly_ids], median=med, mean=float(np.mean(d_ok)) if n else float("nan"),
                n_nonneg=n_nonneg, lo=lo, hi=hi, p=float(p), per_fly=d.tolist(), beats=ok)


def write_results(path, summary):
    s = summary
    san = s["sanity"]
    lines = []
    lines.append("# RESULTS: CHEMFLY-NOORMAN-1")
    lines.append("")
    lines.append(f"- Prereg sha256: `{s['prereg_sha']}`")
    lines.append(f"- Freeze: see `PREREG.freeze`. Official run wall time {s['wall_s']:.1f} s.")
    lines.append(f"- Fake run: {s['fake']}. One shot, no post-hoc tuning.")
    lines.append(f"- Kernel (Stage A, train B–E): d={s['kernel']['d']}, τ_on={s['kernel']['tau_on']}, τ_off={s['kernel']['tau_off']}")
    lines.append(f"- Alphas: {s['alphas']}")
    lines.append("")
    lines.append("## Pass / fail per criterion")
    lines.append("")
    def yn(ok):
        return "PASS" if ok else "FAIL"
    lines.append(f"- S1 (oracle vs data, robust): {yn(san['S1'])}")
    lines.append(f"  - S1 mean: {yn(san['S1_mean'])} (mean data gs={san['oracle_test'].get('data_gs', san.get('data_test',{}).get('gain_slope'))}, "
                 f"oracle gs={san['oracle_test']['gain_slope']}, |Δ|={abs(san['oracle_test']['gain_slope']-s['data_test']['gain_slope']):.3f})")
    lines.append(f"  - S1 median: {yn(san['S1_median'])} (median |Δ|={san['median_abs_dgs']:.3f})")
    lines.append(f"  - S1 majority: {yn(san['S1_majority'])} ({san['n_s1_ok']}/5 flies within 0.15)")
    lines.append(f"- S2 (shuffled ω): {yn(san['S2_shuffled_fails'])}")
    lines.append(f"- S3 (stationary): {yn(san['S3_stationary_fails'])}")
    lines.append(f"- S4 (negated ω): {yn(san['S4_negated_negative'])}")
    lines.append(f"- Metric valid: {yn(san['valid'])}")
    lines.append(f"- P1 (Δgs, E−B vs three controls): {yn(s['p1_success'])}")
    lines.append(f"- P2 (Δdrift, E−B vs three controls): {yn(s['p2_success'])}")
    lines.append(f"- P3 (ΔR, E−B vs three controls): {yn(s['p3_success'])}")
    lines.append(f"- OVERALL CHEMFLY SUCCESS (P1 ∧ P2 ∧ P3): {yn(s['overall_success'])}")
    lines.append("")
    lines.append("Per-control beat flags (median Δerr > 0 and Δerr ≥ 0 on ≥ 4 eligible held-out flies):")
    for pname, key in (("P1", "p1_comparisons"), ("P2", "p2_comparisons"), ("P3", "p3_comparisons")):
        comps = s[key]
        bits = [f"{c}={'beat' if comps[c]['beats'] else 'not-beat'} (median Δerr={comps[c]['median']:.4f}, n={comps[c]['n']})"
                for c in REQUIRED_BEATS]
        lines.append(f"- {pname}: " + "; ".join(bits))
    lines.append("")
    lines.append("## Plain summary")
    lines.append("")
    lines.append(s["plain_summary"])
    lines.append("")
    lines.append("No post-hoc retuning was performed. Seeded-control and ablation tables are in `out/`.")
    path.write_text("\n".join(lines) + "\n")


def plain_summary(summary):
    san = summary["sanity"]
    parts = []
    if summary["fake"]:
        return ("This was a FAKE crash test (short train trials only, held-out flies never opened). "
                "It is not an official result.")
    if not san["valid"]:
        parts.append(
            f"The metric-valid gate failed (S1={san['S1']}, S2={san['S2_shuffled_fails']}, "
            f"S3={san['S3_stationary_fails']}, S4={san['S4_negated_negative']}), so P1–P3 cannot be claimed."
        )
    else:
        parts.append(
            "The perfect-integrator metric was valid on held-out flies under the pre-registered "
            f"robust S1 rule ({san['n_s1_ok']}/5 flies within 0.15; median |Δ|={san['median_abs_dgs']:.3f})."
        )
    verdict = []
    for lab, ok in (("gain change (P1)", summary["p1_success"]),
                    ("still-drift change (P2)", summary["p2_success"]),
                    ("bump-amplitude change (P3)", summary["p3_success"])):
        verdict.append(f"{lab} {'PASS' if ok else 'FAIL'}")
    parts.append("CHEMFLY vs OLD_LABELS, PARAM_NUISANCE and SCRAMBLED_RECEPTORS: " + "; ".join(verdict) + ".")
    parts.append(
        ("Overall success (all three change tests) was "
         + ("claimed." if summary["overall_success"] else "not claimed.")
         + " These numbers are from the single frozen run.")
    )
    return " ".join(parts)


def main():
    global G_SPEED_REF, G_DA_CONST, G_KP
    rec, prereg_hash = require_freeze()
    preflight_files()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    flies = load_flies()
    trn = [f for f in flies if f["split"] == "train"]
    tes = [f for f in flies if f["split"] == "test"]
    G_FLIES["train"] = trn
    G_FLIES["test"] = tes
    # speed_ref: train only, all post-trim frames
    fwd = np.concatenate([np.abs(tr["forward"][tr["raw"]]) for fl in trn for tr in fl["trials"]])
    G_SPEED_REF = float(np.nanmean(fwd)) if fwd.size else 1.0
    if not np.isfinite(G_SPEED_REF) or G_SPEED_REF <= 0:
        G_SPEED_REF = 1.0
    om_tr = np.concatenate([np.abs(tr["om_fly"][tr["raw"]]) for fl in trn for tr in fl["trials"]])
    G_DA_CONST = float(np.nanmean(om_tr)) if om_tr.size else 1.0
    log("flies train", [f["fly_id"] for f in trn], "test", [f["fly_id"] for f in tes],
        "speed_ref", G_SPEED_REF, "da_const", G_DA_CONST, "fake", FAKE)

    ddf = data_trial_table(flies)
    ddf.to_csv(OUT / "data_trials.csv", index=False)

    # Stage A: kernel on train B–E (mean of per-fly trial means)
    ev_data_tr = ddf[(ddf["split"] == "train") & (ddf["window"] == "ev") & (ddf["trial"].isin(EVAL_TRIALS))]
    data_fly = ev_data_tr.groupby("fly")[["gain_slope", "delay_s", "corr_w"]].mean()
    d_eval = {k: float(data_fly[k].mean()) for k in ("gain_slope", "delay_s", "corr_w")}
    krows = []
    grid = [(d, a, b) for d in D_GRID for (a, b) in FILTERS]
    for kp in grid:
        recs = []
        for fl in trn:
            th, R, cat = apply_oracle_concat(fl, kp, alpha=1.0, use_alpha=False)
            recs.append(fly_trial_table(fl, th, R, cat, kind="oracle_unscaled"))
        odf = pd.concat(recs, ignore_index=True)
        _, omean = eval_means(odf, TRAIN_IDS)
        loss = ((omean["gain_slope"] - d_eval["gain_slope"]) / FIT_SCALE_GS) ** 2 + (
            (omean["delay_s"] - d_eval["delay_s"]) / FIT_SCALE_DELAY) ** 2
        krows.append(dict(d=kp[0], tau_on=kp[1], tau_off=kp[2],
                          oracle_gain_slope=omean["gain_slope"], oracle_corr_w=omean["corr_w"],
                          oracle_delay_s=omean["delay_s"], loss=float(loss) if np.isfinite(loss) else 1e18))
    kdf = pd.DataFrame(krows)
    kdf.to_csv(OUT / "kernel_fit_train.csv", index=False)
    best = min(krows, key=lambda r: (r["loss"], r["d"], r["tau_on"], r["tau_off"]))
    kp = (best["d"], best["tau_on"], best["tau_off"])
    G_KP = kp
    log("fitted kernel", kp, "loss", best["loss"], "oracle gs/delay",
        best["oracle_gain_slope"], best["oracle_delay_s"], "data", d_eval)

    # α on trial A
    alpha_rows = []
    for fl in flies:
        th, R, cat = apply_oracle_concat(fl, kp, alpha=1.0, use_alpha=False)
        odf = fly_trial_table(fl, th, R, cat, kind="oracle_unscaled")
        dcal = ddf[(ddf["fly"] == fl["fly_id"]) & (ddf["window"] == "cal") & (ddf["trial"] == "A")].iloc[0]
        ocal = odf[(odf["window"] == "cal") & (odf["trial"] == "A")].iloc[0]
        a = fit_alpha(dcal["gain_slope"], ocal["gain_slope"], int(dcal["n_turn"]))
        G_ALPHA[fl["fly_id"]] = a
        alpha_rows.append(dict(fly=fl["fly_id"], split=fl["split"],
                               data_gs=float(dcal["gain_slope"]), orc_gs=float(ocal["gain_slope"]),
                               data_delay=float(dcal["delay_s"]), orc_delay=float(ocal["delay_s"]),
                               n_turn=int(dcal["n_turn"]), alpha=a))
        log("alpha", fl["fly_id"], "α", a, "data_gs", dcal["gain_slope"], "orc_gs", ocal["gain_slope"])
    pd.DataFrame(alpha_rows).to_csv(OUT / "alphas.csv", index=False)

    def oracle_eval(split_flies, mode="real", seed=0):
        recs = []
        for fl in split_flies:
            th, R, cat = apply_oracle_concat(fl, kp, G_ALPHA[fl["fly_id"]], mode=mode, seed=seed, use_alpha=True)
            recs.append(fly_trial_table(fl, th, R, cat, kind=f"oracle_{mode}"))
        return pd.concat(recs, ignore_index=True)

    o_tr_df = oracle_eval(trn, "real")
    o_te_df = oracle_eval(tes, "real") if tes else o_tr_df.iloc[0:0]
    o_tr_df.to_csv(OUT / "oracle_train_trials.csv", index=False)
    o_te_df.to_csv(OUT / "oracle_test_trials.csv", index=False)
    ofly_tr, o_tr = eval_means(o_tr_df, TRAIN_IDS)
    ofly_te, o_te = eval_means(o_te_df, TEST_IDS if tes else TRAIN_IDS)
    dfly_tr, d_tr = eval_means(ddf[ddf["split"] == "train"], TRAIN_IDS)
    dfly_te, d_te = eval_means(ddf[ddf["split"] == ("train" if FAKE else "test")],
                               TRAIN_IDS if FAKE else TEST_IDS)
    # In official mode, data_test is held-out; in FAKE, report train as a dry-run stand-in and mark fake.
    ofly_tr.to_csv(OUT / "oracle_train_fly_means.csv")
    ofly_te.to_csv(OUT / "oracle_test_fly_means.csv")
    log("data train", d_tr, "oracle train", o_tr)
    log("data test", d_te, "oracle test", o_te)

    def s1_rows(ofly, dfly):
        rows, n_ok = [], 0
        absds = []
        for fid, o in ofly.iterrows():
            if fid not in dfly.index:
                continue
            drow = dfly.loc[fid]
            dgs = float(o["gain_slope"] - drow["gain_slope"])
            ok = bool(np.isfinite(o["gain_slope"]) and abs(dgs) <= ORACLE_TOL and float(o["corr_w"]) > 0)
            n_ok += int(ok)
            absds.append(abs(dgs))
            rows.append(dict(fly=int(fid), orc_gs=float(o["gain_slope"]), data_gs=float(drow["gain_slope"]),
                             dgs=dgs, orc_corr=float(o["corr_w"]), s1_fly=ok))
        med = float(np.median(absds)) if absds else float("nan")
        return rows, n_ok, med

    target_ofly, target_dfly = (ofly_tr, dfly_tr) if FAKE or not tes else (ofly_te, dfly_te)
    s1_te, n_s1, med_abs = s1_rows(target_ofly, target_dfly)
    s1_tr, n_s1_tr, med_abs_tr = s1_rows(ofly_tr, dfly_tr)
    o_mean = o_tr["gain_slope"] if FAKE or not tes else o_te["gain_slope"]
    d_mean = d_tr["gain_slope"] if FAKE or not tes else d_te["gain_slope"]
    o_corr = o_tr["corr_w"] if FAKE or not tes else o_te["corr_w"]
    S1_mean = bool(np.isfinite(o_mean) and abs(o_mean - d_mean) <= ORACLE_TOL and o_corr > 0)
    S1_median = bool(np.isfinite(med_abs) and med_abs <= ORACLE_TOL)
    n_needed = 4 if not FAKE else max(1, (len(target_ofly) * 4 + 4) // 5)
    # FAKE may have 5 train flies still; use 4/5 if 5 flies present
    n_flies = len(s1_te)
    n_needed = 4 if n_flies >= 5 else max(1, n_flies)
    S1_maj = n_s1 >= n_needed
    S1 = bool(S1_mean and S1_median and S1_maj)
    san_flies = tes if tes and not FAKE else trn
    shuf = [eval_means(oracle_eval(san_flies, "shuffled", s),
                       [f["fly_id"] for f in san_flies])[1]["gain_slope"] for s in range(N_SHUF)]
    zero = eval_means(oracle_eval(san_flies, "zero"), [f["fly_id"] for f in san_flies])[1]
    neg = eval_means(oracle_eval(san_flies, "negated"), [f["fly_id"] for f in san_flies])[1]
    g0 = lambda x: x if np.isfinite(x) else 0.0
    S2 = bool(abs(float(np.mean(shuf))) < NULL_ABS_MAX and all(g < 0.5 * o_mean for g in shuf))
    S3 = bool(abs(g0(zero["gain_slope"])) < NULL_ABS_MAX)
    S4 = bool(np.isfinite(neg["gain_slope"]) and neg["gain_slope"] < 0)
    sanity = dict(
        S1=S1, S1_mean=S1_mean, S1_median=S1_median, S1_majority=S1_maj,
        n_s1_ok=n_s1, median_abs_dgs=med_abs, S1_train_flies=s1_tr, S1_test_flies=s1_te,
        S1_train_n_ok=n_s1_tr, S1_train_median=med_abs_tr,
        S2_shuffled_fails=S2, S3_stationary_fails=S3, S4_negated_negative=S4,
        oracle_test=dict(o_te if tes and not FAKE else o_tr), oracle_train=dict(o_tr),
        data_test=dict(d_te if tes and not FAKE else d_tr),
        shuffled_seed_gain_slopes=shuf, zero_test=zero, negated_test=neg,
        valid=bool(S1 and S2 and S3 and S4),
    )
    log("SANITY", {k: sanity[k] for k in ("S1", "S1_mean", "S1_median", "S1_majority",
                                          "S2_shuffled_fails", "S3_stationary_fails",
                                          "S4_negated_negative", "valid")})

    ctx = get_context("fork")
    with ctx.Pool(max(1, N_WORKERS)) as pool:
        jobs = [(a, s) for a in SELECT_ARMS for s in range(SEEDED.get(a, 1))]
        cal = dict(pool.map(_calib_job, jobs))
        log("calibrated", len(cal))
        train_jobs = []
        for (a, s), cs in cal.items():
            cfgs = [dict(k=cs[c]["k"], pol=p, c=c) for p in POL_GRID for c in C_GRID]
            train_jobs.append((a, s, cfgs, "train", kp))
        train_mapped = dict(pool.map(_eval_job, train_jobs))
        log("train evals done")
        chosen = {}
        for a in SELECT_ARMS:
            seeds = list(range(SEEDED.get(a, 1)))
            grid_rows = []
            for p in POL_GRID:
                for c in C_GRID:
                    j = POL_GRID.index(p) * len(C_GRID) + C_GRID.index(c)
                    tdfs = [train_mapped[(a, s, "train")][j] for s in seeds]
                    # mean over seeds then fly-means of B–E
                    gs_list, cw_list, dl_list = [], [], []
                    for tdf in tdfs:
                        _, m = eval_means(tdf, TRAIN_IDS)
                        gs_list.append(m["gain_slope"]); cw_list.append(m["corr_w"]); dl_list.append(m["delay_s"])
                    grid_rows.append(dict(arm=a, pol=p, c=c, k=[cal[(a, s)][c]["k"] for s in seeds],
                                          syn_ok=all(cal[(a, s)][c]["syn_ok"] for s in seeds),
                                          cal_ok=all(cal[(a, s)][c]["cal_ok"] for s in seeds),
                                          gain_slope=float(np.nanmean(gs_list)),
                                          corr_w=float(np.nanmean(cw_list)),
                                          delay_s=float(np.nanmean(dl_list))))
            pd.DataFrame(grid_rows).to_csv(OUT / f"train_grid_{a}.csv", index=False)
            ch = select(grid_rows, d_tr["gain_slope"], d_tr["delay_s"])
            chosen[a] = ch
            log("chosen", a, {k: ch[k] for k in ("pol", "c", "syn_ok", "gain_slope", "corr_w", "delay_s")})
        chem = chosen["CHEMFLY"]
        # official eval split: test if present, else train (FAKE)
        ev_split = "test" if tes and not FAKE else "train"
        ev_jobs = []
        for a in SELECT_ARMS:
            ch = chosen[a]
            for i, s in enumerate(range(SEEDED.get(a, 1))):
                ev_jobs.append((a, s, [dict(k=ch["k"][i], pol=ch["pol"], c=ch["c"])], ev_split, kp))
        for a in ABLATION_ARMS:
            ev_jobs.append((a, 0, [dict(k=chem["k"][0], pol=chem["pol"], c=chem["c"])], ev_split, kp))
        ev_mapped = dict(pool.map(_eval_job, ev_jobs))
        log("eval split done", ev_split)

    # also keep train CHEMFLY chosen for reporting
    data_ch_split = tes if tes and not FAKE else trn
    data_ch = change_scores(ddf[ddf["fly"].isin([f["fly_id"] for f in data_ch_split])])
    data_ch.to_csv(OUT / "data_change_scores.csv", index=False)

    def arm_trial_df(a):
        seeds = list(range(SEEDED.get(a, 1))) if a in SELECT_ARMS else [0]
        parts = []
        for i, s in enumerate(seeds):
            parts.append(ev_mapped[(a, s, ev_split)][0])
        tdf = pd.concat(parts, ignore_index=True)
        # average seeded arms over seed at the trial/window level before change scores
        if len(seeds) > 1:
            keys = ["fly", "subject", "split", "trial", "window"]
            num = ["gain_slope", "corr_w", "delay_s", "R_mean", "drift_still", "n_turn", "n_still", "n_mask"]
            tdf = tdf.groupby(keys, as_index=False)[num].mean()
            tdf["arm"] = a
        return tdf

    arms_out = {}
    change_tabs = {}
    for a in SELECT_ARMS + ABLATION_ARMS:
        tdf = arm_trial_df(a)
        tdf.to_csv(OUT / f"eval_trials_{a}.csv", index=False)
        flym, meanm = eval_means(tdf, [f["fly_id"] for f in data_ch_split])
        ch = change_scores(tdf)
        ch.to_csv(OUT / f"change_{a}.csv", index=False)
        change_tabs[a] = ch
        arms_out[a] = dict(mean=meanm, fly_means=flym.reset_index().to_dict(orient="records"),
                           change=ch.to_dict(orient="records"))
        log(a, "eval gs", meanm["gain_slope"], "corr", meanm["corr_w"])

    def endpoint(metric):
        dch = data_ch.set_index("fly")
        chem = change_tabs["CHEMFLY"].set_index("fly")
        elig_col = {"dgs": "eligible_dgs", "ddrift": "eligible_ddrift", "dR": "eligible_dR"}[metric]
        flies = []
        e_chem = []
        for fid in dch.index:
            if not bool(dch.loc[fid, elig_col]):
                continue
            if fid not in chem.index or not bool(chem.loc[fid, elig_col]):
                continue
            if not np.isfinite(dch.loc[fid, metric]) or not np.isfinite(chem.loc[fid, metric]):
                continue
            flies.append(int(fid))
            e_chem.append(abs(float(chem.loc[fid, metric]) - float(dch.loc[fid, metric])))
        comps = {}
        success_beats = True
        for a in REQUIRED_BEATS:
            ctrl = change_tabs[a].set_index("fly")
            e_ctrl = []
            used = []
            for i, fid in enumerate(flies):
                if fid not in ctrl.index or not bool(ctrl.loc[fid, elig_col]) or not np.isfinite(ctrl.loc[fid, metric]):
                    continue
                used.append(fid)
                e_ctrl.append(abs(float(ctrl.loc[fid, metric]) - float(dch.loc[fid, metric])))
            # align chem errors to used flies
            e_c = [e_chem[flies.index(fid)] for fid in used]
            comps[a] = beats(e_ctrl, e_c, used)
            success_beats = success_beats and comps[a]["beats"]
        p_success = bool(sanity["valid"] and success_beats and (comps[REQUIRED_BEATS[0]]["n"] >= 4))
        return comps, p_success

    p1c, p1s = endpoint("dgs")
    p2c, p2s = endpoint("ddrift")
    p3c, p3s = endpoint("dR")
    overall = bool(p1s and p2s and p3s)

    summary = dict(
        prereg_sha=prereg_hash, freeze=rec, kernel=dict(best),
        alphas={str(k): float(v) for k, v in G_ALPHA.items()},
        data_train=d_tr, data_test=d_te, sanity=sanity, chosen=chosen, arms=arms_out,
        p1_comparisons=p1c, p1_success=p1s,
        p2_comparisons=p2c, p2_success=p2s,
        p3_comparisons=p3c, p3_success=p3s,
        overall_success=overall,
        speed_ref=G_SPEED_REF, da_const=G_DA_CONST,
        wall_s=time.time() - t0, fake=FAKE,
        train_ids=list(TRAIN_IDS), test_ids=list(TEST_IDS) if tes and not FAKE else [],
    )
    # fill fields write_results expects
    sanity["oracle_test"] = dict(sanity["oracle_test"])
    summary["plain_summary"] = plain_summary(summary)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    res_path = OUT / "RESULTS.md"
    write_results(res_path, summary)
    # official RESULTS.md lives next to the prereg when this is not a fake run
    if not FAKE:
        write_results(HERE / "RESULTS.md", summary)
    log("P1", p1s, "P2", p2s, "P3", p3s, "overall", overall, "valid", sanity["valid"],
        "wall_s", summary["wall_s"])
    log("plain:", summary["plain_summary"])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise

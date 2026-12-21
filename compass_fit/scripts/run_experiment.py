#!/usr/bin/env python3
"""Train-grid then one-shot held-out eval. See ../PREREG.md (must be frozen first)."""
from __future__ import annotations
import os, sys, json, math, time, hashlib, re, pickle
from pathlib import Path
from collections import defaultdict

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
FB = Path(os.environ.get("FLYBRAIN_ROOT", "/workspace/flybrain"))
DATA = HERE / "data"
OUT = Path(os.environ.get("COMPASS_FIT_OUT", str(HERE / "out")))
TE_PKL = DATA / "turner_evans_2017" / "PEN1data.pkl"
# 000289 traces: bundled copy preferred, else the original activity_validation extract
_bundled_d289 = DATA / "d289"
_av_d289 = Path(os.environ.get("ACTIVITY_VALIDATION", str(FB / "activity_validation"))) / "data"
D289_DIR = _bundled_d289 if (_bundled_d289 / "sessions_meta.json").exists() or any(_bundled_d289.glob("sub-*.npz")) else _av_d289
VAL = D289_DIR.parent if D289_DIR.name == "data" else HERE
PREREG = HERE / "PREREG.md"
FREEZE = HERE / "PREREG.freeze"


def deg(N, pre, post, w, rng):
    """Degree-preserving rewire (same as flybrain_reservoir.deg)."""
    post = rng.permutation(post)
    for _ in range(200):
        key = pre.astype(np.int64) * N + post
        _, first = np.unique(key, return_index=True)
        bad = np.ones(len(key), bool); bad[first] = False; bad |= pre == post
        if not bad.any():
            break
        b = np.where(bad)[0]; others = rng.integers(0, len(post), len(b))
        post[b], post[others] = post[others].copy(), post[b].copy()
    key = pre.astype(np.int64) * N + post
    _, keep = np.unique(key, return_index=True); keep = keep[pre[keep] != post[keep]]
    return pre[keep], post[keep], w[keep], len(pre) - len(keep)


def er(N, E, w, rng):
    """Erdős–Rényi rewire (same as flybrain_reservoir.er)."""
    keys = set()
    while len(keys) < E:
        k = rng.integers(0, N * N, size=2 * (E - len(keys)))
        k = k[(k // N) != (k % N)]
        for x in k:
            keys.add(int(x))
            if len(keys) == E:
                break
    k = np.array(list(keys)); return k // N, k % N, rng.permutation(w)

RHO = 0.95
SEEDS = list(range(8))
RNG_ROOT = 20261112
TRIM_S = 3.0
ALIGN_S = 10.0
ACF_MAX_S = 5.0
TURN_TH = math.pi / 6.0  # 30 deg/s
TURN_MIN_DUR = 0.2
MIN_TURN_FRAMES = 20
DELAY_MAX_S = 1.0
TAU_GRID = (0.05, 0.15, 0.30, 0.60)
GABS_GRID = (0.5, 1.0, 2.0, 4.0)
P_GRID = (+1, -1)
G_CUE = 0.5
A_MAP = {1: 0.0, 2: 1.0 / 3.0, 3: 1.0}
HALF_LIFE = {"GCaMP6f": 0.400, "jRGECO1a": 0.500, "GCaMP7f": 0.520}
ARMS = ["REAL_SIGNED", "REAL_UNSIGNED", "DEG", "ER", "RANDSIGN"]
SEXES = ["male", "female"]

TE_SPLIT = {
    "PEN1-EB": {
        "train": ["Fly 8", "Fly 9", "Fly 10", "Fly 11", "Fly 12", "Fly 7",
                  "Fly 4", "Fly 5", "Fly 6", "Fly 13", "Fly 14", "Fly 15"],
        "test": ["Fly 16", "Fly 17", "Fly 18", "Fly 19", "Fly 3", "Fly 1", "Fly 2"],
    },
    "PEN1-PB": {
        "train": ["Fly 6", "Fly 7", "Fly 8", "Fly 1", "Fly 2", "Fly 3",
                  "Fly 4", "Fly 5", "Fly 13"],
        "test": ["Fly 14", "Fly 9", "Fly 10", "Fly 11", "Fly 12"],
    },
}
D289_TRAIN = ["1", "2", "3"]
D289_TEST = ["5", "6"]


# ---------------------------------------------------------------------------
# utilities
# ---------------------------------------------------------------------------

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_freeze():
    if not FREEZE.exists():
        raise SystemExit("PREREG.freeze missing; refuse to run metrics/fit before freeze.")
    rec = FREEZE.read_text().strip()
    h = sha256_file(PREREG)
    if h not in rec:
        raise SystemExit(f"PREREG.md hash {h} does not match PREREG.freeze:\n{rec}")
    return rec


def tau_ca(indicator: str) -> float:
    return HALF_LIFE[indicator] / math.log(2)


def calcium_filter(x, dt, tau):
    a = 1.0 - math.exp(-dt / tau)
    c = np.zeros_like(x, dtype=np.float64)
    prev = np.zeros(x.shape[1], dtype=np.float64)
    xp = np.maximum(x, 0.0)
    for t in range(len(x)):
        prev = a * xp[t] + (1.0 - a) * prev
        c[t] = prev
    return c


def pva(activity, phi):
    a = np.maximum(activity, 0.0)
    z = (a * np.exp(1j * phi)).sum(axis=1)
    s = a.sum(axis=1) + 1e-12
    return np.angle(z), np.abs(z) / s


def circ_diff(th):
    return np.angle(np.exp(1j * np.diff(th)))


def omega_from_angle(angle, t):
    dth = np.angle(np.exp(1j * np.diff(angle)))
    dt = np.diff(t)
    dt = np.where(dt > 1e-6, dt, np.nan)
    om = dth / dt
    # sample ω at the later frame
    out = np.full_like(angle, np.nan, dtype=float)
    out[1:] = om
    return out


def acf_tau(series, dt, max_s=ACF_MAX_S):
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return dict(tau_s=float("nan"), censored=True)
    max_lag = int(round(max_s / dt))
    mu = x.mean()
    var = x.var()
    if var < 1e-16:
        return dict(tau_s=float("nan"), censored=True)
    xc = x - mu
    acf = np.empty(max_lag + 1)
    acf[0] = 1.0
    n = len(xc)
    for lag in range(1, max_lag + 1):
        if n - lag < 5:
            acf[lag] = np.nan
            continue
        acf[lag] = np.dot(xc[: n - lag], xc[lag:]) / ((n - lag) * var)
    target = 1.0 / math.e
    for i in range(1, max_lag + 1):
        if not np.isfinite(acf[i]):
            break
        if acf[i] <= target:
            a0, a1 = acf[i - 1], acf[i]
            frac = 0.0 if a1 == a0 else (a0 - target) / (a0 - a1)
            return dict(tau_s=((i - 1) + float(np.clip(frac, 0, 1))) * dt, censored=False)
    return dict(tau_s=float(max_lag * dt), censored=True)


def channel_map(colors):
    def driver(s):
        s = s.lower()
        if "37f06" in s or "8135" in s:
            return "PEN"
        if "60d05" in s:
            return "EPG"
        return "UNK"

    def indicator(s):
        s = s.lower()
        if s.startswith("6f") or "gcamp6f" in s:
            return "GCaMP6f"
        if "jrgc" in s or "jrgeco" in s:
            return "jRGECO1a"
        return "UNK"

    c0, c1 = colors[0], colors[1]
    green_pop, red_pop = driver(c0), driver(c1)
    green_ind, red_ind = indicator(c0), indicator(c1)
    if green_pop == "EPG":
        epg_ch, epg_ind = "Green", green_ind
    elif red_pop == "EPG":
        epg_ch, epg_ind = "Red", red_ind
    else:
        epg_ch, epg_ind = "Green", green_ind
    if green_pop == "PEN":
        pen_ch, pen_ind = "Green", green_ind
    elif red_pop == "PEN":
        pen_ch, pen_ind = "Red", red_ind
    else:
        pen_ch, pen_ind = "Red", red_ind
    return dict(green_pop=green_pop, red_pop=red_pop, epg_channel=epg_ch,
                pen_channel=pen_ch, epg_indicator=epg_ind, pen_indicator=pen_ind,
                colors=list(colors))


def roi_cols(df, color):
    return [c for c in df.columns if c.startswith("roi ") and c.endswith(" " + color)]


def clean_trial_df(df):
    df = df.copy()
    t = df["t"].to_numpy()
    keep = np.ones(len(df), dtype=bool)
    # drop t<=0 padding
    keep &= t > 0
    df = df.loc[keep].sort_values("t")
    t = df["t"].to_numpy()
    if len(df) >= 2:
        inc = np.concatenate([[True], np.diff(t) > 1e-9])
        df = df.loc[inc]
    return df.reset_index(drop=True)


def pb_half_align(f_left, f_right, n_align):
    """Choose reverse + offset of the right half so halves agree in the alignment window."""
    nL, nR = f_left.shape[1], f_right.shape[1]
    phiL = 2 * np.pi * np.arange(nL) / nL
    best = None
    for rev in (False, True):
        order = np.arange(nR)[::-1] if rev else np.arange(nR)
        for koff in range(nR):
            phiR = 2 * np.pi * ((np.arange(nR) + koff) % nR) / nR
            thL, _ = pva(f_left[:n_align], phiL)
            thR, _ = pva(f_right[:n_align][:, order], phiR)
            R = np.abs(np.mean(np.exp(1j * (thR - thL))))
            if best is None or R > best[0]:
                best = (R, rev, koff, order, phiR)
    R, rev, koff, order, phiR = best
    return dict(resultant=float(R), reverse=bool(rev), koff=int(koff),
                order=order, phi_left=phiL, phi_right=phiR)


# ---------------------------------------------------------------------------
# load TE trials
# ---------------------------------------------------------------------------

def load_te_trials():
    with open(TE_PKL, "rb") as f:
        obj = pickle.load(f)
    trials = []
    for region, flies in obj.items():
        for fly, rec in flies.items():
            cmap = channel_map(rec["colors"])
            split = "train" if fly in TE_SPLIT[region]["train"] else (
                "test" if fly in TE_SPLIT[region]["test"] else "unused")
            if split == "unused":
                continue
            for cond, tdict in rec.items():
                if cond in ("date", "age", "colors"):
                    continue
                for tname, df in tdict.items():
                    dfc = clean_trial_df(df)
                    if len(dfc) < 100:
                        continue
                    t = dfc["t"].to_numpy(float)
                    ang = dfc["angle"].to_numpy(float)
                    epg = dfc[roi_cols(dfc, cmap["epg_channel"])].to_numpy(float)
                    pen = dfc[roi_cols(dfc, cmap["pen_channel"])].to_numpy(float)
                    dt = float(np.median(np.diff(t)))
                    trials.append(dict(
                        region=region, fly=fly, cond=cond, trial=tname,
                        date=rec.get("date"), split=split, cmap=cmap,
                        t=t, angle=ang, epg=epg, pen=pen, dt=dt,
                    ))
    return trials


def fly_alignment(trials_for_fly):
    """Use first Dark trial's first ALIGN_S seconds after TRIM? Prereg: first 10s of first Dark trial.
    Alignment window is excluded from metrics; trim 3s still applies to metrics but alignment uses raw first 10s
    of first Dark trial (including those 3s, as 'first 10 s of the first Dark trial').
    """
    darks = [tr for tr in trials_for_fly if tr["cond"] == "Dark"]
    # sort by trial name number
    def tnum(s):
        m = re.search(r"(\d+)", s)
        return int(m.group(1)) if m else 0
    darks = sorted(darks, key=lambda tr: tnum(tr["trial"]))
    chosen = None
    for tr in darks:
        if tr["t"][-1] - tr["t"][0] >= ALIGN_S + 0.5:
            chosen = tr
            break
    if chosen is None and darks:
        chosen = darks[0]
    if chosen is None:
        return dict(psi=0.0, pb=None, key=None, n=0, resultant=np.nan)
    t = chosen["t"]
    t0 = t[0]
    m = (t >= t0) & (t < t0 + ALIGN_S)
    epg = chosen["epg"][m]
    ang = chosen["angle"][m]
    if chosen["region"] == "PEN1-EB":
        n = epg.shape[1]
        phi = 2 * np.pi * np.arange(n) / n
        th, _ = pva(epg, phi)
        pb = None
    else:
        n = epg.shape[1]
        mid = n // 2
        pb = pb_half_align(epg[:, :mid], epg[:, mid:], n_align=len(epg))
        thL, _ = pva(epg[:, :mid], pb["phi_left"])
        thR, _ = pva(epg[:, mid:][:, pb["order"]], pb["phi_right"])
        th = np.angle(np.exp(1j * thL) + np.exp(1j * thR))
    # ψ aligns PVA to ball: θ_ball ≈ θ_pva + ψ
    psi = float(np.angle(np.mean(np.exp(1j * (ang - th))))) if len(th) else 0.0
    R = float(np.abs(np.mean(np.exp(1j * (ang - (th + psi)))))) if len(th) else float("nan")
    return dict(psi=psi, pb=pb, key=(chosen["region"], chosen["fly"], chosen["trial"]),
                n=int(m.sum()), resultant=R)


def decode_te_trial(tr, align):
    t, epg, ang = tr["t"], tr["epg"], tr["angle"]
    t0 = t[0]
    # exclusion mask: first TRIM_S, and alignment window if this is the alignment trial
    excl = t < (t0 + TRIM_S)
    if align["key"] and align["key"][0] == tr["region"] and align["key"][1] == tr["fly"] and align["key"][2] == tr["trial"]:
        excl |= t < (t0 + ALIGN_S)
    if tr["region"] == "PEN1-EB":
        n = epg.shape[1]
        phi = 2 * np.pi * np.arange(n) / n
        th, R = pva(epg, phi)
    else:
        pb = align["pb"]
        mid = epg.shape[1] // 2
        if pb is None:
            n = epg.shape[1]
            phi = 2 * np.pi * np.arange(n) / n
            th, R = pva(epg, phi)
        else:
            thL, RL = pva(epg[:, :mid], pb["phi_left"])
            thR, RR = pva(epg[:, mid:][:, pb["order"]], pb["phi_right"])
            th = np.angle(np.exp(1j * thL) + np.exp(1j * thR))
            R = 0.5 * (RL + RR)
    th_al = th + align["psi"]
    om_fly = omega_from_angle(ang, t)
    om_bump = omega_from_angle(th_al, t)
    return dict(t=t, angle=ang, theta=th_al, amp=R, om_fly=om_fly, om_bump=om_bump,
                excl=excl, dt=tr["dt"])


def trial_metrics(dec):
    dt = dec["dt"]
    use = (~dec["excl"]) & np.isfinite(dec["om_fly"]) & np.isfinite(dec["om_bump"])
    turning = use & (np.abs(dec["om_fly"]) > TURN_TH)
    n_turn = int(turning.sum())
    out = dict(n_turn=n_turn, n_use=int(use.sum()),
               rms_w=float("nan"), corr_w=float("nan"), gain=float("nan"),
               delay_s=float("nan"), tau_amp=float("nan"), tau_amp_censored=True)
    if n_turn >= MIN_TURN_FRAMES:
        err = dec["om_bump"][turning] - dec["om_fly"][turning]
        out["rms_w"] = float(np.sqrt(np.mean(err ** 2)))
        a, b = dec["om_bump"][turning], dec["om_fly"][turning]
        if a.std() > 1e-12 and b.std() > 1e-12:
            out["corr_w"] = float(np.corrcoef(a, b)[0, 1])
        mf = np.mean(np.abs(b))
        out["gain"] = float(np.mean(np.abs(a)) / mf) if mf > 1e-12 else float("nan")
        # delay: lag of ω_fly relative to ω_bump? Positive λ : bump trails fly
        # corr(ω_bump(t), ω_fly(t-λ))
        max_lag = int(round(DELAY_MAX_S / dt))
        best_l, best_c = 0, -np.inf
        omb, omf, tu = dec["om_bump"], dec["om_fly"], turning
        for lag in range(0, max_lag + 1):
            if lag == 0:
                m = tu
                x, y = omb[m], omf[m]
            else:
                m = tu[lag:] & np.isfinite(omb[lag:]) & np.isfinite(omf[:-lag])
                # turning defined on later frame; fly at t-λ
                if lag >= len(tu):
                    break
                m = np.zeros(len(omb), dtype=bool)
                m[lag:] = (np.abs(omf[:-lag]) > TURN_TH) & (~dec["excl"][lag:]) & np.isfinite(omb[lag:]) & np.isfinite(omf[:-lag])
                x, y = omb[m], omf[np.where(m)[0] - lag]
            if len(x) < MIN_TURN_FRAMES or np.std(x) < 1e-12 or np.std(y) < 1e-12:
                continue
            c = float(np.corrcoef(x, y)[0, 1])
            if c > best_c:
                best_c, best_l = c, lag
        if best_c > -np.inf:
            out["delay_s"] = best_l * dt
            out["delay_corr"] = best_c
    # amplitude ACF on used (non-excluded) samples, concatenating is per-trial here
    amp = dec["amp"][~dec["excl"]]
    at = acf_tau(amp, dt)
    out["tau_amp"] = at["tau_s"]
    out["tau_amp_censored"] = at["censored"]
    return out


# ---------------------------------------------------------------------------
# 000289 data metrics (amplitude only official)
# ---------------------------------------------------------------------------

def load_d289():
    # reuse decoder from activity_validation as closely as possible
    sys.path.insert(0, str(VAL / "scripts"))
    # implement a minimal copy of the locked decoder rather than importing the old runner
    sessions = []
    for p in sorted(D289_DIR.glob("sub-*.npz")):
        z = np.load(p, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        sessions.append(dict(
            path=str(p), subject=str(meta["subject_id"]),
            fluorescence=z["fluorescence"].astype(float),
            t=z["fluor_timestamps"].astype(float),
            cue=z["cue"].astype(float),
            cue_contrast=z["cue_contrast"].astype(int),
            trial_start=z["trial_start"].astype(float),
            trial_stop=z["trial_stop"].astype(float),
            roi_centroids=z["roi_centroids"].astype(float),
            dt=0.1,
            meta=meta,
        ))
    return sessions


def decode_d289(ses):
    """Locked activity_validation §3.1–3.2 decoder (PB halves, align on first high-contrast 30s)."""
    F = ses["fluorescence"]
    cents = ses["roi_centroids"]
    # order by first principal coordinate of centroids
    c = cents - cents.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    coord = c @ vt[0]
    order = np.argsort(coord)
    # if already sorted or reversed, keep or reverse — prereg: if given order matches sort or reverse, keep it; else reorder
    given = np.arange(len(order))
    if np.array_equal(order, given) or np.array_equal(order, given[::-1]):
        pass  # keep given
        ord_use = given
    else:
        ord_use = order
    F = F[:, ord_use]
    coord = coord[ord_use]
    mid = np.median(coord)
    left = coord <= mid
    # "first half" = first in anatomical chain. After ordering by coord, left/right split at median.
    # Follow previous script if needed; here: low coord = first half.
    first = coord <= mid
    second = ~first
    # alignment window: first 30s of first high-contrast trial
    starts, stops, contrasts = ses["trial_start"], ses["trial_stop"], ses["cue_contrast"]
    t = ses["t"]
    hc = np.where(contrasts == 3)[0]
    if len(hc) == 0:
        hc = [0]
    i0 = hc[0]
    align = (t >= starts[i0]) & (t < starts[i0] + 30.0)
    f1, f2 = F[:, first], F[:, second]
    n1, n2 = f1.shape[1], f2.shape[1]
    align_idx = np.where(align)[0]
    if len(align_idx) < 5:
        align_idx = np.arange(min(300, len(t)))
    pb = pb_half_align(f1[align_idx], f2[align_idx], n_align=len(align_idx))
    th1, R1 = pva(f1, pb["phi_left"])
    th2, R2 = pva(f2[:, pb["order"]], pb["phi_right"])
    th = np.angle(np.exp(1j * th1) + np.exp(1j * th2))
    R = 0.5 * (R1 + R2)
    # per-trial zero-contrast segments, drop alignment window and first 3s of each trial
    excl_align = align.copy()
    segments_amp = []
    for st, en, c in zip(starts, stops, contrasts):
        if int(c) != 1:
            continue
        m = (t >= st + TRIM_S) & (t < en) & (~excl_align)
        if m.sum() >= 10:
            segments_amp.append(R[m])
    # pool ACF across zero-contrast segments in the session
    if segments_amp:
        allv = np.concatenate(segments_amp)
        # reconstruct a single series is wrong for ACF across gaps; use the official within-segment pair recipe
        tau = acf_tau_segments(segments_amp, ses["dt"])
    else:
        tau = dict(tau_s=float("nan"), censored=True)
    return dict(theta=th, amp=R, tau_amp=tau["tau_s"], tau_amp_censored=tau["censored"],
                pb_resultant=pb["resultant"], t=t, cue=ses["cue"], contrasts=contrasts,
                trial_start=starts, trial_stop=stops, excl_align=excl_align)


def acf_tau_segments(segments, dt, max_s=ACF_MAX_S):
    max_lag = int(round(max_s / dt))
    allv = np.concatenate(segments)
    mu = float(np.mean(allv))
    var = float(np.var(allv))
    if var < 1e-16:
        return dict(tau_s=float("nan"), censored=True)
    num = np.zeros(max_lag + 1)
    den = np.zeros(max_lag + 1)
    for seg in segments:
        x = np.asarray(seg, dtype=float) - mu
        n = len(x)
        for lag in range(0, min(max_lag, n - 1) + 1):
            num[lag] += np.dot(x[: n - lag], x[lag:])
            den[lag] += (n - lag)
    acf = num / np.maximum(den * var, 1e-16)
    acf[0] = 1.0
    target = 1.0 / math.e
    for i in range(1, max_lag + 1):
        if acf[i] <= target:
            a0, a1 = acf[i - 1], acf[i]
            frac = 0.0 if a1 == a0 else (a0 - target) / (a0 - a1)
            return dict(tau_s=((i - 1) + float(np.clip(frac, 0, 1))) * dt, censored=False)
    return dict(tau_s=float(max_lag * dt), censored=True)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

def load_core(sex):
    z = np.load(DATA / f"{sex}_compass_prob.npz", allow_pickle=True)
    return dict(
        W_signed=z["W_signed"].astype(np.float64),
        W_unsigned=z["W_unsigned"].astype(np.float64),
        pre=z["pre"].astype(int), post=z["post"].astype(int),
        w_signed=z["w_signed"].astype(np.float64),
        count=z["count"].astype(np.float64),
        phi=z["phi"].astype(np.float64),
        epg=z["epg_mask"].astype(bool),
        pen_left=z["pen_left"].astype(bool),
        pen_right=z["pen_right"].astype(bool),
        expected_sign=z["expected_sign"].astype(np.float64),
        types=z["types"],
        meta=json.loads(str(z["meta"])),
    )


def scale_rho(W, rho=RHO):
    # W already scaled in export for REAL arms; controls rebuilt then scaled
    from numpy.linalg import eigvals
    # use power iteration for speed
    x = np.ones(W.shape[0])
    r = 1.0
    for _ in range(40):
        y = W @ x
        r = np.linalg.norm(y, 2) / (np.linalg.norm(x, 2) + 1e-12)
        x = y / (np.linalg.norm(y) + 1e-12)
    # better: scipy eigs on sparse
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigs
    try:
        r = abs(eigs(sp.csr_matrix(W), k=1, which="LM", return_eigenvectors=False, maxiter=8000, tol=1e-6)[0])
    except Exception:
        pass
    r = float(r) if np.isfinite(r) and r > 1e-12 else 1.0
    return W * (rho / r)


def build_arm(core, arm, seed):
    N = core["W_signed"].shape[0]
    rng = np.random.default_rng(RNG_ROOT + seed)
    if arm == "REAL_SIGNED":
        W = core["W_signed"].copy()  # already radius-scaled
    elif arm == "REAL_UNSIGNED":
        W = core["W_unsigned"].copy()
    elif arm == "DEG":
        pre, post, w, _ = deg(N, core["pre"].copy(), core["post"].copy(),
                                 core["w_signed"].copy(), rng)
        W, _unused = None, None
        import scipy.sparse as spa
        from scipy.sparse.linalg import eigs
        M = spa.csr_matrix((w, (post, pre)), shape=(N, N))
        r = abs(eigs(M, k=1, which="LM", return_eigenvectors=False, maxiter=8000, tol=1e-6)[0])
        W = (M * (RHO / (float(r) if r > 1e-12 else 1.0))).toarray()
    elif arm == "ER":
        pre, post, w = er(N, len(core["pre"]), core["w_signed"].copy(), rng)
        import scipy.sparse as spa
        from scipy.sparse.linalg import eigs
        M = spa.csr_matrix((w, (post, pre)), shape=(N, N))
        r = abs(eigs(M, k=1, which="LM", return_eigenvectors=False, maxiter=8000, tol=1e-6)[0])
        W = (M * (RHO / (float(r) if r > 1e-12 else 1.0))).toarray()
    elif arm == "RANDSIGN":
        p_inh = float((core["expected_sign"] < 0).mean())
        signs = np.where(rng.random(N) < p_inh, -1.0, 1.0)
        w = core["count"] * signs[core["pre"]]
        import scipy.sparse as spa
        from scipy.sparse.linalg import eigs
        M = spa.csr_matrix((w, (core["post"], core["pre"])), shape=(N, N))
        r = abs(eigs(M, k=1, which="LM", return_eigenvectors=False, maxiter=8000, tol=1e-6)[0])
        W = (M * (RHO / (float(r) if r > 1e-12 else 1.0))).toarray()
    else:
        raise ValueError(arm)
    b = rng.uniform(-0.1, 0.1, N)
    return W, b


def simulate(W, b, core, omega, dt, tau_n, g_w, pol, tau_ca_s, cue=None, cue_amp=None):
    N = W.shape[0]
    T = len(omega)
    alpha = 1.0 - math.exp(-dt / tau_n)
    # inputs
    u0 = g_w * np.maximum(pol * omega, 0.0)
    u1 = g_w * np.maximum(-pol * omega, 0.0)
    u0 = np.nan_to_num(u0, nan=0.0)
    u1 = np.nan_to_num(u1, nan=0.0)
    # Win columns
    win_u = np.zeros((N, 2))
    win_u[core["pen_left"], 0] = 1.0
    win_u[core["pen_right"], 1] = 1.0
    cue_term = np.zeros((T, N))
    if cue is not None:
        A = 1.0 if cue_amp is None else np.asarray(cue_amp)
        if np.ndim(A) == 0:
            A = np.full(T, float(A))
        uc0 = A * np.cos(cue) * G_CUE
        uc1 = A * np.sin(cue) * G_CUE
        phi = core["phi"].copy()
        phi = np.where(np.isfinite(phi), phi, 0.0)
        # EPG ring
        we0 = np.where(core["epg"], np.cos(phi), 0.0)
        we1 = np.where(core["epg"], np.sin(phi), 0.0)
        cue_term = uc0[:, None] * we0[None, :] + uc1[:, None] * we1[None, :]
    x = np.zeros(N)
    X = np.empty((T, N))
    for t in range(T):
        inp = win_u[:, 0] * u0[t] + win_u[:, 1] * u1[t] + cue_term[t] + b
        x = (1.0 - alpha) * x + alpha * np.tanh(W @ x + inp)
        X[t] = x
    # ω at frame 0 is nan; treat as 0 already via nan_to_num
    C = calcium_filter(X, dt, tau_ca_s)
    epg_idx = np.where(core["epg"] & np.isfinite(core["phi"]))[0]
    th, R = pva(C[:, epg_idx], core["phi"][epg_idx])
    return th, R


def model_metrics_for_trial(tr, align, W, b, core, tau_n, g_w, pol):
    dec_data = decode_te_trial(tr, align)
    # use EPG indicator kernel
    ind = tr["cmap"]["epg_indicator"]
    if ind not in HALF_LIFE:
        ind = "GCaMP6f"
    th, R = simulate(W, b, core, dec_data["om_fly"], tr["dt"], tau_n, g_w, pol, tau_ca(ind))
    # constant offset between model PVA and ball is irrelevant for ω; still set ψ_model=0
    om_bump = omega_from_angle(th, tr["t"])
    dec_m = dict(t=tr["t"], angle=tr["angle"], theta=th, amp=R,
                 om_fly=dec_data["om_fly"], om_bump=om_bump,
                 excl=dec_data["excl"], dt=tr["dt"])
    return trial_metrics(dec_m)


def fly_mean(rows, keys=("rms_w", "delay_s", "tau_amp", "corr_w", "gain")):
    out = {}
    for k in keys:
        vs = [r[k] for r in rows if r.get(k) is not None and np.isfinite(r.get(k, np.nan))]
        out[k] = float(np.mean(vs)) if vs else float("nan")
        out[f"n_{k}"] = len(vs)
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def data_fly_table(te_trials, alignments):
    rows = []
    for tr in te_trials:
        if tr["cond"] != "Dark":
            continue
        key = (tr["region"], tr["fly"])
        met = trial_metrics(decode_te_trial(tr, alignments[key]))
        met.update(region=tr["region"], fly=tr["fly"], trial=tr["trial"],
                   split=tr["split"], dt=tr["dt"], n_frames=len(tr["t"]),
                   epg_indicator=tr["cmap"]["epg_indicator"],
                   align_R=alignments[key]["resultant"])
        rows.append(met)
    return pd.DataFrame(rows)


def sd_or_none(vals):
    vals = np.asarray([v for v in vals if np.isfinite(v)], float)
    if len(vals) < 2:
        return float(vals.std(ddof=1)) if len(vals) == 1 else float("nan")
    return float(vals.std(ddof=1))


def pick_grid(losses):
    # losses: list of dicts with L, tau_n, g_abs, p
    # lowest L; ties: smaller |g_ω|, then smaller τ_n, then p=+1
    def key(d):
        L = d["L"] if np.isfinite(d["L"]) else 1e99
        return (L, abs(d["g_w"]), d["tau_n"], 0 if d["pol"] == 1 else 1)
    return min(losses, key=key)


def bootstrap_E_diff(e_ctrl, e_sig, n=1000, seed=RNG_ROOT):
    """e_* are per-fly absolute errors, same fly order."""
    e_ctrl = np.asarray(e_ctrl, float)
    e_sig = np.asarray(e_sig, float)
    m = np.isfinite(e_ctrl) & np.isfinite(e_sig)
    e_ctrl, e_sig = e_ctrl[m], e_sig[m]
    if len(e_ctrl) == 0:
        return dict(diff=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    rng = np.random.default_rng(seed)
    diffs = []
    n_f = len(e_ctrl)
    for _ in range(n):
        ix = rng.integers(0, n_f, n_f)
        diffs.append(e_ctrl[ix].mean() - e_sig[ix].mean())
    diffs = np.sort(diffs)
    lo = diffs[int(0.025 * n)]
    hi = diffs[min(int(0.975 * n), n - 1)]
    return dict(diff=float(e_ctrl.mean() - e_sig.mean()), lo=float(lo), hi=float(hi), n=int(n_f))


def main():
    t_start = time.time()
    OUT.mkdir(exist_ok=True)
    freeze = require_freeze()
    logf = open(OUT / "run.log", "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()

    log("freeze", freeze)
    log("loading TE")
    te = load_te_trials()
    log("n trials loaded", len(te), "dark", sum(tr["cond"] == "Dark" for tr in te))
    # alignments per fly
    alignments = {}
    for region, flies in TE_SPLIT.items():
        for split in ("train", "test"):
            for fly in flies[split]:
                sub = [tr for tr in te if tr["region"] == region and tr["fly"] == fly]
                alignments[(region, fly)] = fly_alignment(sub)
    data_df = data_fly_table(te, alignments)
    data_df.to_csv(OUT / "te_data_trial_metrics.csv", index=False)
    # fly-level data means
    fly_rows = []
    for (region, fly), g in data_df.groupby(["region", "fly"]):
        split = g["split"].iloc[0]
        fm = fly_mean(g.to_dict("records"))
        fm.update(region=region, fly=fly, split=split, align_R=float(g["align_R"].iloc[0]))
        fly_rows.append(fm)
    fly_df = pd.DataFrame(fly_rows)
    fly_df.to_csv(OUT / "te_data_fly_metrics.csv", index=False)
    log("TE data fly metrics:\n", fly_df.to_string(index=False))

    # 000289
    log("loading 000289")
    d289 = load_d289()
    d289_rows = []
    d289_dec = {}
    for ses in d289:
        dec = decode_d289(ses)
        d289_dec[ses["subject"]] = (ses, dec)
        d289_rows.append(dict(subject=ses["subject"],
                              split="train" if ses["subject"] in D289_TRAIN else "test",
                              tau_amp=dec["tau_amp"], censored=dec["tau_amp_censored"],
                              pb_resultant=dec["pb_resultant"]))
    d289_df = pd.DataFrame(d289_rows)
    d289_df.to_csv(OUT / "d289_data_metrics.csv", index=False)
    log("000289 data:\n", d289_df.to_string(index=False))

    # train sds (TE Dark flies)
    tr_flies = fly_df[fly_df["split"] == "train"]
    sd = dict(
        rms_w=sd_or_none(tr_flies["rms_w"]),
        tau_amp=sd_or_none(tr_flies["tau_amp"]),
        delay_s=sd_or_none(tr_flies["delay_s"]),
        d289_tau=sd_or_none(d289_df[d289_df["split"] == "train"]["tau_amp"]),
    )
    (OUT / "train_data_sd.json").write_text(json.dumps(sd, indent=2))
    log("train sds", sd)

    cores = {sex: load_core(sex) for sex in SEXES}
    for sex, c in cores.items():
        log(sex, "N", c["W_signed"].shape[0], "PEN L/R", int(c["pen_left"].sum()), int(c["pen_right"].sum()),
            "EPG", int(c["epg"].sum()), "phi nan", int(np.isnan(c["phi"]).sum()))

    # cache data trial lists
    te_dark = [tr for tr in te if tr["cond"] == "Dark"]

    def evaluate_arm_on_trials(sex, arm, seed, tau_n, g_w, pol, trials, also_d289_subjects=None):
        W, b = build_arm(cores[sex], arm, seed)
        per_trial = []
        for tr in trials:
            met = model_metrics_for_trial(tr, alignments[(tr["region"], tr["fly"])],
                                          W, b, cores[sex], tau_n, g_w, pol)
            met.update(region=tr["region"], fly=tr["fly"], trial=tr["trial"], split=tr["split"])
            per_trial.append(met)
        # fly means
        fmeans = []
        by = defaultdict(list)
        for r in per_trial:
            by[(r["region"], r["fly"])].append(r)
        for k, rows in by.items():
            fm = fly_mean(rows)
            fm.update(region=k[0], fly=k[1])
            fmeans.append(fm)
        d289_out = []
        if also_d289_subjects:
            for subj in also_d289_subjects:
                ses, dec = d289_dec[subj]
                # ω = 0; cue input with contrast map; compare τ_amp on zero-contrast
                T = len(ses["t"])
                omega = np.zeros(T)
                # cue amplitude from trial table
                amp = np.zeros(T)
                for st, en, c in zip(ses["trial_start"], ses["trial_stop"], ses["cue_contrast"]):
                    amp[(ses["t"] >= st) & (ses["t"] < en)] = A_MAP.get(int(c), 0.0)
                th, R = simulate(W, b, cores[sex], omega, 0.1, tau_n, 0.0, 1,
                                 tau_ca("GCaMP7f"), cue=ses["cue"], cue_amp=amp)
                # same zero-contrast segments
                segments = []
                t = ses["t"]
                for st, en, c in zip(ses["trial_start"], ses["trial_stop"], ses["cue_contrast"]):
                    if int(c) != 1:
                        continue
                    m = (t >= st + TRIM_S) & (t < en) & (~dec["excl_align"])
                    if m.sum() >= 10:
                        segments.append(R[m])
                tau = acf_tau_segments(segments, 0.1) if segments else dict(tau_s=float("nan"), censored=True)
                d289_out.append(dict(subject=subj, tau_amp=tau["tau_s"], censored=tau["censored"]))
        return per_trial, fmeans, d289_out

    def loss_from_fmeans(fmeans, d289_out, data_fly, data_d289):
        # match flies
        terms = []
        used = {}
        data_map = {(r["region"], r["fly"]): r for r in data_fly}
        for fm in fmeans:
            d = data_map.get((fm["region"], fm["fly"]))
            if not d:
                continue
            acc = 0.0
            nterm = 0
            if np.isfinite(sd["rms_w"]) and sd["rms_w"] > 0 and np.isfinite(fm["rms_w"]) and np.isfinite(d["rms_w"]):
                acc += abs(fm["rms_w"] - d["rms_w"]) / sd["rms_w"]; nterm += 1
            if np.isfinite(sd["tau_amp"]) and sd["tau_amp"] > 0 and np.isfinite(fm["tau_amp"]) and np.isfinite(d["tau_amp"]):
                acc += abs(fm["tau_amp"] - d["tau_amp"]) / sd["tau_amp"]; nterm += 1
            if np.isfinite(sd["delay_s"]) and sd["delay_s"] > 0 and np.isfinite(fm["delay_s"]) and np.isfinite(d["delay_s"]):
                acc += abs(fm["delay_s"] - d["delay_s"]) / sd["delay_s"]; nterm += 1
            # store per-fly for later E
        L = 0.0
        # mean absolute z over flies, then add 000289
        fly_L = []
        for fm in fmeans:
            d = data_map.get((fm["region"], fm["fly"]))
            if not d:
                continue
            parts = []
            if np.isfinite(sd["rms_w"]) and sd["rms_w"] > 0 and np.isfinite(fm["rms_w"]) and np.isfinite(d["rms_w"]):
                parts.append(abs(fm["rms_w"] - d["rms_w"]) / sd["rms_w"])
            if np.isfinite(sd["tau_amp"]) and sd["tau_amp"] > 0 and np.isfinite(fm["tau_amp"]) and np.isfinite(d["tau_amp"]):
                parts.append(abs(fm["tau_amp"] - d["tau_amp"]) / sd["tau_amp"])
            if np.isfinite(sd["delay_s"]) and sd["delay_s"] > 0 and np.isfinite(fm["delay_s"]) and np.isfinite(d["delay_s"]):
                parts.append(abs(fm["delay_s"] - d["delay_s"]) / sd["delay_s"])
            if parts:
                fly_L.append(sum(parts))  # sum of z-terms, as preregged (not mean)
        L = float(np.mean(fly_L)) if fly_L else float("nan")
        if d289_out and np.isfinite(sd["d289_tau"]) and sd["d289_tau"] > 0:
            zs = []
            dmap = {r["subject"]: r for r in data_d289}
            for r in d289_out:
                dd = dmap.get(r["subject"])
                if dd and np.isfinite(r["tau_amp"]) and np.isfinite(dd["tau_amp"]):
                    zs.append(abs(r["tau_amp"] - dd["tau_amp"]) / sd["d289_tau"])
            if zs:
                L = (L if np.isfinite(L) else 0.0) + float(np.mean(zs))
        return L

    train_trials = [tr for tr in te_dark if tr["split"] == "train"]
    test_trials = [tr for tr in te_dark if tr["split"] == "test"]
    train_data = tr_flies.to_dict("records")
    test_data = fly_df[fly_df["split"] == "test"].to_dict("records")
    d289_train_recs = d289_df[d289_df["split"] == "train"].to_dict("records")
    d289_test_recs = d289_df[d289_df["split"] == "test"].to_dict("records")

    # ---------------- train grid, seed 0 ----------------
    chosen = {}
    grid_rows = []
    log("starting train grid, seed 0")
    for sex in SEXES:
        for arm in ARMS:
            losses = []
            for tau_n in TAU_GRID:
                for gabs in GABS_GRID:
                    for pol in P_GRID:
                        g_w = gabs  # magnitude; polarity separate
                        _, fmeans, d289_out = evaluate_arm_on_trials(
                            sex, arm, 0, tau_n, g_w, pol, train_trials,
                            also_d289_subjects=D289_TRAIN)
                        L = loss_from_fmeans(fmeans, d289_out, train_data, d289_train_recs)
                        rec = dict(sex=sex, arm=arm, seed=0, tau_n=tau_n, g_w=g_w, pol=pol, L=L)
                        # store train fly means summary
                        rec["train_rms_w"] = float(np.nanmean([f["rms_w"] for f in fmeans]))
                        rec["train_tau_amp"] = float(np.nanmean([f["tau_amp"] for f in fmeans]))
                        rec["train_delay"] = float(np.nanmean([f["delay_s"] for f in fmeans]))
                        losses.append(rec)
                        grid_rows.append(rec)
                        log(f"GRID {sex} {arm} tau={tau_n} g={g_w} p={pol} L={L:.4f} "
                            f"rms={rec['train_rms_w']:.3f} tauA={rec['train_tau_amp']:.3f} lam={rec['train_delay']:.3f}")
            win = pick_grid(losses)
            chosen[(sex, arm)] = win
            log("CHOSEN", sex, arm, win)
    pd.DataFrame(grid_rows).to_csv(OUT / "train_grid.csv", index=False)
    (OUT / "chosen_params.json").write_text(json.dumps({f"{s}/{a}": v for (s, a), v in chosen.items()}, indent=2))

    # ---------------- held-out eval, seeds 0-7 ----------------
    log("held-out eval")
    test_trial_rows = []
    test_fly_rows = []
    d289_model_rows = []
    for sex in SEXES:
        for arm in ARMS:
            par = chosen[(sex, arm)]
            seed_fly = defaultdict(list)
            for seed in SEEDS:
                _, fmeans, d289_out = evaluate_arm_on_trials(
                    sex, arm, seed, par["tau_n"], par["g_w"], par["pol"],
                    test_trials, also_d289_subjects=D289_TEST)
                for fm in fmeans:
                    fm2 = dict(fm)
                    fm2.update(sex=sex, arm=arm, seed=seed, split="test",
                               tau_n=par["tau_n"], g_w=par["g_w"], pol=par["pol"])
                    test_fly_rows.append(fm2)
                    seed_fly[(fm["region"], fm["fly"])].append(fm)
                for r in d289_out:
                    r2 = dict(r)
                    r2.update(sex=sex, arm=arm, seed=seed,
                              tau_n=par["tau_n"], g_w=par["g_w"], pol=par["pol"])
                    d289_model_rows.append(r2)
                # descriptive g_ω=0 check on seed 0 only
                if seed == 0:
                    _, f0, d0 = evaluate_arm_on_trials(
                        sex, arm, 0, par["tau_n"], 0.0, par["pol"],
                        test_trials, also_d289_subjects=D289_TEST)
                    for fm in f0:
                        fm2 = dict(fm)
                        fm2.update(sex=sex, arm=arm, seed=0, split="test_g0",
                                   tau_n=par["tau_n"], g_w=0.0, pol=par["pol"])
                        test_fly_rows.append(fm2)
                    for r in d0:
                        r2 = dict(r)
                        r2.update(sex=sex, arm=arm, seed=0, g_w=0.0, note="g0")
                        d289_model_rows.append(r2)
    tf = pd.DataFrame(test_fly_rows)
    tf.to_csv(OUT / "test_fly_metrics.csv", index=False)
    pd.DataFrame(d289_model_rows).to_csv(OUT / "d289_model_metrics.csv", index=False)

    # official E on male, seed-mean, official arms (not g0)
    official = tf[(tf["sex"] == "male") & (tf["split"] == "test")]
    data_test_map = {(r["region"], r["fly"]): r for r in test_data}

    def seed_mean_abs_err(arm, key):
        sub = official[official["arm"] == arm]
        # seed-mean per fly, then |m - data|
        errs = []
        fly_ids = []
        for (region, fly), g in sub.groupby(["region", "fly"]):
            d = data_test_map.get((region, fly))
            if not d or not np.isfinite(d.get(key, np.nan)):
                continue
            m = np.nanmean(g[key].to_numpy())
            if np.isfinite(m):
                errs.append(abs(m - d[key]))
                fly_ids.append((region, fly, m, d[key]))
        return np.array(errs, float), fly_ids

    verdict = {}
    for key in ("rms_w", "delay_s", "tau_amp"):
        E = {}
        raw = {}
        for arm in ARMS:
            err, ids = seed_mean_abs_err(arm, key)
            E[arm] = float(err.mean()) if len(err) else float("nan")
            raw[arm] = (err, ids)
        signed = raw["REAL_SIGNED"][0]
        cmp = {}
        win_all = True
        for arm in ARMS:
            if arm == "REAL_SIGNED":
                continue
            # align flies
            ids_s = {f[:2]: i for i, f in enumerate(raw["REAL_SIGNED"][1])}
            ids_c = {f[:2]: i for i, f in enumerate(raw[arm][1])}
            common = sorted(set(ids_s) & set(ids_c))
            e_s = np.array([raw["REAL_SIGNED"][0][ids_s[k]] for k in common]) if common else np.array([])
            # raw[arm][0] is the err array in the same order as ids
            # safer: rebuild from ids
            e_s, e_c = [], []
            smap = {f[:2]: abs(f[2] - f[3]) for f in raw["REAL_SIGNED"][1]}
            cmap = {f[:2]: abs(f[2] - f[3]) for f in raw[arm][1]}
            for k in sorted(set(smap) & set(cmap)):
                e_s.append(smap[k]); e_c.append(cmap[k])
            boot = bootstrap_E_diff(e_c, e_s)
            cmp[arm] = boot
            if not (boot["n"] > 0 and boot["lo"] > 0 and E["REAL_SIGNED"] < E[arm]):
                win_all = False
        verdict[key] = dict(E=E, comparisons=cmp, signed_wins_all_controls=bool(win_all and key == "rms_w"))
    # primary is rms_w
    primary_win = verdict["rms_w"]["signed_wins_all_controls"]
    # order-of-magnitude check
    # seed-mean model rms vs data mean
    data_rms = np.nanmean([r["rms_w"] for r in test_data])
    # model signed mean rms (not error)
    sub = official[official["arm"] == "REAL_SIGNED"]
    model_rms = float(np.nanmean(sub["rms_w"])) if len(sub) else float("nan")
    frozenish = (np.isfinite(model_rms) and np.isfinite(data_rms) and data_rms > 0
                 and (model_rms < 0.1 * data_rms or model_rms > 10 * data_rms))
    official_win = bool(primary_win and not frozenish)
    summary = dict(
        freeze=freeze,
        wall_s=time.time() - t_start,
        train_sd=sd,
        chosen={f"{s}/{a}": v for (s, a), v in chosen.items()},
        primary_endpoint="male held-out TE Dark RMS_ω closeness",
        E=verdict,
        data_test_mean_rms_w=float(data_rms) if np.isfinite(data_rms) else None,
        model_signed_mean_rms_w=model_rms,
        frozenish_or_off_by_10x=bool(frozenish),
        official_real_signed_win=official_win,
        n_test_flies=int(fly_df[fly_df.split == "test"].shape[0]),
        note="Female is a locked robustness check; 000289 is a τ_amp transfer test; g_ω=0 is descriptive.",
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("SUMMARY official_win", official_win, "E_rms", verdict["rms_w"]["E"],
        "frozenish", frozenish, "wall_s", summary["wall_s"])
    write_results(summary, fly_df, d289_df, tf, pd.DataFrame(d289_model_rows), freeze)
    logf.close()
    return summary


def write_results(summary, fly_df, d289_df, tf, d289m, freeze):
    lines = []
    lines.append("# RESULTS: Compass bump update in darkness (P-EN ω drive + NT-probability signs)")
    lines.append("")
    lines.append("One-shot run after freezing `PREREG.md`.")
    lines.append(f"- Freeze: `{freeze}`.")
    lines.append(f"- Wall time: {summary['wall_s']:.1f} s. No parameters were changed after looking at test numbers.")
    lines.append("")
    win = summary["official_real_signed_win"]
    if win:
        v = "The male REAL-signed arm was closer to held-out Turner-Evans Dark update error than unsigned, DEG, ER, and random-sign controls, and was not an order of magnitude off the data. Read the numbers below before treating this as a complete fix."
    else:
        v = "We cannot claim that probability-weighted REAL wiring plus P-EN ω input fixes the frozen-bump problem on the official held-out test. See the primary endpoint and the caveats in the prereg (§6)."
    lines.append(f"**Verdict, in plain language:** {v}")
    lines.append("")
    lines.append("## Data (held-out TE Dark fly means)")
    testd = fly_df[fly_df["split"] == "test"]
    lines.append(testd[["region", "fly", "rms_w", "corr_w", "gain", "delay_s", "tau_amp", "align_R"]].to_string(index=False))
    lines.append("")
    lines.append("## 000289 data τ_amp")
    lines.append(d289_df.to_string(index=False))
    lines.append("")
    lines.append("## Chosen train parameters (seed 0)")
    for k, v in summary["chosen"].items():
        lines.append(f"- {k}: τ_n={v['tau_n']} s, g_ω={v['g_w']}, p={v['pol']}, train L={v['L']}")
    lines.append("")
    lines.append("## Primary endpoint (male, seed-mean |RMS_ω,model − RMS_ω,data| on held-out flies)")
    E = summary["E"]["rms_w"]["E"]
    for arm, e in E.items():
        lines.append(f"- {arm}: E = {e}")
    for arm, boot in summary["E"]["rms_w"]["comparisons"].items():
        lines.append(f"- E({arm}) − E(REAL_SIGNED): {boot['diff']:.4f} (95% CI {boot['lo']:.4f} to {boot['hi']:.4f}, n={boot['n']})")
    lines.append(f"- Official win: {summary['official_real_signed_win']} (primary all-control CI test and not 10× off; frozenish/off-by-10×={summary['frozenish_or_off_by_10x']})")
    lines.append(f"- Data test-mean RMS_ω={summary['data_test_mean_rms_w']}, model REAL signed mean RMS_ω={summary['model_signed_mean_rms_w']}")
    lines.append("")
    lines.append("## Secondary (male E)")
    for key in ("delay_s", "tau_amp"):
        lines.append(f"### {key}")
        for arm, e in summary["E"][key]["E"].items():
            lines.append(f"- {arm}: E = {e}")
    lines.append("")
    lines.append("## Model held-out fly means (male, seed-mean over seeds 0–7, official g_ω)")
    off = tf[(tf.sex == "male") & (tf.split == "test")]
    if len(off):
        g = off.groupby("arm")[["rms_w", "corr_w", "gain", "delay_s", "tau_amp"]].mean()
        lines.append(g.to_string())
    lines.append("")
    lines.append("## Files")
    lines.append("See `out/` in this folder: `summary.json`, `train_grid.csv`, `test_fly_metrics.csv`, `te_data_fly_metrics.csv`, `run.log`.")
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        # not official; refuse unless freeze exists, and only time one simulate
        require_freeze()
        print("smoke: use SMOKE_GRID=1 with the official script path in a wrapper")
    main()

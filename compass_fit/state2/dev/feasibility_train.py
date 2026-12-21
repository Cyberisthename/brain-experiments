#!/usr/bin/env python3
"""STATE-2 official pre-freeze feasibility. Train flies 1/2/3 only. Never opens 5/6."""
from __future__ import annotations
import sys, json, math
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))
import run_experiment as v1

# Import locked helpers from run_state2 once that file exists; until then this
# file is self-contained and must stay consistent with PREREG.md / run_state2.py.

TRAIN_IDS = ("1", "2", "3")
DATA = HERE.parent / "data" / "d289"
TRIM_S = 3.0
TURN_TH = np.deg2rad(30)
MIN_TURN = 30
ALPHA_LO, ALPHA_HI = 0.25, 2.0
ORACLE_TOL = 0.15
NULL_ABS_MAX = 0.20
N_SHUF = 8
RNG_ROOT = 20261117
D_GRID = (0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32)
TON_GRID = (0.02, 0.05, 0.10, 0.15)
TOFF_GRID = (0.15, 0.25, 0.40, 0.60, 0.80)
FILTERS = ((0.0, 0.0),) + tuple((a, b) for a in TON_GRID for b in TOFF_GRID)
FIT_SCALE_GS, FIT_SCALE_DELAY = 0.10, 0.05
PHI16 = 2 * np.pi * np.arange(16) / 16


def gs_corr(om_y, om_x, min_abs=TURN_TH):
    m = np.isfinite(om_y) & np.isfinite(om_x) & (np.abs(om_x) > min_abs)
    if m.sum() < 20:
        return float("nan"), float("nan"), int(m.sum())
    x, y = om_x[m], om_y[m]
    return float(np.dot(x, y) / np.dot(x, x)), float(np.corrcoef(x, y)[0, 1]), int(m.sum())


def delay_s(om_y, om_x, dt, excl=None, max_lag_s=0.5, min_turn=MIN_TURN):
    """Positive delay: bump trails fly. Lag on the continuous series; turning mask at lagged times (v1/v8)."""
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
    from scipy.signal import lfilter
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


def apply_oracle(ses, kp, om=None):
    o = ses["om_fly"] if om is None else om
    th0 = float(ses["dec"]["theta"][0])
    theta = th0 + np.concatenate([[0.0], np.cumsum(np.nan_to_num(o[1:], nan=0.0) * np.diff(ses["t"]))])
    X = 0.8 * np.maximum(0.0, np.cos(PHI16[None, :] - theta[:, None]))
    C = apply_kernel(X, ses["dt"], kp)
    a = np.maximum(C, 0.0)
    z = (a * np.exp(1j * PHI16)).sum(-1)
    return np.angle(z), np.abs(z) / (a.sum(-1) + 1e-12)


def roff(th, ref):
    m = np.isfinite(th) & np.isfinite(ref)
    return float("nan") if m.sum() < 10 else float(np.abs(np.mean(np.exp(1j * (th[m] - ref[m])))))


def metrics_on_mask(ses, th, R, m):
    om_b = v1.omega_from_angle(th, ses["t"])
    gs, cw, n = gs_corr(om_b[m], ses["om_fly"][m])
    return dict(subject=ses["subject"], gain_slope=gs, corr_w=cw, n_turn=n,
                R_mean=float(np.nanmean(R[m])) if m.any() else float("nan"),
                R_off=roff(th[m], (-ses["cue"])[m]),
                delay_s=delay_s(om_b, ses["om_fly"], ses["dt"], excl=~m))


def cued_mask(ses, first_only=False):
    m = np.zeros(len(ses["t"]), dtype=bool)
    first_i = None
    for i, (st, en, c) in enumerate(zip(ses["trial_start"], ses["trial_stop"], ses["cue_contrast"])):
        if int(c) < 2:
            continue
        if first_only and first_i is not None:
            continue
        mm = (ses["t"] >= st + TRIM_S) & (ses["t"] < en) & (~ses["dec"]["excl_align"])
        if first_only:
            first_i = i
            return i, int(c), mm
        m |= mm
    if first_only:
        raise RuntimeError(f"no cued trial for fly {ses['subject']}")
    return m


def zc_mask(ses):
    m = np.zeros(len(ses["t"]), dtype=bool)
    for st, en, c in zip(ses["trial_start"], ses["trial_stop"], ses["cue_contrast"]):
        if int(c) == 1:
            m |= (ses["t"] >= st + TRIM_S) & (ses["t"] < en) & (~ses["dec"]["excl_align"])
    return m


def fit_alpha(data_gs, orc_gs):
    if np.isfinite(orc_gs) and abs(orc_gs) > 0.2 and np.isfinite(data_gs):
        return float(np.clip(data_gs / orc_gs, ALPHA_LO, ALPHA_HI))
    return 1.0


def load_train():
    out = []
    for p in sorted(DATA.glob("sub-*.npz")):
        z = np.load(p, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        subj = str(meta["subject_id"])
        if subj not in TRAIN_IDS:
            continue
        ses = dict(
            path=str(p), subject=subj,
            fluorescence=z["fluorescence"].astype(float),
            t=z["fluor_timestamps"].astype(float),
            cue=z["cue"].astype(float),
            cue_contrast=z["cue_contrast"].astype(int),
            trial_start=z["trial_start"].astype(float),
            trial_stop=z["trial_stop"].astype(float),
            roi_centroids=z["roi_centroids"].astype(float),
            dt=float(np.median(np.diff(z["fluor_timestamps"].astype(float)))),
        )
        dec = v1.decode_d289(ses)
        ses["om_fly"] = -np.nan_to_num(v1.omega_from_angle(ses["cue"], ses["t"]), nan=0.0)
        ses["dec"] = dec
        out.append(ses)
    assert {s["subject"] for s in out} == set(TRAIN_IDS)
    return out


def main():
    sessions = load_train()
    print("=== data, train flies only ===")
    for ses in sessions:
        i, c, m1 = cued_mask(ses, first_only=True)
        d1 = metrics_on_mask(ses, ses["dec"]["theta"], ses["dec"]["amp"], m1)
        da = metrics_on_mask(ses, ses["dec"]["theta"], ses["dec"]["amp"], cued_mask(ses))
        dz = metrics_on_mask(ses, ses["dec"]["theta"], ses["dec"]["amp"], zc_mask(ses))
        print(f" fly {ses['subject']}: first_cued trial={i} c={c} n={d1['n_turn']} gs={d1['gain_slope']:.3f} corr={d1['corr_w']:.3f} delay={d1['delay_s']:.3f}")
        print(f"            all_cued  n={da['n_turn']} gs={da['gain_slope']:.3f} corr={da['corr_w']:.3f} delay={da['delay_s']:.3f}")
        print(f"            all_ZC    n={dz['n_turn']} gs={dz['gain_slope']:.3f} corr={dz['corr_w']:.3f} delay={dz['delay_s']:.3f}")

    print("\n=== Stage A: kernel on ALL train cued frames ===")
    krows = []
    for d in D_GRID:
        for ton, toff in FILTERS:
            kp = (d, ton, toff)
            ogs, ocw, odl, dgs, ddl = [], [], [], [], []
            for ses in sessions:
                th, R = apply_oracle(ses, kp)
                m = cued_mask(ses)
                o = metrics_on_mask(ses, th, R, m)
                dd = metrics_on_mask(ses, ses["dec"]["theta"], ses["dec"]["amp"], m)
                ogs.append(o["gain_slope"]); ocw.append(o["corr_w"]); odl.append(o["delay_s"])
                dgs.append(dd["gain_slope"]); ddl.append(dd["delay_s"])
            gs, cw, dl = map(lambda a: float(np.nanmean(a)), (ogs, ocw, odl))
            data_gs, data_dl = map(lambda a: float(np.nanmean(a)), (dgs, ddl))
            loss = ((gs - data_gs) / FIT_SCALE_GS) ** 2 + ((dl - data_dl) / FIT_SCALE_DELAY) ** 2
            krows.append(dict(d=d, tau_on=ton, tau_off=toff, oracle_gs=gs, oracle_corr=cw,
                              oracle_delay=dl, data_gs=data_gs, data_delay=data_dl,
                              loss=float(loss) if np.isfinite(loss) else 1e18))
    kdf = pd.DataFrame(krows)
    best = min(krows, key=lambda r: (r["loss"], r["d"], r["tau_on"], r["tau_off"]))
    kp = (best["d"], best["tau_on"], best["tau_off"])
    print("best", kp, "loss", best["loss"], "orc gs/delay", best["oracle_gs"], best["oracle_delay"],
          "data gs/delay", best["data_gs"], best["data_delay"], "|dgs|", abs(best["oracle_gs"] - best["data_gs"]))
    print(kdf[(kdf.tau_on == 0) & (kdf.tau_off == 0)][["d", "oracle_gs", "oracle_corr", "oracle_delay", "data_gs", "data_delay", "loss"]].to_string(index=False))

    print("\n=== α on first cued trial ===")
    alphas = {}
    arows = []
    for ses in sessions:
        i, c, m = cued_mask(ses, first_only=True)
        th, R = apply_oracle(ses, kp)
        o = metrics_on_mask(ses, th, R, m)
        d = metrics_on_mask(ses, ses["dec"]["theta"], ses["dec"]["amp"], m)
        a = fit_alpha(d["gain_slope"], o["gain_slope"])
        raw = (d["gain_slope"] / o["gain_slope"]) if (np.isfinite(o["gain_slope"]) and o["gain_slope"] != 0) else float("nan")
        alphas[ses["subject"]] = a
        arows.append(dict(subject=ses["subject"], first_cued_trial=i, contrast=c, n_turn=d["n_turn"],
                          data_gs=d["gain_slope"], orc_gs=o["gain_slope"], alpha_raw=raw, alpha=a,
                          data_delay=d["delay_s"], orc_delay=o["delay_s"]))
        print(f" fly {ses['subject']}: trial {i} c={c} data={d['gain_slope']:.3f} orc={o['gain_slope']:.3f} α={a:.3f} (raw {raw:.3f})")

    print("\n=== S1–S4 on all train ZC after α (α not refit) ===")
    fly_s1 = []
    for ses in sessions:
        th, R = apply_oracle(ses, kp, alphas[ses["subject"]] * ses["om_fly"])
        ev = metrics_on_mask(ses, th, R, zc_mask(ses))
        dv = metrics_on_mask(ses, ses["dec"]["theta"], ses["dec"]["amp"], zc_mask(ses))
        rec = dict(subject=ses["subject"], data_gs=dv["gain_slope"], orc_gs=ev["gain_slope"],
                   data_corr=dv["corr_w"], orc_corr=ev["corr_w"],
                   data_delay=dv["delay_s"], orc_delay=ev["delay_s"],
                   dgs=ev["gain_slope"] - dv["gain_slope"],
                   s1_fly=bool(np.isfinite(ev["gain_slope"]) and abs(ev["gain_slope"] - dv["gain_slope"]) <= ORACLE_TOL and ev["corr_w"] > 0))
        fly_s1.append(rec)
        print(f" fly {ses['subject']}: data={dv['gain_slope']:.3f} orc={ev['gain_slope']:.3f} Δ={rec['dgs']:+.3f} corr_o={ev['corr_w']:.3f} S1_fly={rec['s1_fly']}")

    mean_orc = float(np.nanmean([r["orc_gs"] for r in fly_s1]))
    mean_data = float(np.nanmean([r["data_gs"] for r in fly_s1]))
    mean_corr = float(np.nanmean([r["orc_corr"] for r in fly_s1]))
    S1_mean = bool(np.isfinite(mean_orc) and abs(mean_orc - mean_data) <= ORACLE_TOL and mean_corr > 0)
    S1_every = all(r["s1_fly"] for r in fly_s1)
    S1 = bool(S1_mean and S1_every)

    shuf = []
    for seed in range(N_SHUF):
        gs = []
        for ses in sessions:
            rng = np.random.default_rng(RNG_ROOT + 7919 * seed)
            om = ses["om_fly"].copy()
            T = len(om)
            om = np.roll(om, int(rng.integers(int(0.2 * T), max(int(0.8 * T), int(0.2 * T) + 1))))
            th, R = apply_oracle(ses, kp, alphas[ses["subject"]] * om)
            gs.append(metrics_on_mask(ses, th, R, zc_mask(ses))["gain_slope"])
        shuf.append(float(np.nanmean(gs)))
    zgs, ngs = [], []
    for ses in sessions:
        th, R = apply_oracle(ses, kp, np.zeros_like(ses["om_fly"]))
        zgs.append(metrics_on_mask(ses, th, R, zc_mask(ses))["gain_slope"])
        th, R = apply_oracle(ses, kp, -alphas[ses["subject"]] * ses["om_fly"])
        ngs.append(metrics_on_mask(ses, th, R, zc_mask(ses))["gain_slope"])
    zero_m, neg_m = float(np.nanmean(zgs)), float(np.nanmean(ngs))
    S2 = bool(abs(float(np.mean(shuf))) < NULL_ABS_MAX and all(g < 0.5 * mean_orc for g in shuf))
    S3 = bool(abs(zero_m if np.isfinite(zero_m) else 0) < NULL_ABS_MAX)
    S4 = bool(np.isfinite(neg_m) and neg_m < 0)
    print(f"S1 mean data={mean_data:.3f} orc={mean_orc:.3f} |Δ|={abs(mean_orc-mean_data):.3f} corr={mean_corr:.3f} mean={S1_mean} every={S1_every} -> {S1}")
    print(f"S2 shuf={shuf} mean={np.mean(shuf):.3f} -> {S2}")
    print(f"S3 zero={zero_m:.3f} -> {S3}")
    print(f"S4 neg={neg_m:.3f} -> {S4}")
    print("FEASIBLE", bool(S1 and S2 and S3 and S4))

    dest = Path(__file__).resolve().parent
    out = dict(kernel=dict(d=kp[0], tau_on=kp[1], tau_off=kp[2], loss=best["loss"],
                           oracle_gs=best["oracle_gs"], oracle_delay=best["oracle_delay"],
                           data_gs=best["data_gs"], data_delay=best["data_delay"]),
               alphas=alphas, fly_s1=fly_s1,
               S1=S1, S1_mean=S1_mean, S1_every=S1_every, S2=S2, S3=S3, S4=S4,
               valid=bool(S1 and S2 and S3 and S4),
               mean_data_gs=mean_data, mean_oracle_gs=mean_orc, mean_oracle_corr=mean_corr,
               shuffled=shuf, zero=zero_m, negated=neg_m)
    (dest / "feasibility_train_summary.json").write_text(json.dumps(out, indent=2))
    kdf.to_csv(dest / "feasibility_train_kernels.csv", index=False)
    pd.DataFrame(fly_s1).to_csv(dest / "feasibility_train_fly_s1.csv", index=False)
    pd.DataFrame(arows).to_csv(dest / "feasibility_train_alphas.csv", index=False)
    print("wrote", dest)


if __name__ == "__main__":
    main()

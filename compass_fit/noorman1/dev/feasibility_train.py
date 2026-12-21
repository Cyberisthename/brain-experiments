#!/usr/bin/env python3
"""CHEMFLY-NOORMAN-1 train-only feasibility. Opens flies 377,378,387,388,389 only."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import run_experiment as v1

DATA = Path("/workspace/flybrain/data_sources/noorman2024/compact/flies")
TRAIN_IDS = (377, 378, 387, 388, 389)  # 5 lowest author IDs; held-out 390-394 never opened here
TRIM_S = 3.0
CAL_S = 120.0  # first 2 min of trial A
TURN_TH = np.deg2rad(30)
STILL_TH = np.deg2rad(5)
MIN_TURN = 30
ALPHA_LO, ALPHA_HI = 0.25, 2.0
ORACLE_TOL = 0.15
NULL_ABS_MAX = 0.20
N_SHUF = 8
RNG_ROOT = 20261118
D_GRID = (0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32)
TON_GRID = (0.02, 0.05, 0.10, 0.15)
TOFF_GRID = (0.15, 0.25, 0.40, 0.60, 0.80)
FILTERS = ((0.0, 0.0),) + tuple((a, b) for a in TON_GRID for b in TOFF_GRID)
FIT_SCALE_GS, FIT_SCALE_DELAY = 0.10, 0.05
PHI16 = 2 * np.pi * np.arange(16) / 16
R_CLEAR = 0.125  # authors' "clear bump" threshold


def gs_corr(om_y, om_x, min_abs=TURN_TH):
    m = np.isfinite(om_y) & np.isfinite(om_x) & (np.abs(om_x) > min_abs)
    if m.sum() < 20:
        return float("nan"), float("nan"), int(m.sum())
    x, y = om_x[m], om_y[m]
    return float(np.dot(x, y) / np.dot(x, x)), float(np.corrcoef(x, y)[0, 1]), int(m.sum())


def delay_s(om_y, om_x, dt, excl=None, max_lag_s=0.5, min_turn=MIN_TURN):
    """STATE-2 / v1 rule: lag the continuous series; turning mask at lagged times."""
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


def apply_oracle(t, om, th0, dt, kp):
    theta = th0 + np.concatenate([[0.0], np.cumsum(np.nan_to_num(om[1:], nan=0.0) * np.diff(t))])
    X = 0.8 * np.maximum(0.0, np.cos(PHI16[None, :] - theta[:, None]))
    C = apply_kernel(X, dt, kp)
    a = np.maximum(C, 0.0)
    z = (a * np.exp(1j * PHI16)).sum(-1)
    return np.angle(z), np.abs(z) / (a.sum(-1) + 1e-12)


def drift_still(om_b, om_f, R, m):
    s = m & np.isfinite(om_b) & np.isfinite(om_f) & (np.abs(om_f) < STILL_TH)
    if R is not None:
        s = s & np.isfinite(R) & (R > R_CLEAR)
    if s.sum() < 10:
        return float("nan"), int(s.sum())
    return float(np.nanmean(np.abs(om_b[s]))), int(s.sum())


def metrics(om_b, om_f, R, t, m):
    dt = float(np.median(np.diff(t[np.isfinite(t)]))) if m.sum() > 2 else 0.1
    gs, cw, n = gs_corr(om_b[m], om_f[m])
    d_s, n_still = drift_still(om_b, om_f, R, m)
    return dict(
        gain_slope=gs, corr_w=cw, n_turn=n,
        R_mean=float(np.nanmean(R[m])) if R is not None and m.any() else float("nan"),
        delay_s=delay_s(om_b, om_f, dt, excl=~m),
        drift_still=d_s, n_still=n_still,
    )


def load_train():
    flies = []
    for fid in TRAIN_IDS:
        z = np.load(DATA / f"fly_{fid}.npz", allow_pickle=True)
        t = z["t"].astype(float)
        rot = np.deg2rad(z["rotate_deg_s"].astype(float))  # rad/s
        head = z["heading"].astype(float)
        phase = z["bump_phase_rad"].astype(float)
        R = z["bump_R"].astype(float)
        fwd = z["forward"].astype(float)
        labels = [str(x) for x in z["trial_label"]]
        ntr, T = phase.shape
        trials = []
        for i in range(ntr):
            tt, om, ph, rr = t[i], rot[i], phase[i], R[i]
            dt = float(np.median(np.diff(tt)))
            om_b = v1.omega_from_angle(ph, tt)
            # masks relative to trial start
            t0 = tt[0]
            raw = (tt >= t0 + TRIM_S)
            is_A = (labels[i] == "A") or (i == 0)
            cal = raw & (tt < t0 + TRIM_S + CAL_S) if is_A else np.zeros(T, dtype=bool)
            ev = raw & (~cal)
            gap_before = 0.0
            if i > 0:
                gap_before = float(tt[0] - t[i-1][-1])
            trials.append(dict(
                i=i, label=labels[i], t=tt, dt=dt, om_fly=om, om_bump=om_b,
                phase=ph, R=rr, heading=head[i], forward=fwd[i],
                raw=raw, cal=cal, ev=ev, is_A=is_A, gap_before=gap_before,
            ))
        flies.append(dict(fly_id=int(fid), trials=trials, wedge=z["wedge_centers"].astype(float)))
    return flies


def polarity_check(flies):
    print("=== polarity on train (gs of ω_bump vs ±ω_rotate) ===")
    rows = []
    for fl in flies:
        for tr in fl["trials"]:
            m = tr["ev"]
            gplus, cplus, _ = gs_corr(tr["om_bump"][m], tr["om_fly"][m])
            gminus, cminus, _ = gs_corr(tr["om_bump"][m], -tr["om_fly"][m])
            rows.append(dict(fly=fl["fly_id"], trial=tr["label"], gs_plus=gplus, corr_plus=cplus,
                             gs_minus=gminus, corr_minus=cminus))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("median gs +rotate", df.gs_plus.median(), "corr", df.corr_plus.median())
    print("median gs -rotate", df.gs_minus.median(), "corr", df.corr_minus.median())
    return df


def main():
    flies = load_train()
    print("inter-trial gaps (s):")
    for fl in flies:
        gaps = [tr["gap_before"] for tr in fl["trials"][1:]]
        print(f"  fly {fl['fly_id']}: {['%0.1f'%g for g in gaps]}  t0={fl['trials'][0]['t'][0]:.1f} t_end={fl['trials'][-1]['t'][-1]:.1f}")
        for tr in fl["trials"]:
            print(f"    {tr['label']}: n_ev={tr['ev'].sum()} n_cal={tr['cal'].sum()} n_turn={(tr['ev'] & (np.abs(tr['om_fly'])>TURN_TH)).sum()} meanR={np.nanmean(tr['R'][tr['ev']]):.3f}")

    pol = polarity_check(flies)
    # choose sign: the one with positive median gs and higher median corr
    use_minus = (pol.gs_minus.median() > 0) and (pol.gs_minus.median() > pol.gs_plus.median())
    sign = -1.0 if use_minus else +1.0
    print("LOCKED polarity sign for ω_fly := sign * rotate_rad_s  sign=", sign)
    for fl in flies:
        for tr in fl["trials"]:
            tr["om_fly"] = sign * tr["om_fly"]

    # data trial table
    rows = []
    for fl in flies:
        for tr in fl["trials"]:
            rec = metrics(tr["om_bump"], tr["om_fly"], tr["R"], tr["t"], tr["ev"])
            rec.update(fly=fl["fly_id"], trial=tr["label"], split="train")
            if tr["is_A"]:
                rec_cal = metrics(tr["om_bump"], tr["om_fly"], tr["R"], tr["t"], tr["cal"])
                rec_cal.update(fly=fl["fly_id"], trial="A_cal", split="train")
                rows.append(rec_cal)
            rows.append(rec)
    ddf = pd.DataFrame(rows)
    print("\n=== data trial metrics (eval) ===")
    ev = ddf[ddf.trial.isin(list("ABCDE"))]
    print(ev.to_string(index=False))
    print("\nper fly A vs E:")
    for fid in TRAIN_IDS:
        a = ev[(ev.fly==fid)&(ev.trial=="A")].iloc[0]
        e = ev[(ev.fly==fid)&(ev.trial=="E")].iloc[0]
        print(f"  {fid}: gs A={a.gain_slope:.3f} E={e.gain_slope:.3f} Δ={e.gain_slope-a.gain_slope:+.3f}  "
              f"R A={a.R_mean:.3f} E={e.R_mean:.3f} Δ={e.R_mean-a.R_mean:+.3f}  "
              f"drift A={a.drift_still:.4f} E={e.drift_still:.4f} Δ={e.drift_still-a.drift_still:+.4f}  "
              f"delay A={a.delay_s:.3f} E={e.delay_s:.3f}")

    # kernel fit on all train eval frames, one gs per fly (pool eval frames)
    print("\n=== Stage A kernel on pooled train eval frames ===")
    def fly_concat(fl, which="ev"):
        ts, om, ph, Rm, mask_parts = [], [], [], [], []
        # use per-trial ev, concatenate for kernel? delay across gaps is bad.
        # Fit by averaging per-trial metrics then mean over flies, like v8.
        return None

    krows = []
    # data fly-mean of trial-eval metrics
    data_fly = ev.groupby("fly")[["gain_slope","corr_w","delay_s","R_mean","drift_still"]].mean()
    dgs = float(data_fly.gain_slope.mean())
    ddl = float(data_fly.delay_s.mean())
    print("data mean-of-fly-trial-means gs", dgs, "delay", ddl)

    def oracle_trial_table(kp, om_scale=None, mode="real", seed=0):
        recs = []
        rng = np.random.default_rng(RNG_ROOT + 7919 * seed)
        for fl in flies:
            for tr in fl["trials"]:
                om = tr["om_fly"].copy()
                if mode == "shuffled":
                    T = len(om)
                    om = np.roll(om, int(rng.integers(int(0.2*T), max(int(0.8*T), int(0.2*T)+1))))
                elif mode == "zero":
                    om = np.zeros_like(om)
                elif mode == "negated":
                    om = -om
                if om_scale is not None:
                    om = om_scale[fl["fly_id"]] * om
                th0 = float(tr["phase"][0])
                th, Ro = apply_oracle(tr["t"], om, th0, tr["dt"], kp)
                om_b = v1.omega_from_angle(th, tr["t"])
                rec = metrics(om_b, tr["om_fly"], Ro, tr["t"], tr["ev"])  # gs vs unscaled ω
                rec.update(fly=fl["fly_id"], trial=tr["label"])
                recs.append(rec)
                if tr["is_A"]:
                    rc = metrics(om_b, tr["om_fly"], Ro, tr["t"], tr["cal"])
                    rc.update(fly=fl["fly_id"], trial="A_cal")
                    recs.append(rc)
        return pd.DataFrame(recs)

    for d in D_GRID:
        for ton, toff in FILTERS:
            kp = (d, ton, toff)
            odf = oracle_trial_table(kp)
            oev = odf[odf.trial.isin(list("ABCDE"))]
            ofly = oev.groupby("fly")[["gain_slope","corr_w","delay_s"]].mean()
            gs = float(ofly.gain_slope.mean())
            cw = float(ofly.corr_w.mean())
            dl = float(ofly.delay_s.mean())
            loss = ((gs - dgs) / FIT_SCALE_GS) ** 2 + ((dl - ddl) / FIT_SCALE_DELAY) ** 2
            krows.append(dict(d=d, tau_on=ton, tau_off=toff, oracle_gs=gs, oracle_corr=cw,
                              oracle_delay=dl, data_gs=dgs, data_delay=ddl,
                              loss=float(loss) if np.isfinite(loss) else 1e18))
    kdf = pd.DataFrame(krows)
    best = min(krows, key=lambda r: (r["loss"], r["d"], r["tau_on"], r["tau_off"]))
    kp = (best["d"], best["tau_on"], best["tau_off"])
    print("best", kp, "loss", best["loss"], "orc gs/delay", best["oracle_gs"], best["oracle_delay"],
          "|dgs|", abs(best["oracle_gs"]-dgs))
    print(kdf[(kdf.tau_on==0)&(kdf.tau_off==0)][["d","oracle_gs","oracle_corr","oracle_delay","data_gs","data_delay","loss"]].to_string(index=False))

    # α on trial A cal window
    print("\n=== α on trial-A first 2 min ===")
    alphas = {}
    odf0 = oracle_trial_table(kp)
    for fid in TRAIN_IDS:
        d = ddf[(ddf.fly==fid)&(ddf.trial=="A_cal")].iloc[0]
        o = odf0[(odf0.fly==fid)&(odf0.trial=="A_cal")].iloc[0]
        if np.isfinite(o.gain_slope) and abs(o.gain_slope) > 0.2 and np.isfinite(d.gain_slope):
            a = float(np.clip(d.gain_slope / o.gain_slope, ALPHA_LO, ALPHA_HI))
        else:
            a = 1.0
        alphas[fid] = a
        print(f"  fly {fid}: cal data_gs={d.gain_slope:.3f} orc={o.gain_slope:.3f} delay_d/o={d.delay_s:.3f}/{o.delay_s:.3f} α={a:.3f} n_turn={d.n_turn}")

    # S1 on eval after α
    print("\n=== after α, eval A–E mean and A vs E ===")
    odf = oracle_trial_table(kp, om_scale=alphas)
    oev = odf[odf.trial.isin(list("ABCDE"))]
    fly_s1 = []
    for fid in TRAIN_IDS:
        dmean = ev[ev.fly==fid].gain_slope.mean()
        omean = oev[oev.fly==fid].gain_slope.mean()
        ocw = oev[oev.fly==fid].corr_w.mean()
        da = ev[(ev.fly==fid)&(ev.trial=="A")].iloc[0]
        de = ev[(ev.fly==fid)&(ev.trial=="E")].iloc[0]
        oa = oev[(oev.fly==fid)&(oev.trial=="A")].iloc[0]
        oe = oev[(oev.fly==fid)&(oev.trial=="E")].iloc[0]
        ok = bool(np.isfinite(omean) and abs(omean-dmean)<=ORACLE_TOL and ocw>0)
        rec = dict(fly=fid, data_gs=dmean, orc_gs=omean, dgs=omean-dmean, orc_corr=ocw, s1_fly=ok,
                   data_dgs=de.gain_slope-da.gain_slope, orc_dgs=oe.gain_slope-oa.gain_slope,
                   data_dR=de.R_mean-da.R_mean, orc_dR=oe.R_mean-oa.R_mean,
                   data_ddrift=de.drift_still-da.drift_still, orc_ddrift=oe.drift_still-oa.drift_still)
        fly_s1.append(rec)
        print(f"  fly {fid}: mean gs data={dmean:.3f} orc={omean:.3f} Δ={omean-dmean:+.3f} corr={ocw:.3f} S1={ok}")
        print(f"           Δgs A→E data={rec['data_dgs']:+.3f} orc={rec['orc_dgs']:+.3f}  "
              f"ΔR data={rec['data_dR']:+.3f} orc={rec['orc_dR']:+.3f}  "
              f"Δdrift data={rec['data_ddrift']:+.4f} orc={rec['orc_ddrift']:+.4f}")

    mean_orc = float(np.nanmean([r["orc_gs"] for r in fly_s1]))
    mean_data = float(np.nanmean([r["data_gs"] for r in fly_s1]))
    med_abs = float(np.nanmedian([abs(r["dgs"]) for r in fly_s1]))
    n_ok = sum(r["s1_fly"] for r in fly_s1)
    S1_mean = bool(abs(mean_orc-mean_data)<=ORACLE_TOL and np.nanmean([r["orc_corr"] for r in fly_s1])>0)
    S1_med = bool(med_abs <= ORACLE_TOL)
    S1_maj = n_ok >= 4  # 4 of 5 train; held-out will use 4 of 5 too
    S1 = bool(S1_mean and S1_med and S1_maj)

    shuf = []
    for seed in range(N_SHUF):
        sdf = oracle_trial_table(kp, om_scale=alphas, mode="shuffled", seed=seed)
        shuf.append(float(sdf[sdf.trial.isin(list("ABCDE"))].groupby("fly").gain_slope.mean().mean()))
    zdf = oracle_trial_table(kp, om_scale=alphas, mode="zero")
    ndf = oracle_trial_table(kp, om_scale=alphas, mode="negated")
    zero_m = float(zdf[zdf.trial.isin(list("ABCDE"))].groupby("fly").gain_slope.mean().mean())
    neg_m = float(ndf[ndf.trial.isin(list("ABCDE"))].groupby("fly").gain_slope.mean().mean())
    S2 = bool(abs(float(np.mean(shuf))) < NULL_ABS_MAX and all(g < 0.5 * mean_orc for g in shuf if np.isfinite(mean_orc)))
    S3 = bool(abs(zero_m if np.isfinite(zero_m) else 0) < NULL_ABS_MAX)
    S4 = bool(np.isfinite(neg_m) and neg_m < 0)
    print(f"\nS1 mean data={mean_data:.3f} orc={mean_orc:.3f} |Δ|={abs(mean_orc-mean_data):.3f} median|Δ|={med_abs:.3f} n_ok={n_ok}/5 mean={S1_mean} med={S1_med} maj={S1_maj} -> {S1}")
    print(f"S2 shuf mean={np.mean(shuf):.3f} {shuf} -> {S2}")
    print(f"S3 zero={zero_m:.3f} -> {S3}")
    print(f"S4 neg={neg_m:.3f} -> {S4}")
    print("FEASIBLE", bool(S1 and S2 and S3 and S4), "polarity_sign", sign)

    dest = Path(__file__).resolve().parent
    out = dict(polarity_sign=sign, kernel=dict(d=kp[0], tau_on=kp[1], tau_off=kp[2], **{k:best[k] for k in best if k not in ("d","tau_on","tau_off")}),
               alphas=alphas, fly_s1=fly_s1, S1=S1, S1_mean=S1_mean, S1_median=S1_med, S1_majority=S1_maj,
               S2=S2, S3=S3, S4=S4, valid=bool(S1 and S2 and S3 and S4),
               mean_data_gs=mean_data, mean_oracle_gs=mean_orc, median_abs_dgs=med_abs,
               shuffled=shuf, zero=zero_m, negated=neg_m, train_ids=list(TRAIN_IDS))
    (dest/"feasibility_train_summary.json").write_text(json.dumps(out, indent=2))
    kdf.to_csv(dest/"feasibility_train_kernels.csv", index=False)
    ddf.to_csv(dest/"feasibility_train_data_trials.csv", index=False)
    ev.to_csv(dest/"feasibility_train_eval_trials.csv", index=False)
    pd.DataFrame(fly_s1).to_csv(dest/"feasibility_train_fly_s1.csv", index=False)
    pol.to_csv(dest/"feasibility_train_polarity.csv", index=False)
    print("wrote", dest)


if __name__ == "__main__":
    main()

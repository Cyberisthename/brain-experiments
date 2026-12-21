#!/usr/bin/env python3
"""Compass v5 official run (target-specific Delta7 chemistry). Refuses to run
unless PREREG.md is frozen and the frozen code hashes match."""
from __future__ import annotations
import os, sys, json, math, time, hashlib
from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CF = HERE.parent
sys.path.insert(0, str(CF / "scripts")); sys.path.insert(0, str(CF / "v3")); sys.path.insert(0, str(HERE))
import run_experiment as v1
import run_experiment_v3 as v3
import model_v5 as M

OUT = Path(os.environ.get("COMPASS_FIT_V5_OUT", str(HERE / "out")))
PREREG, FREEZE, FROZEN = HERE / "PREREG.md", HERE / "PREREG.freeze", HERE / "PREREG.frozen.md"
RNG_ROOT = 20261113
TAU_GRID = (0.02, 0.05, 0.10, 0.15)
P_GRID = (+1, -1)
SDP_GRID = (0.5, 1.0)
SEEDS = list(range(8))
SYN_OMEGAS = (0.2, 0.5, 1.0, 2.0, 4.0)
SYN_DT, SYN_T, SYN_BURN, SYN_R_MIN = 0.092, 20.0, 3.0, 0.3
CAL_T, CAL_BURN = 10.0, 3.0
SMOOTH_IN_SIGMA = 0.184   # s, preregistered denoised-omega input variant
SMOOTH_METRIC_SIGMA = 0.46  # s, descriptive both-signals low-pass metric
N_BOOT = 1000
ARMS = ["CHEM", "UNIFORM", "SWAPPED", "SCRAMBLED"]


def log(*a):
    print(*a, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require_freeze():
    if not FREEZE.exists() or not FROZEN.exists():
        raise SystemExit("v5 PREREG not frozen; refuse to run.")
    rec = FREEZE.read_text()
    kv = dict(l.split(None, 1) for l in rec.strip().splitlines() if " " in l)
    h = sha(PREREG)
    if kv.get("sha256", "").strip() != h or sha(FROZEN) != h:
        raise SystemExit("PREREG hash mismatch")
    for name in ("model_v5.py", "run_experiment_v5.py"):
        if kv.get(f"code_{name}", "").strip() != sha(HERE / name):
            raise SystemExit(f"code hash mismatch for {name}")
    return rec.strip(), h


# ---------------- sign configurations ----------------

def signs_for(arm, sdp, seed=0):
    """Return (sDE[N], sDP[N]) per-presynaptic-Delta7-unit signed magnitudes."""
    N = M.N
    if arm == "CHEM":
        return np.full(N, -1.0), np.full(N, +sdp)
    if arm == "UNIFORM":   # v3-style 'Glu = -0.5' on every Delta7 edge
        return np.full(N, -0.5), np.full(N, -0.5)
    if arm == "SWAPPED":   # magnitudes kept, signs swapped across targets
        return np.full(N, +1.0), np.full(N, -sdp)
    if arm == "SCRAMBLED":  # chem sign set, randomly permuted over the 2N D7 output slots
        rng = np.random.default_rng(RNG_ROOT + 7919 * seed)
        sgn = np.concatenate([np.full(N, -1.0), np.full(N, +1.0)])
        rng.shuffle(sgn)
        mag_E, mag_P = 1.0, sdp
        return sgn[:N] * mag_E, sgn[N:] * mag_P
    raise ValueError(arm)


def arm_configs(arm):
    sdps = (None,) if arm == "UNIFORM" else SDP_GRID
    seeds = SEEDS if arm == "SCRAMBLED" else [0]
    return [(sdp, s) for sdp in sdps for s in seeds]


# ---------------- synthetic ----------------

def syn_vel(tau, k, pol, sDE, sDP, w, T_s, burn_s, ca_tau=None):
    dt = SYN_DT
    T = int(round(T_s / dt)); burn = int(round(burn_s / dt))
    X = M.simulate_batch(np.full(T, w), dt, np.array([tau]), np.array([k]), np.array([float(pol)]), sDE[None], sDP[None])[:, 0]
    if ca_tau:
        X = v1.calcium_filter(X, dt, ca_tau)
    th, R = M.pva(X)
    t = np.arange(T) * dt
    om = v1.omega_from_angle(th, t)
    sl = slice(burn, None)
    o = om[sl]; o = o[np.isfinite(o)]
    wv = np.full(len(o), float(pol) * w)  # commanded rotation = pol * omega
    gs = float(np.dot(o, wv) / np.dot(wv, wv)) if len(o) else float("nan")
    return gs, float(np.nanmean(R[sl]))


def calibrate_k(tau, sDE, sDP):
    """Bisection (log space) for k s.t. synthetic rate-PVA velocity at omega=+1, p=+1 is 1 rad/s."""
    lo, hi = 0.005, 4.0
    for _ in range(14):
        k = math.sqrt(lo * hi)
        g, _R = syn_vel(tau, k, 1, sDE, sDP, 1.0, CAL_T, CAL_BURN)
        if not np.isfinite(g) or g < 1.0:
            lo = k
        else:
            hi = k
    k = math.sqrt(lo * hi)
    g, R = syn_vel(tau, k, 1, sDE, sDP, 1.0, CAL_T, CAL_BURN)
    return dict(k=k, cal_gain=g, cal_R=R, cal_ok=bool(np.isfinite(g) and abs(g - 1) <= 0.05 and R > SYN_R_MIN))


def synthetic_check_rate_only(tau, k, sDE, sDP):
    rows = []
    for w in SYN_OMEGAS:
        gs, R = syn_vel(tau, k, 1, sDE, sDP, w, SYN_T, SYN_BURN)
        rows.append(bool(0.5 <= gs <= 2.0 and R > SYN_R_MIN))
    return rows, all(rows)


def synthetic_check(tau, k, pol, sDE, sDP):
    rows = []
    for w in SYN_OMEGAS:
        gs, R = syn_vel(tau, k, pol, sDE, sDP, w, SYN_T, SYN_BURN)
        gs_ca, R_ca = syn_vel(tau, k, pol, sDE, sDP, w, SYN_T, SYN_BURN, ca_tau=v1.tau_ca("GCaMP6f"))
        rows.append(dict(omega=w, gain_slope=gs, R_mean=R, ok=bool(0.5 <= gs <= 2.0 and R > SYN_R_MIN),
                         gcamp_gain_slope=gs_ca, gcamp_R_mean=R_ca))
    return rows, all(r["ok"] for r in rows)


# ---------------- TE evaluation ----------------

def gauss_smooth(x, dt, sigma_s):
    x = np.asarray(x, float)
    m = np.isfinite(x).astype(float)
    xv = np.where(np.isfinite(x), x, 0.0)
    s = sigma_s / dt
    r = int(math.ceil(4 * s))
    kk = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    num = np.convolve(xv, kk, mode="same"); den = np.convolve(m, kk, mode="same")
    out = np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan)
    out[~np.isfinite(x)] = np.nan
    return out


def ca_filter_batch(X, dt, tau):
    a = 1.0 - math.exp(-dt / tau)
    C = np.empty_like(X); prev = np.zeros(X.shape[1:])
    Xp = np.maximum(X, 0.0)
    for t in range(X.shape[0]):
        prev = a * Xp[t] + (1 - a) * prev
        C[t] = prev
    return C


def trial_inputs(tr, align, smooth_in):
    dec = v1.decode_te_trial(tr, align)
    om = dec["om_fly"]
    if smooth_in:
        om = gauss_smooth(om, tr["dt"], SMOOTH_IN_SIGMA)
    ind = tr["cmap"]["epg_indicator"]
    if ind not in v1.HALF_LIFE:
        ind = "GCaMP6f"
    return dec, om, v1.tau_ca(ind)


def metrics_from_theta(tr, dec, th, R, extra_smooth=False):
    om_bump = v1.omega_from_angle(th, tr["t"])
    dm = dict(t=tr["t"], angle=tr["angle"], theta=th, amp=R, om_fly=dec["om_fly"], om_bump=om_bump,
              excl=dec["excl"], dt=tr["dt"])
    met = v3.attach_v3_metrics(v1.trial_metrics(dm), dm)
    use = (~dec["excl"]) & np.isfinite(R)
    met["R_mean"] = float(np.mean(R[use])) if use.any() else float("nan")
    if extra_smooth:
        use2 = (~dec["excl"]) & np.isfinite(dec["om_fly"]) & np.isfinite(om_bump)
        turning = use2 & (np.abs(dec["om_fly"]) > v1.TURN_TH)
        a = gauss_smooth(om_bump, tr["dt"], SMOOTH_METRIC_SIGMA)
        b = gauss_smooth(dec["om_fly"], tr["dt"], SMOOTH_METRIC_SIGMA)
        met["gain_slope_lp"], met["corr_w_lp"] = v3.gain_slope_corr(a, b, turning)
    return met


def eval_batch(trials, alignments, params, smooth_in=False, use_ca=True, extra_smooth=False):
    """params: list of dict(tau,k,pol,sDE,sDP). Returns list of trial-metric DataFrames (one per param)."""
    rows = [[] for _ in params]
    # group by tau (substeps depend on min tau)
    groups = {}
    for i, p in enumerate(params):
        groups.setdefault(p["tau"], []).append(i)
    for tr in trials:
        dec, om, tca = trial_inputs(tr, alignments[tr["fly"]], smooth_in)
        th0 = v3.theta0_from_trial(tr)
        for tau, idx in groups.items():
            ps = [params[i] for i in idx]
            X = M.simulate_batch(om, tr["dt"], np.array([p["tau"] for p in ps]), np.array([p["k"] for p in ps]),
                                 np.array([float(p["pol"]) for p in ps]), np.stack([p["sDE"] for p in ps]),
                                 np.stack([p["sDP"] for p in ps]), theta0=th0)
            C = ca_filter_batch(X, tr["dt"], tca) if use_ca else np.maximum(X, 0.0)
            for j, i in enumerate(idx):
                th, R = M.pva(C[:, j])
                met = metrics_from_theta(tr, dec, th, R, extra_smooth)
                met.update(fly=tr["fly"], trial=tr["trial"], split=tr["split"])
                rows[i].append(met)
    return [pd.DataFrame(r) for r in rows]


KEYS = ("gain_slope", "corr_w", "gain", "rms_w", "delay_s", "drift_dark", "R_mean")


def summarize(df, keys=KEYS):
    fm = v3.fly_means(df, keys=[k for k in keys if k in df.columns])
    return fm, {k: v3.nanmean(fm[k]) for k in keys if k in fm.columns} | {"n_flies": int(len(fm))}


def select(rows, data_gs_train):
    def key(r):
        gs, cw = r["gain_slope"], r["corr_w"]
        inw = int(np.isfinite(gs) and np.isfinite(cw) and 0.5 <= gs <= 2.0 and cw > 0)
        return (0 if r.get("syn_screen", False) else 1, -inw, v3.interval_dist(gs), -(cw if np.isfinite(cw) else -1e9),
                abs(gs - data_gs_train) if np.isfinite(gs) else 1e9, r["tau"], 0 if r["pol"] == 1 else 1,
                0 if r["sdp"] is None else abs(r["sdp"] - 0.75))
    return min(rows, key=key)


def oracle_eval(trials, alignments, extra_smooth=True):
    rows = []
    for tr in trials:
        dec, om, tca = trial_inputs(tr, alignments[tr["fly"]], False)
        th0 = v3.theta0_from_trial(tr)
        theta = th0 + np.concatenate([[0.0], np.cumsum(np.nan_to_num(om[1:], nan=0.0) * np.diff(tr["t"]))])
        X = 0.8 * np.maximum(0.0, np.cos(M.PHI[None, :] - theta[:, None]))
        out = {}
        for lab, C in (("ca", v1.calcium_filter(X, tr["dt"], tca)), ("noca", X)):
            th, R = M.pva(C)
            met = metrics_from_theta(tr, dec, th, R, extra_smooth)
            out[lab] = met
        for lab, met in out.items():
            met.update(fly=tr["fly"], trial=tr["trial"], split=tr["split"], variant=lab)
            rows.append(met)
    return pd.DataFrame(rows)


def boot_abs_err(err_ctrl, err_chem, n=N_BOOT, seed=RNG_ROOT, level=1 - 0.05 / 3):
    d = np.asarray(err_ctrl) - np.asarray(err_chem)
    ok = np.isfinite(d); d = d[ok]
    if len(d) < 3:
        return dict(n=int(len(d)), lo=float("nan"), hi=float("nan"), mean=float("nan"), chem_better=False)
    rng = np.random.default_rng(seed)
    bs = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(n)])
    a = (1 - level) / 2
    lo, hi = float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))
    return dict(n=int(len(d)), mean=float(d.mean()), lo=lo, hi=hi, chem_better=bool(lo > 0))


def run_variant(name, train, test, al, data_gs_train, data_test_fm, smooth_in):
    """Calibrate, select on train per arm, synthetic check, held-out once."""
    res = {}
    for arm in ARMS:
        cand = []
        for sdp, seed in arm_configs(arm):
            sDE, sDP = signs_for(arm, sdp if sdp is not None else 0.0, seed)
            for tau in TAU_GRID:
                cal = calibrate_k(tau, sDE, sDP)
                # data-free synthetic screen (rate-PVA, no Ca); polarity-symmetric, computed at pol=+1
                _syn, syn_screen = synthetic_check_rate_only(tau, cal["k"], sDE, sDP)
                for pol in P_GRID:
                    cand.append(dict(arm=arm, sdp=sdp, seed=seed, tau=tau, pol=pol, sDE=sDE, sDP=sDP,
                                     syn_screen=syn_screen, **cal))
        log(name, arm, "candidates", len(cand), "cal_ok", sum(c["cal_ok"] for c in cand))
        dfs = eval_batch(train, al, cand, smooth_in=smooth_in)
        grid_rows = []
        for c, df in zip(cand, dfs):
            _fm, sm = summarize(df)
            c.update(sm)
            grid_rows.append({k: c[k] for k in ("arm", "sdp", "seed", "tau", "pol", "k", "cal_gain", "cal_R", "cal_ok", "syn_screen",
                                                  "gain_slope", "corr_w", "R_mean")})
        pd.DataFrame(grid_rows).to_csv(OUT / f"{name}_{arm}_train_grid.csv", index=False)
        if arm == "SCRAMBLED":
            # select (sdp, tau, pol) on seed-mean train metrics; then held-out seeds 0..7
            agg = pd.DataFrame(grid_rows).groupby(["sdp", "tau", "pol"], dropna=False)[["gain_slope", "corr_w", "syn_screen"]].agg(
                {"gain_slope": "mean", "corr_w": "mean", "syn_screen": "all"}).reset_index()
            choices = [dict(sdp=r.sdp, tau=r.tau, pol=int(r.pol), gain_slope=r.gain_slope, corr_w=r.corr_w,
                            syn_screen=bool(r.syn_screen)) for r in agg.itertuples()]
            ch = select(choices, data_gs_train)
            chosen = [c for c in cand if c["sdp"] == ch["sdp"] and c["tau"] == ch["tau"] and c["pol"] == ch["pol"]]
        else:
            ch = select(cand, data_gs_train)
            chosen = [ch]
        test_dfs = eval_batch(test, al, chosen, smooth_in=smooth_in, extra_smooth=True)
        fly_tabs = []
        for c, df in zip(chosen, test_dfs):
            fm, sm = summarize(df, KEYS + ("gain_slope_lp", "corr_w_lp"))
            fm["seed"] = c["seed"]; fly_tabs.append(fm)
        fmall = pd.concat(fly_tabs)
        fmall.to_csv(OUT / f"{name}_{arm}_test_fly_means.csv", index=False)
        fly_seedmean = fmall.groupby("fly")[[k for k in KEYS + ("gain_slope_lp", "corr_w_lp") if k in fmall.columns]].mean()
        test_sm = {k: float(np.nanmean(fly_seedmean[k])) for k in fly_seedmean.columns} | {"n_flies": int(len(fly_seedmean))}
        syn, syn_ok = synthetic_check(chosen[0]["tau"], chosen[0]["k"], chosen[0]["pol"], chosen[0]["sDE"], chosen[0]["sDP"])
        # no-Ca descriptive for selected params
        noca = eval_batch(test, al, chosen[:1], smooth_in=smooth_in, use_ca=False)[0]
        _f, noca_sm = summarize(noca)
        train_sm = {k: float(np.nanmean([c[k] for c in chosen])) for k in ("gain_slope", "corr_w", "R_mean")}
        res[arm] = dict(chosen=dict(sdp=chosen[0]["sdp"], tau=chosen[0]["tau"], pol=chosen[0]["pol"],
                                    k=[c["k"] for c in chosen], cal_ok=[c["cal_ok"] for c in chosen]),
                        train=train_sm, test=test_sm, synthetic=syn, synthetic_ok=syn_ok,
                        test_noca_seed0=noca_sm, fly_gain=fly_seedmean["gain_slope"].to_dict())
        log(name, arm, "chosen", res[arm]["chosen"], "train", train_sm, "test", {k: test_sm.get(k) for k in ("gain_slope", "corr_w")}, "syn_ok", syn_ok)
    # control comparison: per-fly |gain_slope - data fly gain_slope|
    dg = data_test_fm.set_index("fly")["gain_slope"]
    chem_err = {f: abs(g - dg.get(f, np.nan)) for f, g in res["CHEM"]["fly_gain"].items()}
    comp = {}
    for ctrl in ("UNIFORM", "SWAPPED", "SCRAMBLED"):
        flies = sorted(chem_err)
        ce = [res[ctrl]["fly_gain"].get(f, np.nan) for f in flies]
        comp[ctrl] = boot_abs_err([abs(c - dg.get(f, np.nan)) for c, f in zip(ce, flies)], [chem_err[f] for f in flies])
    c = res["CHEM"]
    gate = bool(np.isfinite(c["test"]["gain_slope"]) and 0.5 <= c["test"]["gain_slope"] <= 2.0
                and np.isfinite(c["test"]["corr_w"]) and c["test"]["corr_w"] > 0 and c["synthetic_ok"])
    return dict(arms=res, control_comparison=comp, gate=gate)


def main():
    rec, h = require_freeze()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    trials, al = v3.load_eb_trials()
    train = [t for t in trials if t["split"] == "train"]
    test = [t for t in trials if t["split"] == "test"]
    ddf = v3.data_rows(trials, al)
    dtr_fm, dtr = summarize(ddf[ddf.split == "train"]); dte_fm, dte = summarize(ddf[ddf.split == "test"])
    log("data train", dtr, "data test", dte)
    data_gs_train = dtr["gain_slope"]
    # data low-pass metric (descriptive)
    lp = []
    for tr in test:
        dec = v1.decode_te_trial(tr, al[tr["fly"]])
        met = metrics_from_theta(tr, dec, dec["theta"], dec["amp"], extra_smooth=True)
        met.update(fly=tr["fly"]); lp.append(met)
    _f, data_lp = summarize(pd.DataFrame(lp), KEYS + ("gain_slope_lp", "corr_w_lp"))
    orc = oracle_eval(test, al)
    oracle = {v: summarize(orc[orc.variant == v], KEYS + ("gain_slope_lp", "corr_w_lp"))[1] for v in ("ca", "noca")}
    log("oracle", oracle)
    primary = run_variant("primary", train, test, al, data_gs_train, dte_fm, smooth_in=False)
    log("PRIMARY gate", primary["gate"])
    secondary = run_variant("smooth_in", train, test, al, data_gs_train, dte_fm, smooth_in=True)
    log("SECONDARY (denoised omega) gate", secondary["gate"])
    summary = dict(prereg_sha=h, freeze=rec, data_train=dtr, data_test=dte, data_test_lowpass=data_lp,
                   oracle_test=oracle, primary=primary, secondary_smooth_in=secondary,
                   stage2_run=False, wall_s=time.time() - t0)
    if primary["gate"]:
        summary["stage2_note"] = "Stage 1 passed: Stage 2 must be run per PREREG §5 (separate script, same freeze)."
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log("wall_s", time.time() - t0)


if __name__ == "__main__":
    main()

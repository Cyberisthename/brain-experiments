#!/usr/bin/env python3
"""Compass v6 official run: fix the measurement step (train-fitted calcium kernel),
metric sanity checks, then score CHEM / UNIFORM / SWAPPED / SCRAMBLED / perfect
integrator on held-out. Stage 2 (female FlyWire v783 wiring) only if Stage 1 passes.
Refuses to run unless PREREG.md is frozen and code hashes match."""
from __future__ import annotations
import os, sys, json, math, time, hashlib
from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CF = HERE.parent
for p in (CF / "scripts", CF / "v3", CF / "v4", CF / "v5"):
    sys.path.insert(0, str(p))
import run_experiment as v1
import run_experiment_v3 as v3
import run_experiment_v4 as v4
import run_experiment_v5 as R5
import model_v5 as M

OUT = Path(os.environ.get("COMPASS_FIT_V6_OUT", str(HERE / "out")))
PREREG, FREEZE, FROZEN = HERE / "PREREG.md", HERE / "PREREG.freeze", HERE / "PREREG.frozen.md"
RNG_ROOT = 20261116
TAU_EFF_GRID = (0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.58, 0.72)
FIT_SCALE_GS, FIT_SCALE_DELAY = 0.10, 0.05
ORACLE_TOL = 0.15
NULL_ABS_MAX = 0.20
N_SHUF = 8
LEVEL = 1 - 0.05 / 3
ARMS = ["CHEM", "UNIFORM", "SWAPPED", "SCRAMBLED"]
FROZEN_DEPS = {"model_v5.py": "42102f71c891c54a3180b6820f859d7819abbe109581eff66d1b48c9bcb45731",
               "run_experiment_v5.py": "cfda332c82fbcb9441d6ae41c0763cf0e9e95ae1030b81ded43e0568099ca0f7"}
KEYS = R5.KEYS
LPK = KEYS + ("gain_slope_lp", "corr_w_lp")
# Stage 2
S2_JSCALE = (0.5, 1.0, 1.5, 2.0)
S2_ARMS = ["REAL_SIGNED", "REAL_UNSIGNED", "DEG", "RANDSIGN"]
S2_SEEDS = list(range(8))
D7_TO_EPG, D7_TO_PEN, D7_OTHER = -1.0, +0.75, -0.5


def log(*a):
    print(*a, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require_freeze():
    for name, h in FROZEN_DEPS.items():
        if sha(CF / "v5" / name) != h:
            raise SystemExit(f"frozen v5 dependency changed: {name}")
    if not FREEZE.exists() or not FROZEN.exists():
        raise SystemExit("v6 PREREG not frozen; refuse to run.")
    rec = FREEZE.read_text()
    kv = dict(l.split(None, 1) for l in rec.strip().splitlines() if " " in l)
    h = sha(PREREG)
    if kv.get("sha256", "").strip() != h or sha(FROZEN) != h:
        raise SystemExit("PREREG hash mismatch")
    if kv.get("code_run_experiment_v6.py", "").strip() != sha(HERE / "run_experiment_v6.py"):
        raise SystemExit("code hash mismatch for run_experiment_v6.py")
    return rec.strip(), h


# ---------------- measurement path ----------------

def kernel(X, dt, tau_eff):
    """Fitted first-order calcium kernel; tau_eff == 0 -> rectified rates (no filter)."""
    if tau_eff <= 1e-9:
        return np.maximum(X, 0.0)
    return R5.ca_filter_batch(X, dt, tau_eff)


def summarize(df, keys=KEYS):
    return R5.summarize(df, keys)


def oracle_rows(trials, al, tau_eff, mode="real", seed=0):
    """Perfect integrator (theta0 + sum omega dt, cosine bump A=0.8) through the kernel.
    mode: real | shuffled (circularly shifted omega, offset U[0.2,0.8]*T) | zero | negated.
    Always scored against the real omega_fly."""
    rows = []
    rng = np.random.default_rng(RNG_ROOT + 7919 * seed)
    for tr in trials:
        dec = v1.decode_te_trial(tr, al[tr["fly"]])
        om = np.nan_to_num(dec["om_fly"], nan=0.0)
        T = len(om)
        if mode == "shuffled":
            off = int(rng.integers(int(0.2 * T), max(int(0.8 * T), int(0.2 * T) + 1)))
            om = np.roll(om, off)
        elif mode == "zero":
            om = np.zeros_like(om)
        elif mode == "negated":
            om = -om
        th0 = v3.theta0_from_trial(tr)
        theta = th0 + np.concatenate([[0.0], np.cumsum(om[1:] * np.diff(tr["t"]))])
        X = M.A0 * np.maximum(0.0, np.cos(M.PHI[None, :] - theta[:, None]))
        C = kernel(X[:, None, :], tr["dt"], tau_eff)[:, 0]
        th, R = M.pva(C)
        met = R5.metrics_from_theta(tr, dec, th, R, extra_smooth=True)
        met.update(fly=tr["fly"], trial=tr["trial"], split=tr["split"])
        rows.append(met)
    return pd.DataFrame(rows)


def fit_kernel(train, al, data_tr):
    rows = []
    for te in TAU_EFF_GRID:
        _fm, sm = summarize(oracle_rows(train, al, te))
        loss = ((sm["gain_slope"] - data_tr["gain_slope"]) / FIT_SCALE_GS) ** 2 + \
               ((sm["delay_s"] - data_tr["delay_s"]) / FIT_SCALE_DELAY) ** 2
        rows.append(dict(tau_eff=te, oracle_gain_slope=sm["gain_slope"], oracle_corr_w=sm["corr_w"],
                         oracle_delay_s=sm["delay_s"], loss=float(loss) if np.isfinite(loss) else 1e18))
    df = pd.DataFrame(rows)
    best = min(rows, key=lambda r: (r["loss"], r["tau_eff"]))
    return best["tau_eff"], df


def eval_batch(trials, al, params, tau_eff, extra_smooth=False):
    rows = [[] for _ in params]
    groups = {}
    for i, p in enumerate(params):
        groups.setdefault(p["tau"], []).append(i)
    for tr in trials:
        dec = v1.decode_te_trial(tr, al[tr["fly"]])
        om = dec["om_fly"]
        th0 = v3.theta0_from_trial(tr)
        for tau, idx in groups.items():
            ps = [params[i] for i in idx]
            X = M.simulate_batch(om, tr["dt"], np.array([p["tau"] for p in ps]), np.array([p["k"] for p in ps]),
                                 np.array([float(p["pol"]) for p in ps]), np.stack([p["sDE"] for p in ps]),
                                 np.stack([p["sDP"] for p in ps]), theta0=th0)
            C = kernel(X, tr["dt"], tau_eff)
            for j, i in enumerate(idx):
                th, R = M.pva(C[:, j])
                met = R5.metrics_from_theta(tr, dec, th, R, extra_smooth)
                met.update(fly=tr["fly"], trial=tr["trial"], split=tr["split"])
                rows[i].append(met)
    return [pd.DataFrame(r) for r in rows]


def boot(err_ctrl, err_chem):
    return R5.boot_abs_err(err_ctrl, err_chem, n=1000, seed=RNG_ROOT, level=LEVEL)


# ---------------- Stage 1 ----------------

def run_stage1(train, test, al, tau_eff, data_gs_train, dte_fm):
    res = {}
    for arm in ARMS:
        cand = []
        for sdp, seed in R5.arm_configs(arm):
            sDE, sDP = R5.signs_for(arm, sdp if sdp is not None else 0.0, seed)
            for tau in R5.TAU_GRID:
                cal = R5.calibrate_k(tau, sDE, sDP)
                _syn, syn_screen = R5.synthetic_check_rate_only(tau, cal["k"], sDE, sDP)
                for pol in R5.P_GRID:
                    cand.append(dict(arm=arm, sdp=sdp, seed=seed, tau=tau, pol=pol, sDE=sDE, sDP=sDP,
                                     syn_screen=syn_screen, **cal))
        log(arm, "candidates", len(cand), "cal_ok", sum(c["cal_ok"] for c in cand))
        dfs = eval_batch(train, al, cand, tau_eff)
        grid = []
        for c, df in zip(cand, dfs):
            _fm, sm = summarize(df)
            c.update(sm)
            grid.append({k: c[k] for k in ("arm", "sdp", "seed", "tau", "pol", "k", "cal_gain", "cal_R", "cal_ok",
                                           "syn_screen", "gain_slope", "corr_w", "R_mean")})
        pd.DataFrame(grid).to_csv(OUT / f"stage1_{arm}_train_grid.csv", index=False)
        if arm == "SCRAMBLED":
            agg = pd.DataFrame(grid).groupby(["sdp", "tau", "pol"], dropna=False).agg(
                {"gain_slope": "mean", "corr_w": "mean", "syn_screen": "all"}).reset_index()
            choices = [dict(sdp=r.sdp, tau=r.tau, pol=int(r.pol), gain_slope=r.gain_slope, corr_w=r.corr_w,
                            syn_screen=bool(r.syn_screen)) for r in agg.itertuples()]
            ch = R5.select(choices, data_gs_train)
            chosen = [c for c in cand if c["sdp"] == ch["sdp"] and c["tau"] == ch["tau"] and c["pol"] == ch["pol"]]
        else:
            chosen = [R5.select(cand, data_gs_train)]
        tdfs = eval_batch(test, al, chosen, tau_eff, extra_smooth=True)
        tabs = []
        for c, df in zip(chosen, tdfs):
            fm, _ = summarize(df, LPK)
            fm["seed"] = c["seed"]; tabs.append(fm)
        fmall = pd.concat(tabs)
        fmall.to_csv(OUT / f"stage1_{arm}_test_fly_means.csv", index=False)
        fsm = fmall.groupby("fly")[[k for k in LPK if k in fmall.columns]].mean()
        test_sm = {k: float(np.nanmean(fsm[k])) for k in fsm.columns} | {"n_flies": int(len(fsm))}
        seed_gs = [float(np.nanmean(t["gain_slope"])) for t in tabs]
        syn, syn_ok = R5.synthetic_check(chosen[0]["tau"], chosen[0]["k"], chosen[0]["pol"], chosen[0]["sDE"], chosen[0]["sDP"])
        train_sm = {k: float(np.nanmean([c[k] for c in chosen])) for k in ("gain_slope", "corr_w", "R_mean")}
        res[arm] = dict(chosen=dict(sdp=chosen[0]["sdp"], tau=chosen[0]["tau"], pol=chosen[0]["pol"],
                                    k=[c["k"] for c in chosen], cal_ok=[c["cal_ok"] for c in chosen]),
                        train=train_sm, test=test_sm, seed_gain_slopes=seed_gs, synthetic=syn, synthetic_ok=syn_ok,
                        fly_gain=fsm["gain_slope"].to_dict())
        log(arm, "chosen", res[arm]["chosen"], "train", train_sm, "test",
            {k: test_sm.get(k) for k in ("gain_slope", "corr_w", "R_mean")}, "syn_ok", syn_ok)
    return res


# ---------------- Stage 2 (female FlyWire v783) ----------------

def load_core_v6(sex="female"):
    z = np.load(CF / "data" / f"{sex}_compass_prob.npz", allow_pickle=True)
    types = np.asarray(z["types"]).astype(str)
    labels = np.asarray(z["nt_label"]).astype(str)
    conf = np.nan_to_num(z["nt_conf"].astype(float), nan=0.0)
    base = np.array([v3.v3_sign(l, c) for l, c in zip(labels, conf)], float)
    pre = z["pre"].astype(int); post = z["post"].astype(int); count = z["count"].astype(float)
    esign = base[pre].copy()
    d7 = types[pre] == "Delta7"
    tpost = types[post]
    is_epg = np.isin(tpost, ["EPG", "EPGt"])
    is_pen = np.isin(tpost, ["PEN_a(PEN1)", "PEN_b(PEN2)"])
    esign[d7 & is_epg] = D7_TO_EPG * conf[pre][d7 & is_epg]
    esign[d7 & is_pen] = D7_TO_PEN * conf[pre][d7 & is_pen]
    esign[d7 & ~is_epg & ~is_pen] = D7_OTHER * conf[pre][d7 & ~is_epg & ~is_pen]
    w_signed = count * esign
    N = len(types)
    W_s = np.zeros((N, N)); W_u = np.zeros((N, N))
    np.add.at(W_s, (post, pre), w_signed); np.add.at(W_u, (post, pre), count)
    W_s, r_s = v3.spectral_scale(W_s); W_u, r_u = v3.spectral_scale(W_u)
    phi = z["phi"].astype(float)
    epg = z["epg_mask"].astype(bool) & np.isfinite(phi)
    node_sign = base.copy(); node_sign[types == "Delta7"] = -np.abs(node_sign[types == "Delta7"])
    return dict(W_signed=W_s, W_unsigned=W_u, pre=pre, post=post, count=count, w_signed=w_signed,
                signs=node_sign, phi=phi, epg=epg, types=types, epg_idx=np.where(epg)[0],
                n_d7_epg=int((d7 & is_epg).sum()), n_d7_pen=int((d7 & is_pen).sum()), sex=sex)


def s2_eval(trials, al, W, b, core, tau_n, pol, tau_eff):
    rows = []
    for tr in trials:
        dec = v1.decode_te_trial(tr, al[tr["fly"]])
        th, R = v4.simulate_core(W, b, core, dec["om_fly"], tr["dt"], tau_n, pol, tau_eff,
                                 theta0=v3.theta0_from_trial(tr))
        met = R5.metrics_from_theta(tr, dec, th, R)
        met.update(fly=tr["fly"], trial=tr["trial"], split=tr["split"])
        rows.append(met)
    df = pd.DataFrame(rows)
    fm = v4.fly_means(df)
    sm = v4.summary_from_fm(fm)
    sm["Q"] = v4.Q_from_summary(sm)
    return fm, sm


def run_stage2(train, test, al, tau_eff, chem):
    core = load_core_v6("female")
    tau_n, pol = float(chem["tau"]), int(chem["pol"])
    block = dict(sex="female", source="FlyWire v783", tau_n=tau_n, pol=pol, tau_eff=tau_eff,
                 n_d7_epg_edges=core["n_d7_epg"], n_d7_pen_edges=core["n_d7_pen"], arms={}, comparisons={})
    fly_Q = {}
    for arm in S2_ARMS:
        sel = []
        for j in S2_JSCALE:
            W, b = v4.build_arm(core, arm, 0, j)
            _fm, sm = s2_eval(train, al, W, b, core, tau_n, pol, tau_eff)
            r = dict(tau_n=tau_n, j_scale=j, pol=pol, **sm); sel.append(r)
        pick = v4.select_grid_stage2(sel)
        pd.DataFrame(sel).to_csv(OUT / f"stage2_{arm}_train_grid.csv", index=False)
        fms, noise = [], []
        for seed in S2_SEEDS:
            W, b = v4.build_arm(core, arm, seed, pick["j_scale"])
            fm, _sm = s2_eval(test, al, W, b, core, tau_n, pol, tau_eff)
            fm = fm.copy(); fm["seed"] = seed; fms.append(fm)
            noise.append(v4.noise_probe_core(W, b, core, tau_n, pol, seed))
        fmc = pd.concat(fms, ignore_index=True)
        fsm = fmc.groupby("fly")[["gain_slope", "corr_w", "gain", "rms_w", "delay_s", "tau_amp", "drift_dark", "R_mean"]].mean()
        fsm.to_csv(OUT / f"stage2_{arm}_test_fly_seedmean.csv")
        smm = v4.summary_from_fm(fsm.reset_index()); smm["Q"] = v4.Q_from_summary(smm)
        fly_Q[arm] = {f: v4.Q_from_fly(r) for f, r in fsm.iterrows()}
        block["arms"][arm] = dict(j_scale=pick["j_scale"], train_selected=pick, test_seedmean=smm,
                                  noise_R_mean_omega0=float(np.nanmean([n["omega_0"]["R_mean"] for n in noise])))
        log("S2", arm, "j", pick["j_scale"], "Q", smm["Q"], "R", smm["R_mean"], "gs", smm["gain_slope"])
    sig = block["arms"]["REAL_SIGNED"]
    path_ok = bool(np.isfinite(sig["test_seedmean"]["R_mean"]) and sig["test_seedmean"]["R_mean"] > v4.R_PATH_MIN
                   and np.isfinite(sig["noise_R_mean_omega0"]) and sig["noise_R_mean_omega0"] > v4.R_PATH_MIN)
    flies = sorted(fly_Q["REAL_SIGNED"])
    qs = np.array([fly_Q["REAL_SIGNED"][f] for f in flies])
    allb = True
    for ctrl in ("REAL_UNSIGNED", "DEG", "RANDSIGN"):
        qc = np.array([fly_Q[ctrl].get(f, np.nan) for f in flies])
        b_ = v3.bootstrap_diff(qc, qs, n=1000, seed=RNG_ROOT, level=LEVEL)
        block["comparisons"][ctrl] = b_
        allb &= bool(b_.get("signed_better"))
    block["pathology_ok"] = path_ok
    block["win"] = bool(path_ok and allb)
    return block


# ---------------- main ----------------

def main():
    rec, h = require_freeze()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    trials, al = v3.load_eb_trials()
    train = [t for t in trials if t["split"] == "train"]
    test = [t for t in trials if t["split"] == "test"]
    ddf = v3.data_rows(trials, al)
    dtr_fm, dtr = summarize(ddf[ddf.split == "train"])
    dte_fm, dte = summarize(ddf[ddf.split == "test"])
    lp = []
    for tr in test:
        dec = v1.decode_te_trial(tr, al[tr["fly"]])
        met = R5.metrics_from_theta(tr, dec, dec["theta"], dec["amp"], extra_smooth=True)
        met.update(fly=tr["fly"]); lp.append(met)
    _f, dte_lp = summarize(pd.DataFrame(lp), LPK)
    log("data train", dtr, "data test", dte)

    # 1) fit kernel on TRAIN only
    tau_eff, fitdf = fit_kernel(train, al, dtr)
    fitdf.to_csv(OUT / "kernel_fit_train.csv", index=False)
    log("fitted tau_eff", tau_eff)

    # 2) metric sanity on held-out (preregistered)
    orc_fm, orc = summarize(oracle_rows(test, al, tau_eff), LPK)
    orc_fm.to_csv(OUT / "oracle_test_fly_means.csv", index=False)
    _o, orc_tr = summarize(oracle_rows(train, al, tau_eff))
    shuf = [summarize(oracle_rows(test, al, tau_eff, "shuffled", s))[1] for s in range(N_SHUF)]
    shuf_gs = [s["gain_slope"] for s in shuf]
    zero = summarize(oracle_rows(test, al, tau_eff, "zero"))[1]
    neg = summarize(oracle_rows(test, al, tau_eff, "negated"))[1]
    g0 = lambda x: x if np.isfinite(x) else 0.0  # stationary bump -> omega_bump = 0 -> slope 0
    S1 = bool(0.5 <= orc["gain_slope"] <= 2.0 and abs(orc["gain_slope"] - dte["gain_slope"]) <= ORACLE_TOL and orc["corr_w"] > 0)
    S2 = bool(abs(float(np.mean(shuf_gs))) < NULL_ABS_MAX and all(g < 0.5 for g in shuf_gs))
    S3 = bool(abs(g0(zero["gain_slope"])) < NULL_ABS_MAX)
    S4 = bool(np.isfinite(neg["gain_slope"]) and neg["gain_slope"] < 0)
    sanity = dict(S1_oracle_near_data=S1, S2_shuffled_fails=S2, S3_zero_fails=S3, S4_negated_negative=S4,
                  oracle_test=orc, oracle_train=orc_tr, shuffled_seed_gain_slopes=shuf_gs,
                  shuffled_mean_corr_w=float(np.mean([s["corr_w"] for s in shuf])),
                  zero_test=zero, negated_test=neg, valid=bool(S1 and S2 and S3 and S4))
    log("SANITY", {k: sanity[k] for k in ("S1_oracle_near_data", "S2_shuffled_fails", "S3_zero_fails", "S4_negated_negative", "valid")},
        "oracle", orc["gain_slope"], orc["corr_w"], "shuf", shuf_gs, "neg", neg["gain_slope"])

    # 3) Stage 1 arms (selection on train with the fitted kernel)
    res = run_stage1(train, test, al, tau_eff, dtr["gain_slope"], dte_fm)
    dg = dte_fm.set_index("fly")["gain_slope"]
    flies = sorted(res["CHEM"]["fly_gain"])
    err = lambda d: [abs(d.get(f, np.nan) - dg.get(f, np.nan)) for f in flies]
    chem_err = err(res["CHEM"]["fly_gain"])
    comp = {c: boot(err(res[c]["fly_gain"]), chem_err) for c in ("UNIFORM", "SWAPPED", "SCRAMBLED")}
    oracle_fly = orc_fm.set_index("fly")["gain_slope"].to_dict()
    comp["ORACLE_descriptive"] = boot(err(oracle_fly), chem_err)
    c = res["CHEM"]
    base_gate = bool(np.isfinite(c["test"]["gain_slope"]) and 0.5 <= c["test"]["gain_slope"] <= 2.0
                     and c["test"]["corr_w"] > 0 and c["synthetic_ok"])
    beats = bool(comp["SWAPPED"]["chem_better"] and comp["SCRAMBLED"]["chem_better"])
    gate = bool(sanity["valid"] and base_gate and beats)
    log("GATE", gate, "metric_valid", sanity["valid"], "chem window", base_gate, "beats swapped+scrambled", beats)

    summary = dict(prereg_sha=h, freeze=rec, tau_eff=tau_eff, data_train=dtr, data_test=dte, data_test_lowpass=dte_lp,
                   sanity=sanity, stage1=res, control_comparison=comp, chem_window=base_gate,
                   chem_beats_swapped_scrambled=beats, gate=gate, stage2_run=False)
    if gate:
        log("Stage 1 passed -> Stage 2 (female FlyWire v783)")
        summary["stage2"] = run_stage2(train, test, al, tau_eff, c["chosen"])
        summary["stage2_run"] = True
    summary["wall_s"] = time.time() - t0
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log("wall_s", summary["wall_s"])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""v2: hand-built P-EN->EPG one-column offset + sanity-gate ring.

Must be run only after PREREG_AMENDMENT_v2.md is frozen.
Reuses v1 data loaders and official metrics; does not modify v1 out/.
"""
from __future__ import annotations
import os, sys, json, math, time
from pathlib import Path
from collections import defaultdict

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment as v1

OUT = Path(os.environ.get("COMPASS_FIT_V2_OUT", str(HERE / "out_v2")))
PREREG = HERE / "PREREG_AMENDMENT_v2.md"
FREEZE = HERE / "PREREG_AMENDMENT_v2.freeze"

# locked amendment parameters
N_GLOM = 8
DELTA = 2.0 * math.pi / N_GLOM
A0 = 0.8
GABS_GRID = (1.0, 2.0, 4.0, 6.0, 8.0)
TAU_GRID = v1.TAU_GRID
P_GRID = v1.P_GRID
RING_N = 16
RING_JEE = 2.5
RING_WE = 0.5
RING_JIE = 0.8
RING_TAU = 0.15
RING_G = 6.0
RING_P = 1
RING_SHIFT = 2
INIT_TYPES = {"EPG", "EPGt", "PEG", "PEN_a(PEN1)", "PEN_b(PEN2)"}


def require_freeze():
    if not FREEZE.exists():
        raise SystemExit("PREREG_AMENDMENT_v2.freeze is missing; refuse to run.")
    text = PREREG.read_bytes()
    h = __import__("hashlib").sha256(text).hexdigest()
    rec = FREEZE.read_text().strip()
    expect = None
    for line in rec.splitlines():
        if line.startswith("sha256"):
            expect = line.split()[1]
    if expect != h:
        raise SystemExit(f"amendment hash mismatch: file {h} vs freeze {expect}")
    frozen = HERE / "PREREG_AMENDMENT_v2.frozen.md"
    if frozen.exists():
        h2 = __import__("hashlib").sha256(frozen.read_bytes()).hexdigest()
        if h2 != h:
            raise SystemExit("PREREG_AMENDMENT_v2.frozen.md does not match PREREG_AMENDMENT_v2.md")
    return rec


def column_index(phi):
    k = np.rint(np.asarray(phi, float) / DELTA).astype(int) % N_GLOM
    return k


def prepare_core(core):
    """Add column indices and linear maps for the shift drive. Does not change W.

    I_shift is exactly g_ω · (L · ā_{k-1} + R · ā_{k+1}) on EPG, implemented
    as I = L (W_L @ relu(x_EPG)) + R (W_R @ relu(x_EPG)).
    """
    c = dict(core)
    phi = c["phi"]
    epg = c["epg"] & np.isfinite(phi)
    types = c["types"].astype(str)
    init = np.isin(types, list(INIT_TYPES)) & np.isfinite(phi)
    c["epg_ok"] = epg
    c["init_mask"] = init
    c["k_epg"] = column_index(phi[epg])
    c["epg_idx"] = np.where(epg)[0]
    n_epg = int(c["epg_idx"].size)
    N = int(phi.shape[0])
    k = c["k_epg"]
    counts = np.bincount(k, minlength=N_GLOM).astype(float)
    M = np.zeros((N_GLOM, n_epg))
    for j, col in enumerate(k):
        if counts[col] > 0:
            M[int(col), j] = 1.0 / counts[col]
    WL = np.zeros((N, n_epg))
    WR = np.zeros((N, n_epg))
    for j, i in enumerate(c["epg_idx"]):
        col = int(k[j])
        WL[i, :] = M[(col - 1) % N_GLOM]
        WR[i, :] = M[(col + 1) % N_GLOM]
    c["W_shift_L"] = WL
    c["W_shift_R"] = WR
    return c


def theta0_from_trial(tr):
    ang = tr["angle"]
    m = np.isfinite(ang)
    if not m.any():
        return 0.0
    return float(ang[np.argmax(m)])


def theta0_from_cue(cue):
    m = np.isfinite(cue)
    if not m.any():
        return 0.0
    return float(cue[np.argmax(m)])


def initial_state(core, theta0):
    N = core["phi"].shape[0]
    x = np.zeros(N)
    m = core["init_mask"]
    x[m] = A0 * np.maximum(0.0, np.cos(core["phi"][m] - theta0))
    return x


def shift_current(x, omega, g_w, pol, core):
    if not np.isfinite(omega) or g_w == 0.0:
        return np.zeros(x.shape[0])
    L = g_w * max(pol * omega, 0.0)
    R = g_w * max(-pol * omega, 0.0)
    if L == 0.0 and R == 0.0:
        return np.zeros(x.shape[0])
    a = np.maximum(x[core["epg_idx"]], 0.0)
    return L * (core["W_shift_L"] @ a) + R * (core["W_shift_R"] @ a)


def simulate(W, b, core, omega, dt, tau_n, g_w, pol, tau_ca_s, cue=None, cue_amp=None, theta0=0.0):
    N = W.shape[0]
    T = len(omega)
    alpha = 1.0 - math.exp(-dt / tau_n)
    om = np.nan_to_num(np.asarray(omega, float), nan=0.0)
    cue_term = np.zeros((T, N))
    if cue is not None:
        A = 1.0 if cue_amp is None else np.asarray(cue_amp)
        if np.ndim(A) == 0:
            A = np.full(T, float(A))
        uc0 = A * np.cos(cue) * v1.G_CUE
        uc1 = A * np.sin(cue) * v1.G_CUE
        phi = np.where(np.isfinite(core["phi"]), core["phi"], 0.0)
        we0 = np.where(core["epg"], np.cos(phi), 0.0)
        we1 = np.where(core["epg"], np.sin(phi), 0.0)
        cue_term = uc0[:, None] * we0[None, :] + uc1[:, None] * we1[None, :]
    x = initial_state(core, theta0)
    X = np.empty((T, N))
    for t in range(T):
        I = shift_current(x, om[t], g_w, pol, core)
        h = W @ x + I + cue_term[t] + b
        x = (1.0 - alpha) * x + alpha * np.tanh(h)
        X[t] = x
    C = v1.calcium_filter(X, dt, tau_ca_s)
    epg_idx = core["epg_idx"]
    th, R = v1.pva(C[:, epg_idx], core["phi"][epg_idx])
    return th, R


def drift_dark_of(dec):
    use = (~dec["excl"]) & np.isfinite(dec["om_fly"]) & np.isfinite(dec["om_bump"])
    quiet = use & (np.abs(dec["om_fly"]) <= v1.TURN_TH)
    if int(quiet.sum()) < 5:
        return float("nan")
    return float(np.mean(np.abs(dec["om_bump"][quiet])))


def attach_drift(met, dec):
    met = dict(met)
    met["drift_dark"] = drift_dark_of(dec)
    return met


def model_metrics_for_trial(tr, align, W, b, core, tau_n, g_w, pol):
    dec_data = v1.decode_te_trial(tr, align)
    ind = tr["cmap"]["epg_indicator"]
    if ind not in v1.HALF_LIFE:
        ind = "GCaMP6f"
    theta0 = theta0_from_trial(tr)
    th, R = simulate(W, b, core, dec_data["om_fly"], tr["dt"], tau_n, g_w, pol,
                     v1.tau_ca(ind), theta0=theta0)
    om_bump = v1.omega_from_angle(th, tr["t"])
    dec_m = dict(t=tr["t"], angle=tr["angle"], theta=th, amp=R,
                 om_fly=dec_data["om_fly"], om_bump=om_bump,
                 excl=dec_data["excl"], dt=tr["dt"])
    return attach_drift(v1.trial_metrics(dec_m), dec_m)


def fly_mean(rows, keys=("rms_w", "delay_s", "tau_amp", "corr_w", "gain", "drift_dark")):
    return v1.fly_mean(rows, keys=keys)


# -------------------- hand-built ring --------------------

def build_ring_W():
    n = RING_N
    phi = 2.0 * math.pi * np.arange(n) / n
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            W[i, j] += RING_JEE * math.exp((math.cos(phi[i] - phi[j]) - 1.0) / RING_WE)
        W[i, :] -= RING_JIE
    return W, phi


def simulate_ring(omega, dt, tau_n, g_w, pol, tau_ca_s, theta0=0.0):
    W, phi = build_ring_W()
    n = RING_N
    T = len(omega)
    alpha = 1.0 - math.exp(-dt / tau_n)
    om = np.nan_to_num(np.asarray(omega, float), nan=0.0)
    x = A0 * np.maximum(0.0, np.cos(phi - theta0))
    X = np.empty((T, n))
    for t in range(T):
        a = np.maximum(x, 0.0)
        o = om[t]
        L = g_w * max(pol * o, 0.0)
        R = g_w * max(-pol * o, 0.0)
        I = L * np.roll(a, RING_SHIFT) + R * np.roll(a, -RING_SHIFT)
        x = (1.0 - alpha) * x + alpha * np.tanh(W @ x + I)
        X[t] = x
    C = v1.calcium_filter(X, dt, tau_ca_s)
    th, R = v1.pva(C, phi)
    thr, Rr = v1.pva(np.maximum(X, 0.0), phi)
    return th, R, thr, Rr


def ring_metrics_for_trial(tr, align):
    dec_data = v1.decode_te_trial(tr, align)
    ind = tr["cmap"]["epg_indicator"]
    if ind not in v1.HALF_LIFE:
        ind = "GCaMP6f"
    theta0 = theta0_from_trial(tr)
    th, R, _, _ = simulate_ring(dec_data["om_fly"], tr["dt"], RING_TAU, RING_G, RING_P,
                                v1.tau_ca(ind), theta0=theta0)
    om_bump = v1.omega_from_angle(th, tr["t"])
    dec_m = dict(t=tr["t"], angle=tr["angle"], theta=th, amp=R,
                 om_fly=dec_data["om_fly"], om_bump=om_bump,
                 excl=dec_data["excl"], dt=tr["dt"])
    return attach_drift(v1.trial_metrics(dec_m), dec_m)


def synthetic_ring_gate():
    """Locked synthetic check: 20 s, ω=+1, dt=0.092, no calcium, burn 3 s."""
    dt = 0.092
    T = int(20.0 / dt)
    t = np.arange(T) * dt
    om = np.full(T, 1.0)
    th, _, thr, Rr = simulate_ring(om, dt, RING_TAU, RING_G, RING_P, tau_ca_s=1e-6, theta0=0.0)
    om_b = v1.omega_from_angle(thr, t)
    m = np.isfinite(om_b) & (t > 3.0)
    gain = float(np.mean(np.abs(om_b[m])) / (np.mean(np.abs(om[m])) + 1e-12)) if m.sum() else float("nan")
    Rmean = float(Rr[t > 3.0].mean())
    passed = (0.5 <= gain <= 2.0) and (Rmean > 0.3)
    return dict(gain=gain, R_mean=Rmean, passed=bool(passed), dt=dt, T_s=20.0, omega=1.0)


def data_fly_table(te_trials, alignments):
    rows = []
    for tr in te_trials:
        if tr["cond"] != "Dark":
            continue
        key = (tr["region"], tr["fly"])
        dec = v1.decode_te_trial(tr, alignments[key])
        met = attach_drift(v1.trial_metrics(dec), dec)
        met.update(region=tr["region"], fly=tr["fly"], trial=tr["trial"],
                   split=tr["split"], dt=tr["dt"], n_frames=len(tr["t"]),
                   epg_indicator=tr["cmap"]["epg_indicator"],
                   align_R=alignments[key]["resultant"])
        rows.append(met)
    return pd.DataFrame(rows)


def write_results(summary, fly_df, d289_df, tf, d289m, freeze, ring_train, ring_test, syn):
    lines = []
    lines.append("# RESULTS_v2: Compass bump update (hand-built P-EN→EPG one-column offset)")
    lines.append("")
    lines.append("One-shot run after freezing `PREREG_AMENDMENT_v2.md`. v1 RESULTS.md was not changed.")
    lines.append(f"- Freeze: `{freeze}`.")
    lines.append(f"- Wall time: {summary['wall_s']:.1f} s. No parameters were changed after looking at test numbers.")
    lines.append("")
    gate = summary["sanity_gate_passed"]
    lines.append("## Sanity gate (hand-built ring attractor)")
    lines.append(f"- Synthetic const ω=+1 gain={syn['gain']:.4f}, R_mean={syn['R_mean']:.4f}, passed={syn['passed']}")
    lines.append(f"- TE train Dark fly-mean gain={ring_train['gain']:.4f} (required [0.5, 2]), n_flies={ring_train['n']}, passed={ring_train['passed']}")
    lines.append(f"- TE train companions: RMS_ω={ring_train['rms_w']:.4f}, drift_dark={ring_train['drift_dark']:.4f}, delay={ring_train['delay_s']:.4f}, tau_amp={ring_train['tau_amp']:.4f}")
    lines.append(f"- TE test Dark fly-mean gain={ring_test['gain']:.4f} (descriptive, not the gate)")
    lines.append(f"- Gate passed: {gate}")
    lines.append("")
    if not gate:
        v = "MODEL BUG, not a wiring result: the hand-built ring attractor failed the locked sanity gate (gain 0.5–2 on train Dark and/or the synthetic check). Arm rankings below are reported but cannot support a connectome claim."
    elif summary["official_real_signed_win"]:
        v = "The sanity gate passed. The male REAL-signed arm was closer to held-out Turner-Evans Dark update error than unsigned, DEG, ER, and random-sign controls, and was not an order of magnitude off the data. Read the numbers below before treating this as a complete fix."
    else:
        v = "The sanity gate passed, so the integrator itself can track heading. We still cannot claim that probability-weighted REAL wiring plus the hand-built P-EN offset beats the locked controls on the official held-out test. See the primary endpoint and the caveats in the v1 prereg §6 and amendment §3."
    lines.append(f"**Verdict, in plain language:** {v}")
    lines.append("")
    lines.append("## Data (held-out TE Dark fly means)")
    testd = fly_df[fly_df["split"] == "test"].copy()
    cols = [c for c in ["region", "fly", "rms_w", "corr_w", "gain", "delay_s", "tau_amp", "drift_dark", "align_R"] if c in testd.columns]
    lines.append(testd[cols].to_string(index=False))
    lines.append("")
    lines.append("## 000289 data τ_amp")
    lines.append(d289_df.to_string(index=False))
    lines.append("")
    lines.append("## Chosen train parameters (seed 0)")
    for k, val in summary["chosen"].items():
        lines.append(f"- {k}: τ_n={val['tau_n']} s, g_ω={val['g_w']}, p={val['pol']}, train L={val['L']}")
    lines.append("")
    lines.append("## Primary endpoint (male, seed-mean |RMS_ω,model − RMS_ω,data| on held-out flies)")
    E = summary["E"]["rms_w"]["E"]
    for arm, e in E.items():
        lines.append(f"- {arm}: E = {e}")
    for arm, boot in summary["E"]["rms_w"]["comparisons"].items():
        lines.append(f"- E({arm}) − E(REAL_SIGNED): {boot['diff']:.4f} (95% CI {boot['lo']:.4f} to {boot['hi']:.4f}, n={boot['n']})")
    lines.append(f"- Official win: {summary['official_real_signed_win']} (gate={gate}, primary all-control CI test and not 10× off; frozenish/off-by-10×={summary['frozenish_or_off_by_10x']})")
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
        cols = [c for c in ["rms_w", "corr_w", "gain", "delay_s", "tau_amp", "drift_dark"] if c in off.columns]
        g = off.groupby("arm")[cols].mean()
        lines.append(g.to_string())
    lines.append("")
    lines.append("## Files")
    lines.append("See `out_v2/` in this folder: `summary.json`, `train_grid.csv`, `test_fly_metrics.csv`, `te_data_fly_metrics.csv`, `ring_metrics.csv`, `run.log`.")
    text = "\n".join(lines) + "\n"
    (OUT / "RESULTS_v2.md").write_text(text)
    (HERE / "RESULTS_v2.md").write_text(text)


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
    syn = synthetic_ring_gate()
    log("synthetic ring gate", syn)

    log("loading TE")
    te = v1.load_te_trials()
    log("n trials loaded", len(te), "dark", sum(tr["cond"] == "Dark" for tr in te))
    alignments = {}
    for region, flies in v1.TE_SPLIT.items():
        for split in ("train", "test"):
            for fly in flies[split]:
                sub = [tr for tr in te if tr["region"] == region and tr["fly"] == fly]
                alignments[(region, fly)] = v1.fly_alignment(sub)
    data_df = data_fly_table(te, alignments)
    data_df.to_csv(OUT / "te_data_trial_metrics.csv", index=False)
    fly_rows = []
    for (region, fly), g in data_df.groupby(["region", "fly"]):
        split = g["split"].iloc[0]
        fm = fly_mean(g.to_dict("records"))
        fm.update(region=region, fly=fly, split=split, align_R=float(g["align_R"].iloc[0]))
        fly_rows.append(fm)
    fly_df = pd.DataFrame(fly_rows)
    fly_df.to_csv(OUT / "te_data_fly_metrics.csv", index=False)
    log("TE data fly metrics:\n", fly_df.to_string(index=False))

    log("loading 000289")
    d289 = v1.load_d289()
    d289_rows = []
    d289_dec = {}
    for ses in d289:
        dec = v1.decode_d289(ses)
        d289_dec[ses["subject"]] = (ses, dec)
        d289_rows.append(dict(subject=ses["subject"],
                              split="train" if ses["subject"] in v1.D289_TRAIN else "test",
                              tau_amp=dec["tau_amp"], censored=dec["tau_amp_censored"],
                              pb_resultant=dec["pb_resultant"]))
    d289_df = pd.DataFrame(d289_rows)
    d289_df.to_csv(OUT / "d289_data_metrics.csv", index=False)
    log("000289 data:\n", d289_df.to_string(index=False))

    tr_flies = fly_df[fly_df["split"] == "train"]
    sd = dict(
        rms_w=v1.sd_or_none(tr_flies["rms_w"]),
        tau_amp=v1.sd_or_none(tr_flies["tau_amp"]),
        delay_s=v1.sd_or_none(tr_flies["delay_s"]),
        d289_tau=v1.sd_or_none(d289_df[d289_df["split"] == "train"]["tau_amp"]),
    )
    (OUT / "train_data_sd.json").write_text(json.dumps(sd, indent=2))
    log("train sds", sd)

    cores = {sex: prepare_core(v1.load_core(sex)) for sex in v1.SEXES}
    for sex, c in cores.items():
        log(sex, "N", c["W_signed"].shape[0], "EPG_ok", int(c["epg_ok"].sum()),
            "init", int(c["init_mask"].sum()), "cols", {int(k): int((c["k_epg"] == k).sum()) for k in range(N_GLOM)})

    te_dark = [tr for tr in te if tr["cond"] == "Dark"]
    train_trials = [tr for tr in te_dark if tr["split"] == "train"]
    test_trials = [tr for tr in te_dark if tr["split"] == "test"]

    # sanity gate on train (and descriptive test)
    def eval_ring(trials, split_name):
        rows = []
        for tr in trials:
            met = ring_metrics_for_trial(tr, alignments[(tr["region"], tr["fly"])])
            met.update(region=tr["region"], fly=tr["fly"], trial=tr["trial"], split=split_name)
            rows.append(met)
        fmeans = []
        by = defaultdict(list)
        for r in rows:
            by[(r["region"], r["fly"])].append(r)
        for k, rs in by.items():
            fm = fly_mean(rs)
            fm.update(region=k[0], fly=k[1], split=split_name, model="RING")
            fmeans.append(fm)
        gvals = [f["gain"] for f in fmeans if np.isfinite(f.get("gain", np.nan))]
        mean_gain = float(np.mean(gvals)) if gvals else float("nan")
        def mkey(key):
            vs = [f[key] for f in fmeans if np.isfinite(f.get(key, np.nan))]
            return float(np.mean(vs)) if vs else float("nan")
        out = dict(gain=mean_gain, n=len(gvals),
                   rms_w=mkey("rms_w"), drift_dark=mkey("drift_dark"),
                   delay_s=mkey("delay_s"), tau_amp=mkey("tau_amp"),
                   corr_w=mkey("corr_w"),
                   passed=bool(np.isfinite(mean_gain) and 0.5 <= mean_gain <= 2.0))
        return rows, fmeans, out

    log("evaluating sanity-gate ring on TE train/test Dark")
    ring_tr_rows, ring_tr_fm, ring_train = eval_ring(train_trials, "train")
    ring_te_rows, ring_te_fm, ring_test = eval_ring(test_trials, "test")
    ring_train["passed"] = bool(ring_train["passed"] and syn["passed"])
    # gate uses train gain in [0.5,2] AND synthetic pass; ring_train.passed already has train gain; AND syn below
    gate_passed = bool(syn["passed"] and (0.5 <= ring_train["gain"] <= 2.0 if np.isfinite(ring_train["gain"]) else False))
    ring_train["passed"] = gate_passed
    log("RING train", ring_train)
    log("RING test (descriptive)", ring_test)
    pd.DataFrame(ring_tr_fm + ring_te_fm).to_csv(OUT / "ring_metrics.csv", index=False)
    if not gate_passed:
        log("SANITY GATE FAILED — arm rankings will be reported as a model bug, not a wiring result")

    def evaluate_arm_on_trials(sex, arm, seed, tau_n, g_w, pol, trials, also_d289_subjects=None):
        W, b = v1.build_arm(cores[sex], arm, seed)
        per_trial = []
        for tr in trials:
            met = model_metrics_for_trial(tr, alignments[(tr["region"], tr["fly"])],
                                          W, b, cores[sex], tau_n, g_w, pol)
            met.update(region=tr["region"], fly=tr["fly"], trial=tr["trial"], split=tr["split"])
            per_trial.append(met)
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
                T = len(ses["t"])
                omega = np.zeros(T)
                amp = np.zeros(T)
                for st, en, c in zip(ses["trial_start"], ses["trial_stop"], ses["cue_contrast"]):
                    amp[(ses["t"] >= st) & (ses["t"] < en)] = v1.A_MAP.get(int(c), 0.0)
                th0 = theta0_from_cue(ses["cue"])
                th, R = simulate(W, b, cores[sex], omega, 0.1, tau_n, 0.0, 1,
                                 v1.tau_ca("GCaMP7f"), cue=ses["cue"], cue_amp=amp, theta0=th0)
                segments = []
                t = ses["t"]
                for st, en, c in zip(ses["trial_start"], ses["trial_stop"], ses["cue_contrast"]):
                    if int(c) != 1:
                        continue
                    m = (t >= st + v1.TRIM_S) & (t < en) & (~dec["excl_align"])
                    if m.sum() >= 10:
                        segments.append(R[m])
                tau = v1.acf_tau_segments(segments, 0.1) if segments else dict(tau_s=float("nan"), censored=True)
                d289_out.append(dict(subject=subj, tau_amp=tau["tau_s"], censored=tau["censored"]))
        return per_trial, fmeans, d289_out

    def loss_from_fmeans(fmeans, d289_out, data_fly, data_d289):
        data_map = {(r["region"], r["fly"]): r for r in data_fly}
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
                fly_L.append(sum(parts))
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

    train_data = tr_flies.to_dict("records")
    test_data = fly_df[fly_df["split"] == "test"].to_dict("records")
    d289_train_recs = d289_df[d289_df["split"] == "train"].to_dict("records")

    smoke = "--smoke" in sys.argv
    sexes = ["male"] if smoke else list(v1.SEXES)
    arms = ["REAL_SIGNED"] if smoke else list(v1.ARMS)
    tau_grid = (0.15,) if smoke else TAU_GRID
    gabs_grid = (6.0,) if smoke else GABS_GRID
    p_grid = (1,) if smoke else P_GRID

    chosen = {}
    grid_rows = []
    log("starting train grid, seed 0", "SMOKE" if smoke else "OFFICIAL")
    t_grid0 = time.time()
    n_done = 0
    for sex in sexes:
        for arm in arms:
            losses = []
            for tau_n in tau_grid:
                for gabs in gabs_grid:
                    for pol in p_grid:
                        g_w = gabs
                        t1 = time.time()
                        _, fmeans, d289_out = evaluate_arm_on_trials(
                            sex, arm, 0, tau_n, g_w, pol, train_trials,
                            also_d289_subjects=v1.D289_TRAIN)
                        L = loss_from_fmeans(fmeans, d289_out, train_data, d289_train_recs)
                        rec = dict(sex=sex, arm=arm, seed=0, tau_n=tau_n, g_w=g_w, pol=pol, L=L)
                        rec["train_rms_w"] = float(np.nanmean([f["rms_w"] for f in fmeans]))
                        rec["train_tau_amp"] = float(np.nanmean([f["tau_amp"] for f in fmeans]))
                        rec["train_delay"] = float(np.nanmean([f["delay_s"] for f in fmeans]))
                        rec["train_gain"] = float(np.nanmean([f["gain"] for f in fmeans]))
                        rec["train_drift"] = float(np.nanmean([f["drift_dark"] for f in fmeans]))
                        rec["grid_s"] = time.time() - t1
                        losses.append(rec)
                        grid_rows.append(rec)
                        n_done += 1
                        log(f"GRID {sex} {arm} tau={tau_n} g={g_w} p={pol} L={L:.4f} "
                            f"rms={rec['train_rms_w']:.3f} gain={rec['train_gain']:.3f} "
                            f"tauA={rec['train_tau_amp']:.3f} lam={rec['train_delay']:.3f} s={rec['grid_s']:.2f}")
            win = v1.pick_grid(losses)
            chosen[(sex, arm)] = win
            log("CHOSEN", sex, arm, win)
    pd.DataFrame(grid_rows).to_csv(OUT / "train_grid.csv", index=False)
    (OUT / "chosen_params.json").write_text(json.dumps({f"{s}/{a}": v for (s, a), v in chosen.items()}, indent=2, default=str))

    if smoke:
        one = grid_rows[0]["grid_s"] if grid_rows else float("nan")
        # official: 2 sexes * 5 arms * 40 grid + 2*5*8 test + 2*5 g0 test
        est = one * (2 * 5 * 40 + 2 * 5 * 8 + 2 * 5)
        log(f"SMOKE one grid point {one:.2f}s; estimated official wall ~{est:.0f}s ({est/60:.1f} min)")
        (OUT / "smoke.json").write_text(json.dumps(dict(one_s=one, est_s=est, ring=ring_train, syn=syn), indent=2, default=str))
        logf.close()
        return dict(smoke=True, one_s=one, est_s=est, sanity_gate_passed=gate_passed)

    log("held-out eval")
    test_fly_rows = []
    d289_model_rows = []
    for sex in v1.SEXES:
        for arm in v1.ARMS:
            par = chosen[(sex, arm)]
            for seed in v1.SEEDS:
                _, fmeans, d289_out = evaluate_arm_on_trials(
                    sex, arm, seed, par["tau_n"], par["g_w"], par["pol"],
                    test_trials, also_d289_subjects=v1.D289_TEST)
                for fm in fmeans:
                    fm2 = dict(fm)
                    fm2.update(sex=sex, arm=arm, seed=seed, split="test",
                               tau_n=par["tau_n"], g_w=par["g_w"], pol=par["pol"])
                    test_fly_rows.append(fm2)
                for r in d289_out:
                    r2 = dict(r)
                    r2.update(sex=sex, arm=arm, seed=seed,
                              tau_n=par["tau_n"], g_w=par["g_w"], pol=par["pol"])
                    d289_model_rows.append(r2)
                if seed == 0:
                    _, f0, d0 = evaluate_arm_on_trials(
                        sex, arm, 0, par["tau_n"], 0.0, par["pol"],
                        test_trials, also_d289_subjects=v1.D289_TEST)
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

    official = tf[(tf["sex"] == "male") & (tf["split"] == "test")]
    data_test_map = {(r["region"], r["fly"]): r for r in test_data}

    def seed_mean_abs_err(arm, key):
        sub = official[official["arm"] == arm]
        errs, fly_ids = [], []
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
        E, raw = {}, {}
        for arm in v1.ARMS:
            err, ids = seed_mean_abs_err(arm, key)
            E[arm] = float(err.mean()) if len(err) else float("nan")
            raw[arm] = (err, ids)
        cmp = {}
        win_all = True
        for arm in v1.ARMS:
            if arm == "REAL_SIGNED":
                continue
            e_s, e_c = [], []
            smap = {f[:2]: abs(f[2] - f[3]) for f in raw["REAL_SIGNED"][1]}
            cmap = {f[:2]: abs(f[2] - f[3]) for f in raw[arm][1]}
            for k in sorted(set(smap) & set(cmap)):
                e_s.append(smap[k]); e_c.append(cmap[k])
            boot = v1.bootstrap_E_diff(e_c, e_s)
            cmp[arm] = boot
            if not (boot["n"] > 0 and boot["lo"] > 0 and E["REAL_SIGNED"] < E[arm]):
                win_all = False
        verdict[key] = dict(E=E, comparisons=cmp, signed_wins_all_controls=bool(win_all and key == "rms_w"))
    primary_win = verdict["rms_w"]["signed_wins_all_controls"]

    # order-of-magnitude off / frozenish
    data_rms = float(np.nanmean([r["rms_w"] for r in test_data if np.isfinite(r.get("rms_w", np.nan))]))
    signed_sub = official[official["arm"] == "REAL_SIGNED"]
    model_rms = float(signed_sub["rms_w"].mean()) if len(signed_sub) else float("nan")
    model_gain = float(signed_sub["gain"].mean()) if len(signed_sub) else float("nan")
    data_gain = float(np.nanmean([r["gain"] for r in test_data if np.isfinite(r.get("gain", np.nan))]))
    frozenish = False
    if np.isfinite(data_rms) and np.isfinite(model_rms) and data_rms > 0:
        if model_rms / data_rms > 10 or data_rms / max(model_rms, 1e-12) > 10:
            frozenish = True
    if np.isfinite(data_gain) and np.isfinite(model_gain) and data_gain > 0:
        if model_gain / data_gain < 0.1 or model_gain / data_gain > 10:
            frozenish = True
    official_win = bool(primary_win and (not frozenish) and gate_passed)

    summary = dict(
        freeze=freeze,
        wall_s=time.time() - t_start,
        train_sd=sd,
        chosen={f"{s}/{a}": v for (s, a), v in chosen.items()},
        primary_endpoint="male held-out TE Dark RMS_ω closeness",
        E=verdict,
        data_test_mean_rms_w=float(data_rms) if np.isfinite(data_rms) else None,
        model_signed_mean_rms_w=model_rms,
        model_signed_mean_gain=model_gain,
        data_test_mean_gain=data_gain,
        frozenish_or_off_by_10x=bool(frozenish),
        sanity_gate_passed=bool(gate_passed),
        ring_train=ring_train,
        ring_test=ring_test,
        synthetic_gate=syn,
        official_real_signed_win=official_win,
        n_test_flies=int(fly_df[fly_df.split == "test"].shape[0]),
        note="Female is a locked robustness check; 000289 is a τ_amp transfer test; g_ω=0 is descriptive. Sanity gate is required for a wiring claim.",
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("SUMMARY official_win", official_win, "gate", gate_passed, "E_rms", verdict["rms_w"]["E"],
        "frozenish", frozenish, "wall_s", summary["wall_s"])
    write_results(summary, fly_df, d289_df, tf, pd.DataFrame(d289_model_rows), freeze, ring_train, ring_test, syn)
    logf.close()
    return summary


if __name__ == "__main__":
    main()

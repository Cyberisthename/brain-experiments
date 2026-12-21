#!/usr/bin/env python3
"""One-shot preregistered comparison. See ../PREREG.md (frozen)."""
from __future__ import annotations
import os, sys, json, time, math, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigs, eigsh
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parents[1]
FB = Path("/workspace/flybrain")
sys.path.insert(0, str(FB))
import flybrain_reservoir as fr

DATA = HERE / "data"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

SESSIONS = [
    "sub-1/sub-1_ses-20201019T000000_behavior+ophys.nwb",
    "sub-2/sub-2_ses-20201020T000000_behavior+ophys.nwb",
    "sub-3/sub-3_ses-20201020T000000_behavior+ophys.nwb",
    "sub-5/sub-5_ses-20201110T000000_behavior+ophys.nwb",
    "sub-6/sub-6_ses-20201111T000000_behavior+ophys.nwb",
]
SEEDS = list(range(8))
DT = 0.1
TAU_CA = 0.520 / math.log(2)
G_IN = 0.5
A_MAP = {1: 0.0, 2: 1.0 / 3.0, 3: 1.0}
LEAK, RHO = fr.LEAK, fr.RHO
TRIM_S = 3.0
ALIGN_S = 30.0
ACF_MAX_S = 5.0
LAG_GRID = np.round(np.arange(-2.0, 2.0 + 1e-12, 0.1), 10)
N_BOOT = 1000
BOOT_SEED = 20261112
COMPASS_TYPES = ["EPG", "EPGt", "PEG", "Delta7", "PEN_a(PEN1)", "PEN_b(PEN2)"]
EPG_TYPES = ["EPG", "EPGt"]

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def acf_time_constant(segments, kind, dt=DT, max_s=ACF_MAX_S):
    """kind: 'amp' (real series) or 'phase' (radians). Within-segment pairs only."""
    max_lag = int(round(max_s / dt))
    num = np.zeros(max_lag + 1)
    den = np.zeros(max_lag + 1)
    if kind == "amp":
        # global mean/var from all samples in these segments
        allv = np.concatenate(segments) if segments else np.array([0.0])
        mu = float(np.mean(allv))
        var = float(np.var(allv))
        if var < 1e-16:
            return dict(tau_s=float("nan"), tau_frames=float("nan"), censored=True, acf=np.full(max_lag + 1, np.nan))
        for seg in segments:
            x = np.asarray(seg, dtype=np.float64) - mu
            n = len(x)
            for lag in range(0, min(max_lag, n - 1) + 1):
                num[lag] += np.dot(x[: n - lag], x[lag:])
                den[lag] += (n - lag)
        acf = num / np.maximum(den * var, 1e-16)
        acf[0] = 1.0
    else:
        for seg in segments:
            th = np.asarray(seg, dtype=np.float64)
            z = np.exp(1j * th)
            n = len(z)
            for lag in range(0, min(max_lag, n - 1) + 1):
                num[lag] += np.real(np.vdot(z[: n - lag], z[lag:]))  # Re sum exp(i(θt+lag-θt))
                den[lag] += (n - lag)
        acf = num / np.maximum(den, 1e-16)
        acf[0] = 1.0
    # first 1/e crossing
    target = 1.0 / math.e
    tau_frames = float(max_lag)
    censored = True
    for i in range(1, max_lag + 1):
        if acf[i] <= target:
            a0, a1 = acf[i - 1], acf[i]
            if a1 == a0:
                frac = 0.0
            else:
                frac = (a0 - target) / (a0 - a1)
            tau_frames = (i - 1) + float(np.clip(frac, 0, 1))
            censored = False
            break
    return dict(tau_s=tau_frames * dt, tau_frames=tau_frames, censored=bool(censored), acf=acf)


def drift_rate(segments, dt=DT):
    inc2 = []
    for seg in segments:
        th = np.asarray(seg, dtype=np.float64)
        if len(th) < 2:
            continue
        d = np.angle(np.exp(1j * np.diff(th)))
        inc2.append(d ** 2)
    if not inc2:
        return float("nan")
    return float(np.sqrt(np.mean(np.concatenate(inc2))) / dt)


def response_lag(theta_segments, cue_segments, dt=DT, lag_grid=LAG_GRID):
    best_lam, best_c = 0.0, -np.inf
    scores = []
    for lam in lag_grid:
        shift = int(round(lam / dt))
        acc = 0.0
        n = 0
        for th, cue in zip(theta_segments, cue_segments):
            th = np.asarray(th)
            cue = np.asarray(cue)
            if shift >= 0:
                if len(th) <= shift + 2:
                    continue
                a, b = th[shift:], cue[: len(th) - shift]
            else:
                k = -shift
                if len(th) <= k + 2:
                    continue
                a, b = th[: len(th) - k], cue[k:]
            acc += np.real(np.vdot(np.exp(1j * a), np.exp(1j * b)))
            n += len(a)
        c = acc / n if n else -np.inf
        scores.append(c)
        if c > best_c:
            best_c, best_lam = c, float(lam)
    return dict(lag_s=best_lam, peak_circ_corr=float(best_c) if np.isfinite(best_c) else float("nan"),
                lag_grid=lag_grid, scores=np.array(scores, dtype=np.float64))


def pva(activity, angles):
    a = np.maximum(np.asarray(activity, dtype=np.float64), 0.0)
    Z = (a * np.exp(1j * angles)).sum(axis=1)
    R = np.abs(Z) / (a.sum(axis=1) + 1e-12)
    return np.angle(Z), R


def decode_data_session(d):
    fluor = d["fluorescence"]
    ts = d["fluor_timestamps"]
    cue = d["cue"]
    # interpolate cue onto fluor time if needed
    if cue.shape[0] != fluor.shape[0] or not np.allclose(d["cue_timestamps"], ts):
        # interpolate via cos/sin
        cts = d["cue_timestamps"]
        cue = np.angle(np.interp(ts, cts, np.cos(cue)) + 1j * np.interp(ts, cts, np.sin(cue)))
    cents = d["roi_centroids"]
    ok = np.isfinite(cents).all(axis=1)
    if ok.sum() < fluor.shape[1]:
        # drop ROIs without masks
        pass
    X = cents - np.nanmean(cents, axis=0)
    _, _, vt = np.linalg.svd(np.nan_to_num(X, nan=0.0), full_matrices=False)
    pc = X @ vt[0]
    mid = np.median(pc[np.isfinite(pc)])
    left = np.where(pc < mid)[0]
    right = np.where(pc >= mid)[0]
    left = left[np.argsort(pc[left])]
    right = right[np.argsort(pc[right])]
    quality = dict(n_rois=int(fluor.shape[1]), n_left=int(len(left)), n_right=int(len(right)),
                   nanfrac=float(np.mean(~np.isfinite(fluor))),
                   index_sorted_already=bool(np.array_equal(np.argsort(pc), np.arange(len(pc)))
                                             or np.array_equal(np.argsort(pc), np.arange(len(pc))[::-1])))
    if quality["n_left"] < 8 or quality["n_right"] < 8 or quality["nanfrac"] > 0.10:
        quality["drop"] = True
        return None, quality, None
    quality["drop"] = False

    # alignment window: first 30s of first high-contrast trial
    trials = list(zip(d["trial_start"], d["trial_stop"], d["cue_contrast"]))
    hi = [t for t in trials if int(t[2]) == 3]
    if not hi:
        quality["drop"] = True
        quality["reason"] = "no high-contrast trial"
        return None, quality, None
    a0, a1 = hi[0][0], hi[0][0] + ALIGN_S
    align_mask = (ts >= a0) & (ts < min(a1, hi[0][1]))
    ang_l = 2 * np.pi * np.arange(len(left)) / len(left)
    # choose flip of right
    best = None
    for flip in (False, True):
        ridx = right[::-1] if flip else right
        ang_r0 = 2 * np.pi * np.arange(len(ridx)) / len(ridx)
        th_l, _ = pva(fluor[align_mask][:, left], ang_l)
        th_r, _ = pva(fluor[align_mask][:, ridx], ang_r0)
        conc = np.abs(np.mean(np.exp(1j * (th_l - th_r))))
        offset = np.angle(np.mean(np.exp(1j * (th_l - th_r))))
        if best is None or conc > best[0]:
            best = (float(conc), bool(flip), float(offset), ridx, ang_r0)
    conc, flip, offset, ridx, ang_r0 = best
    ang_r = ang_r0 + offset
    quality["align_concentration"] = conc
    quality["align_flip"] = flip
    quality["align_offset_rad"] = offset
    quality["align_n"] = int(align_mask.sum())

    th_l, R_l = pva(fluor[:, left], ang_l)
    th_r, R_r = pva(fluor[:, ridx], ang_r)
    theta = np.angle(np.exp(1j * th_l) + np.exp(1j * th_r))
    R = 0.5 * (R_l + R_r)
    # exclude alignment window from metrics
    use = ~align_mask
    parsed = dict(theta=theta, R=R, ts=ts, cue=cue, use=use, trials=trials,
                  left=left, right=ridx, ang_l=ang_l, ang_r=ang_r)
    return parsed, quality, None


def contrast_of_times(ts, trials):
    c = np.full(len(ts), np.nan)
    for start, stop, cc in trials:
        c[(ts >= start) & (ts <= stop)] = cc
    return c


def segments_for(parsed, contrast, also_cue=False):
    ts, theta, R, cue, use = parsed["ts"], parsed["theta"], parsed["R"], parsed["cue"], parsed["use"]
    cond = contrast_of_times(ts, parsed["trials"])
    segs_th, segs_R, segs_cue = [], [], []
    for start, stop, cc in parsed["trials"]:
        if int(cc) != int(contrast):
            continue
        m = use & (ts >= start + TRIM_S) & (ts <= stop)
        if m.sum() * DT < 10.0:
            continue
        segs_th.append(theta[m])
        segs_R.append(R[m])
        segs_cue.append(cue[m])
    if also_cue:
        return segs_th, segs_R, segs_cue
    return segs_th, segs_R


def metrics_from_parsed(parsed):
    out = {}
    for c in (1, 2, 3):
        th, amp, cue = segments_for(parsed, c, also_cue=True)
        key = {1: "zero", 2: "low", 3: "high"}[c]
        out[f"{key}_n_segments"] = len(th)
        out[f"{key}_n_frames"] = int(sum(len(x) for x in th))
        if not th:
            for name in ("tau_phase_s", "tau_phase_frames", "tau_phase_censored",
                         "tau_amp_s", "tau_amp_frames", "tau_amp_censored", "drift_rad_s"):
                out[f"{key}_{name}" if name != "drift_rad_s" else f"{key}_drift_rad_s"] = (
                    True if "censored" in name else float("nan")
                )
            if c == 3:
                out["high_lag_s"] = float("nan")
                out["high_lag_peak_corr"] = float("nan")
            continue
        ph = acf_time_constant(th, "phase")
        am = acf_time_constant(amp, "amp")
        out[f"{key}_tau_phase_s"] = ph["tau_s"]
        out[f"{key}_tau_phase_frames"] = ph["tau_frames"]
        out[f"{key}_tau_phase_censored"] = ph["censored"]
        out[f"{key}_tau_amp_s"] = am["tau_s"]
        out[f"{key}_tau_amp_frames"] = am["tau_frames"]
        out[f"{key}_tau_amp_censored"] = am["censored"]
        out[f"{key}_drift_rad_s"] = drift_rate(th)
        if c == 3:
            lg = response_lag(th, cue)
            out["high_lag_s"] = lg["lag_s"]
            out["high_lag_peak_corr"] = lg["peak_circ_corr"]
    return out


# ---------------------------------------------------------------------------
# Connectomes
# ---------------------------------------------------------------------------

def to_matrix_sparse(N, pre, post, w, rho=RHO):
    W = sp.csr_matrix((np.asarray(w, dtype=np.float64),
                       (np.asarray(post, dtype=np.int64), np.asarray(pre, dtype=np.int64))),
                      shape=(N, N))
    r = abs(eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=8000, tol=1e-6)[0])
    return (W * (rho / (r + 1e-15))).tocsr()


def load_female():
    N, pre, post, w = fr.load_cx()
    ann = pd.read_csv(FB / "data/ann.tsv", sep="\t", usecols=["root_id", "cell_class", "cell_type"],
                      low_memory=False)
    ids = np.array(sorted(set(ann.root_id[ann.cell_class == "CX"])))
    typemap = (ann.drop_duplicates("root_id").set_index("root_id").reindex(ids)["cell_type"]
               .astype(str).values)
    assert len(ids) == N
    return dict(name="female", N=N, pre=pre, post=post, w=w, types=typemap)


def load_male():
    z = np.load(HERE / "connectome_snapshots/male_cx_graph.npz", allow_pickle=True)
    return dict(name="male", N=int(len(z["body_ids"])), pre=z["pre_idx"], post=z["post_idx"],
                w=z["signed_weight"], types=np.array(z["types"], dtype=object).astype(str))


def spectral_epg_angles(net):
    types = net["types"]
    compass = np.isin(types, COMPASS_TYPES)
    epg = np.where(np.isin(types, EPG_TYPES))[0]
    idx = np.where(compass)[0]
    loc = {int(i): k for k, i in enumerate(idx)}
    pre, post, w = net["pre"], net["post"], np.abs(net["w"])
    m = np.isin(pre, idx) & np.isin(post, idx)
    a = np.concatenate([pre[m], post[m]])
    b = np.concatenate([post[m], pre[m]])
    ww = np.concatenate([w[m], w[m]])
    n = len(idx)
    A = sp.csr_matrix((ww, (np.vectorize(loc.get)(a), np.vectorize(loc.get)(b))), shape=(n, n))
    # largest connected component
    ncomp, labels = connected_components(A, directed=False)
    counts = np.bincount(labels)
    keep_c = int(np.argmax(counts))
    keep = np.where(labels == keep_c)[0]
    dropped_epg = [int(i) for i in epg if (i not in loc) or (labels[loc[i]] != keep_c)]
    # subgraph Laplacian
    sub = A[keep][:, keep]
    deg = np.array(sub.sum(axis=1)).ravel()
    L = sp.diags(deg) - sub
    # 3 smallest eigenpairs (shift-invert)
    k = 3 if sub.shape[0] > 4 else 2
    vals, vecs = eigsh(L, k=k, which="SM", maxiter=20000, tol=1e-8)
    order = np.argsort(np.real(vals))
    vecs = np.real(vecs[:, order])
    # skip the constant (first)
    v2 = vecs[:, 1]
    v3 = vecs[:, 2] if vecs.shape[1] > 2 else vecs[:, 1]
    phi_sub = np.arctan2(v3, v2)
    phi = {}
    inv_keep = {int(keep[k]): k for k in range(len(keep))}
    used = []
    for i in epg:
        if i in loc and loc[i] in inv_keep:
            phi[int(i)] = float(phi_sub[inv_keep[loc[i]]])
            used.append(int(i))
    info = dict(n_compass=int(n), n_comp=int(ncomp), largest_comp=int(counts[keep_c]),
                dropped_epg=dropped_epg, n_epg_used=len(used), n_epg_total=int(len(epg)))
    return np.array(used, dtype=int), np.array([phi[i] for i in used], dtype=float), info


def calcium_filter(X, dt=DT, tau=TAU_CA):
    a = 1.0 - math.exp(-dt / tau)
    c = np.zeros_like(X)
    x = np.maximum(X, 0.0)
    prev = np.zeros(X.shape[1])
    for t in range(len(X)):
        prev = a * x[t] + (1.0 - a) * prev
        c[t] = prev
    return c


def run_seq_epg(W, Win, b, U, epg, leak=LEAK):
    n = W.shape[0]
    x = np.zeros(n, dtype=np.float64)
    X = np.empty((len(U), len(epg)), dtype=np.float64)
    for t in range(len(U)):
        x = (1.0 - leak) * x + leak * np.tanh(W @ x + Win @ U[t] + b)
        X[t] = x[epg]
    return X


def make_U(d):
    ts = d["fluor_timestamps"]
    cue = d["cue"]
    if cue.shape[0] != len(ts):
        cts = d["cue_timestamps"]
        cue = np.angle(np.interp(ts, cts, np.cos(cue)) + 1j * np.interp(ts, cts, np.sin(cue)))
    A = np.zeros(len(ts))
    for start, stop, cc in zip(d["trial_start"], d["trial_stop"], d["cue_contrast"]):
        A[(ts >= start) & (ts <= stop)] = A_MAP[int(cc)]
    return np.column_stack([A * np.cos(cue), A * np.sin(cue)]), cue, ts


def load_session_npz(path_key):
    fn = DATA / (path_key.replace("/", "__") + ".npz")
    z = np.load(fn, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


# Worker must be top-level for pickling
_W = {}


def _init_worker(mats):
    global _W
    _W = mats


def _rollout_job(job):
    sex, cond, seed, sess, epg, phi, U, parsed_keep = job
    W = _W[(sex, cond, seed if cond != "REAL" else "REAL")]
    N = W.shape[0]
    rng = np.random.default_rng(1000 + seed)
    Win = np.zeros((N, 2), dtype=np.float64)
    Win[epg, 0] = G_IN * np.cos(phi)
    Win[epg, 1] = G_IN * np.sin(phi)
    b = rng.uniform(-0.1, 0.1, N)
    X = run_seq_epg(W, Win, b, U, epg)
    C = calcium_filter(X)
    theta, R = pva(C, phi)
    # rebuild a parsed-like dict using data masks
    # parsed_keep carries ts, cue, use, trials
    parsed = dict(theta=theta, R=R, ts=parsed_keep["ts"], cue=parsed_keep["cue"],
                  use=parsed_keep["use"], trials=parsed_keep["trials"])
    met = metrics_from_parsed(parsed)
    met.update(dict(sex=sex, cond=cond, seed=int(seed), session=sess))
    return met


def bootstrap_ci(values, stat_fn, n=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(values), len(values))
        stats.append(stat_fn(values[idx]))
    stats = np.array(stats, dtype=np.float64)
    return dict(mean=float(np.nanmean(stats)), lo=float(np.nanpercentile(stats, 2.5)),
                hi=float(np.nanpercentile(stats, 97.5)))


def main():
    t0 = time.time()
    freeze = (HERE / "PREREG.freeze").read_text()
    print("PREREG.freeze:\n", freeze, flush=True)
    sha = hashlib.sha256((HERE / "PREREG.md").read_bytes()).hexdigest()
    print("current PREREG.md sha256", sha, flush=True)

    # --- data metrics ---
    data_rows = []
    parsed_by_sess = {}
    quality = {}
    Us = {}
    for sess in SESSIONS:
        d = load_session_npz(sess)
        parsed, qual, _ = decode_data_session(d)
        quality[sess] = qual
        print("DATA", sess, json.dumps(qual, default=str), flush=True)
        if parsed is None:
            continue
        met = metrics_from_parsed(parsed)
        met.update(dict(session=sess, subject=d["meta"]["subject_id"],
                        genotype=d["meta"]["genotype"], sex_fly=d["meta"]["sex"]))
        data_rows.append(met)
        # store compact parsed fields for model metric masks
        parsed_by_sess[sess] = dict(ts=parsed["ts"], cue=parsed["cue"], use=parsed["use"],
                                    trials=parsed["trials"])
        Us[sess] = make_U(d)[0]
        print("  metrics", {k: met[k] for k in met if "tau_phase_s" in k or "drift" in k or "lag" in k
                            or k.endswith("n_frames")}, flush=True)

    pd.DataFrame(data_rows).to_csv(OUT / "data_metrics.csv", index=False)
    (OUT / "data_quality.json").write_text(json.dumps(quality, indent=1, default=str))

    # --- wirings ---
    nets = {"female": load_female(), "male": load_male()}
    epg_pack = {}
    mats = {}  # (sex, cond, seed_or_REAL) -> W
    net_info = {}
    for sex, net in nets.items():
        epg, phi, info = spectral_epg_angles(net)
        epg_pack[sex] = (epg, phi, info)
        print(sex, "EPG used", info, "phi unique-ish", len(np.unique(np.round(phi, 5))), flush=True)
        print("  building REAL ...", flush=True)
        mats[(sex, "REAL", "REAL")] = to_matrix_sparse(net["N"], net["pre"], net["post"], net["w"])
        dropped = []
        for s in SEEDS:
            g = np.random.default_rng(1000 + s)
            print(f"  {sex} DEG/ER seed {s}", flush=True)
            mats[(sex, "ER", s)] = to_matrix_sparse(net["N"], *fr.er(net["N"], len(net["pre"]), net["w"], g))
            dp, dq, dw, nd = fr.deg(net["N"], net["pre"].copy(), net["post"].copy(), net["w"].copy(), g)
            dropped.append(int(nd))
            mats[(sex, "DEG", s)] = to_matrix_sparse(net["N"], dp, dq, dw)
        net_info[sex] = dict(N=int(net["N"]), E=int(len(net["pre"])), epg=info, deg_dropped=dropped,
                             n_epg=int(len(epg)))
    (OUT / "net_info.json").write_text(json.dumps(net_info, indent=1, default=str))

    # --- rollouts ---
    jobs = []
    for sex, (epg, phi, _) in epg_pack.items():
        for sess, U in Us.items():
            parsed_keep = parsed_by_sess[sess]
            for cond in ("REAL", "DEG", "ER"):
                for seed in SEEDS:
                    jobs.append((sex, cond, seed, sess, epg, phi, U, parsed_keep))
    print(f"jobs {len(jobs)} matrices {len(mats)}", flush=True)

    model_rows = []
    # Inherit sparse matrices via fork (no pickle of 30+ graphs).
    import multiprocessing as mp
    try:
        mp.set_start_method("fork", force=True)
    except RuntimeError:
        pass
    global _W
    _W = mats
    n_workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_rollout_job, job) for job in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            model_rows.append(r)
            if i % 20 == 0 or i == len(futs):
                print(f"  rollout {i}/{len(futs)} elapsed {time.time()-t0:.0f}s", flush=True)
                pd.DataFrame(model_rows).to_csv(OUT / "model_metrics.csv", index=False)

    pd.DataFrame(model_rows).to_csv(OUT / "model_metrics.csv", index=False)

    # --- summary / primary endpoint ---
    data_df = pd.DataFrame(data_rows)
    model_df = pd.DataFrame(model_rows)
    summary = dict(prereg_freeze=freeze, prereg_sha256=sha, tau_ca_s=TAU_CA, dt=DT,
                   elapsed_s=None, primary={}, secondary={})

    def sess_id(s):
        return s

    data_tau = {r["session"]: r["zero_tau_phase_s"] for r in data_rows}

    for sex in ("female", "male"):
        summary["primary"][sex] = {}
        for cond in ("REAL", "DEG", "ER"):
            sub = model_df[(model_df.sex == sex) & (model_df.cond == cond)]
            # seed-wise mean across sessions
            seed_means = []
            seed_E = []
            per_sess_seedmean = {}
            for sess in data_tau:
                sm = sub[sub.session == sess]["zero_tau_phase_s"]
                per_sess_seedmean[sess] = float(sm.mean())
            E = float(np.mean([abs(per_sess_seedmean[s] - data_tau[s]) for s in data_tau]))
            for seed in SEEDS:
                ss = sub[sub.seed == seed]
                tau_by_s = {row.session: row.zero_tau_phase_s for row in ss.itertuples()}
                seed_means.append(float(np.mean([tau_by_s[s] for s in data_tau])))
                seed_E.append(float(np.mean([abs(tau_by_s[s] - data_tau[s]) for s in data_tau])))
            # session bootstrap of seed-mean E and mean tau
            sess_list = list(data_tau.keys())
            rng = np.random.default_rng(BOOT_SEED)
            boot_E, boot_mean = [], []
            vals = np.array([per_sess_seedmean[s] for s in sess_list])
            dvals = np.array([data_tau[s] for s in sess_list])
            for _ in range(N_BOOT):
                idx = rng.integers(0, len(sess_list), len(sess_list))
                boot_mean.append(float(np.mean(vals[idx])))
                boot_E.append(float(np.mean(np.abs(vals[idx] - dvals[idx]))))
            summary["primary"][sex][cond] = dict(
                session_seedmean_tau_phase_zero={s: per_sess_seedmean[s] for s in sess_list},
                data_tau_phase_zero=data_tau,
                mean_tau_phase_zero=float(np.mean(vals)),
                E_abs=E,
                seed_mean_tau=dict(mean=float(np.mean(seed_means)),
                                   lo=float(np.percentile(seed_means, 2.5)),
                                   hi=float(np.percentile(seed_means, 97.5)),
                                   values=seed_means),
                seed_E=dict(mean=float(np.mean(seed_E)),
                            lo=float(np.percentile(seed_E, 2.5)),
                            hi=float(np.percentile(seed_E, 97.5)),
                            values=seed_E),
                boot_mean_tau=dict(mean=float(np.mean(boot_mean)),
                                   lo=float(np.percentile(boot_mean, 2.5)),
                                   hi=float(np.percentile(boot_mean, 97.5))),
                boot_E=dict(mean=float(np.mean(boot_E)),
                            lo=float(np.percentile(boot_E, 2.5)),
                            hi=float(np.percentile(boot_E, 97.5))),
            )
        # differences
        rng = np.random.default_rng(BOOT_SEED)
        sess_list = list(data_tau.keys())
        def sess_vals(cond):
            return np.array([summary["primary"][sex][cond]["session_seedmean_tau_phase_zero"][s] for s in sess_list])
        dvals = np.array([data_tau[s] for s in sess_list])
        diffs = {}
        for other in ("DEG", "ER"):
            boot = []
            vR, vO = sess_vals("REAL"), sess_vals(other)
            E_R = float(np.mean(np.abs(vR - dvals)))
            E_O = float(np.mean(np.abs(vO - dvals)))
            for _ in range(N_BOOT):
                idx = rng.integers(0, len(sess_list), len(sess_list))
                e_r = np.mean(np.abs(vR[idx] - dvals[idx]))
                e_o = np.mean(np.abs(vO[idx] - dvals[idx]))
                boot.append(e_o - e_r)
            diffs[f"E_{other}_minus_E_REAL"] = dict(
                point=float(E_O - E_R),
                boot_mean=float(np.mean(boot)),
                lo=float(np.percentile(boot, 2.5)),
                hi=float(np.percentile(boot, 97.5)),
                REAL_closer=bool(E_R < E_O),
            )
        summary["primary"][sex]["comparisons"] = diffs
        summary["primary"][sex]["REAL_closer_than_both"] = bool(
            diffs["E_DEG_minus_E_REAL"]["REAL_closer"] and diffs["E_ER_minus_E_REAL"]["REAL_closer"]
        )

    # data overall
    dlist = [data_tau[s] for s in data_tau]
    rng = np.random.default_rng(BOOT_SEED)
    boot = [float(np.mean(np.array(dlist)[rng.integers(0, 5, 5)])) for _ in range(N_BOOT)]
    summary["data"] = dict(
        per_session=data_tau,
        mean_zero_tau_phase=float(np.mean(dlist)),
        boot=dict(mean=float(np.mean(boot)), lo=float(np.percentile(boot, 2.5)),
                  hi=float(np.percentile(boot, 97.5))),
        per_session_full={r["session"]: {k: r[k] for k in r if k != "session"} for r in data_rows},
    )

    # secondary endpoints: zero tau_amp, zero drift, high lag — same E recipe
    def endpoint_block(col_model, col_data):
        block = {}
        data_v = {r["session"]: r[col_data] for r in data_rows}
        for sex in ("female", "male"):
            block[sex] = {}
            for cond in ("REAL", "DEG", "ER"):
                sub = model_df[(model_df.sex == sex) & (model_df.cond == cond)]
                per = {}
                for sess in data_v:
                    per[sess] = float(sub[sub.session == sess][col_model].mean())
                E = float(np.mean([abs(per[s] - data_v[s]) for s in data_v]))
                block[sex][cond] = dict(per_session=per, mean=float(np.mean(list(per.values()))), E_abs=E)
            block[sex]["data_per_session"] = data_v
            block[sex]["data_mean"] = float(np.mean(list(data_v.values())))
            block[sex]["REAL_closer_than_DEG"] = block[sex]["REAL"]["E_abs"] < block[sex]["DEG"]["E_abs"]
            block[sex]["REAL_closer_than_ER"] = block[sex]["REAL"]["E_abs"] < block[sex]["ER"]["E_abs"]
        return block

    summary["secondary"]["zero_tau_amp"] = endpoint_block("zero_tau_amp_s", "zero_tau_amp_s")
    summary["secondary"]["zero_drift"] = endpoint_block("zero_drift_rad_s", "zero_drift_rad_s")
    summary["secondary"]["high_lag"] = endpoint_block("high_lag_s", "high_lag_s")
    summary["secondary"]["high_tau_phase"] = endpoint_block("high_tau_phase_s", "high_tau_phase_s")
    summary["secondary"]["high_lag_peak_corr_data"] = {
        r["session"]: r["high_lag_peak_corr"] for r in data_rows
    }
    summary["elapsed_s"] = time.time() - t0
    # make json serializable
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=conv))
    print("WROTE summary", OUT / "summary.json", "elapsed", summary["elapsed_s"], flush=True)
    print(json.dumps({k: summary["primary"][k]["comparisons"] if "comparisons" in summary["primary"][k]
                      else summary["primary"][k] for k in summary["primary"]}, indent=2, default=conv))


if __name__ == "__main__":
    main()

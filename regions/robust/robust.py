"""Robustness suite: lesion / noise / few-shot / hyperparam.
Prereg: PREREGISTRATION_robust.md. Reuses frankenstein builders.
"""
from __future__ import annotations
import os, sys, json, time, math
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
sys.path.insert(0, "/workspace/flybrain/compress")
sys.path.insert(0, "/workspace/flybrain/regions/empn")
sys.path.insert(0, "/workspace/flybrain/regions/frankenstein")
import numpy as np
import scipy.sparse as sp
from pathlib import Path
import frankenstein as F
import fast_kernels as K

H = Path(__file__).resolve().parent
OUT = H / "out"; OUT.mkdir(exist_ok=True)
SEEDS = list(range(8))
ARMS = ["FLY_CX", "FRANKEN", "ER", "SHUF", "DENS_MATCHED"]
LEAK0 = 0.2
RHO0 = 0.9
LESION_FRACS = [0.05, 0.10, 0.20, 0.40]
NOISE_LEVELS = [0.0, 0.25, 0.5, 1.0, 2.0]
FEWSHOT_NS = [50, 100, 200, 500, 1500]
RHO_GRID = [0.5, 0.7, 0.9, 1.1]
LEAK_GRID = [0.1, 0.2, 0.4, 0.6]


def build(arm, seed, g=None):
    """Return W (already at global ρ=RHO0), info. Patches F.scale to use cached radius."""
    if g is None:
        g = np.random.default_rng(seed + 7)
    _orig = F.scale
    def _scale(W, rho=F.RHO):
        r = float(K.radius_cached(W))
        return W * (rho / (r + 1e-12))
    F.scale = _scale
    try:
        W, info = F.build_arm(arm, seed, g)
    finally:
        F.scale = _orig
    return W.tocsr(), info


def rescale(W, rho):
    r = float(K.radius_cached(W))
    return W * (rho / (r + 1e-12))


def degrees(W):
    W = W.tocsr()
    return np.asarray(W.getnnz(axis=1)).ravel() + np.asarray(W.getnnz(axis=0)).ravel()


def silence(W, Win, b, les_idx):
    """Zero rows+cols of lesioned neurons in W; zero their Win and bias."""
    if len(les_idx) == 0:
        return W, Win, b
    W = W.tolil(copy=True)
    Win = Win.copy(); b = b.copy()
    les = np.asarray(les_idx, dtype=int)
    W[les, :] = 0
    W[:, les] = 0
    Win[les] = 0
    b[les] = 0
    return W.tocsr(), Win, b


def run_res(W, Win, b, U, leak, les_mask=None):
    """Optional les_mask: boolean length-N, True=keep. Forces x[~keep]=0 each step."""
    if les_mask is None:
        return K.run_reservoir_csr(W, Win, b, U, leak)
    W = W.tocsr()
    n = W.shape[0]
    U = np.asarray(U, dtype=np.float64)
    Win = np.asarray(Win, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    keep = np.asarray(les_mask, dtype=bool)
    X = np.empty((len(U), n), dtype=np.float64)
    x = np.zeros(n, dtype=np.float64)
    multi = U.ndim == 2
    win0 = None if multi else Win[:, 0]
    for i in range(len(U)):
        drive = (Win @ U[i]) if multi else (win0 * U[i])
        x = (1.0 - leak) * x + leak * np.tanh(W @ x + drive + b)
        x[~keep] = 0.0
        X[i] = x
    return X


def mc_from_X(X, u, wash=200, tr=1500, te=500, D=100):
    Y = np.stack([np.roll(u, k) for k in range(1, D + 1)], 1)
    B = K.ridge(X[wash:wash + tr], Y[wash:wash + tr], 1e-6)
    P = K.pred(X[wash + tr:], B)
    Yt = Y[wash + tr:]
    return float(sum(np.nan_to_num(np.corrcoef(P[:, k], Yt[:, k])[0, 1]) ** 2 for k in range(D)))


def narma_from_X(X, y, wash=200, tr=1500, te=500):
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        return float("nan")
    B = K.ridge(X[wash:wash + tr], y[wash:wash + tr], 1e-6)
    p = K.pred(X[wash + tr:], B)
    yt = y[wash + tr:]
    if (not np.all(np.isfinite(p))) or np.std(yt) < 1e-12:
        return float("nan")
    v = float(np.sqrt(np.mean((p - yt) ** 2)) / np.std(yt))
    return v if np.isfinite(v) else float("nan")


def make_mc_input(rng, wash=200, tr=1500, te=500):
    T = wash + tr + te
    return rng.uniform(-1, 1, T), wash, tr, te


def make_narma_target(rng, wash=200, tr=1500, te=500):
    T = wash + tr + te
    u = rng.uniform(0, 0.5, T)
    y = np.zeros(T)
    for i in range(10, T - 1):
        y[i + 1] = 0.3 * y[i] + 0.05 * y[i] * y[i - 9:i + 1].sum() + 1.5 * u[i - 9] * u[i] + 0.1
    return u, y, wash, tr, te


def retention(score, intact, higher_better):
    if intact is None or score is None:
        return float("nan")
    if not (np.isfinite(score) and np.isfinite(intact)):
        return float("nan")
    if higher_better:
        if abs(intact) < 1e-12:
            return float("nan")
        return float(score / intact)
    # NARMA: lower error better → intact/lesion
    if abs(score) < 1e-12:
        return 2.0
    return float(np.clip(intact / score, 0.0, 2.0))


def pick_lesion_idx(W, frac, mode, rng):
    n = W.shape[0]
    k = int(round(frac * n))
    k = max(0, min(n - 1, k))  # leave at least 1 neuron
    if k == 0:
        return np.array([], dtype=int)
    if mode == "random":
        return rng.choice(n, size=k, replace=False)
    deg = degrees(W)
    order = np.argsort(-deg)
    return order[:k]


# -------------------- LESION --------------------
def run_lesion_one(arm, seed):
    """All lesion conditions for one arm×seed; both MC and NARMA."""
    t0 = time.time()
    g_build = np.random.default_rng(seed + 7)
    W, info = build(arm, seed, g_build)
    drive = info["drive"]
    n = W.shape[0]
    out_rows = []

    for task in ("MC", "NARMA"):
        rng = np.random.default_rng(seed + (0 if task == "MC" else 2))
        if task == "MC":
            u, wash, tr, te = make_mc_input(rng)
            Win, b = F.masked_win(n, 1, drive, rng)
            X0 = run_res(W, Win, b, u, LEAK0)
            intact = mc_from_X(X0, u, wash, tr, te)
            higher = True
        else:
            u, y, wash, tr, te = make_narma_target(rng)
            Win, b = F.masked_win(n, 1, drive, rng)
            X0 = run_res(W, Win, b, u, LEAK0)
            intact = narma_from_X(X0, y, wash, tr, te)
            higher = False

        out_rows.append(dict(
            test="lesion", arm=arm, seed=seed, task=task,
            mode="intact", frac=0.0, value=intact,
            retention=1.0, n=n, sec=time.time() - t0,
        ))

        for mode in ("random", "hub"):
            for frac in LESION_FRACS:
                rng_l = np.random.default_rng(seed + 1000 + int(frac * 1000) + (0 if mode == "random" else 77))
                les = pick_lesion_idx(W, frac, mode, rng_l)
                keep = np.ones(n, dtype=bool); keep[les] = False
                # also silence Win/b for cleanliness
                Win_l = Win.copy(); b_l = b.copy()
                Win_l[les] = 0; b_l[les] = 0
                Xl = run_res(W, Win_l, b_l, u, LEAK0, les_mask=keep)
                if task == "MC":
                    val = mc_from_X(Xl, u, wash, tr, te)
                else:
                    val = narma_from_X(Xl, y, wash, tr, te)
                ret = retention(val, intact, higher)
                out_rows.append(dict(
                    test="lesion", arm=arm, seed=seed, task=task,
                    mode=mode, frac=frac, value=val,
                    retention=ret, n_lesioned=int(len(les)),
                    n=n, sec=time.time() - t0,
                ))
    return out_rows


# -------------------- NOISE --------------------
def run_noise_one(arm, seed):
    t0 = time.time()
    W, info = build(arm, seed)
    drive = info["drive"]
    n = W.shape[0]
    rows = []
    for task in ("MC", "NARMA"):
        rng = np.random.default_rng(seed + (0 if task == "MC" else 2))
        if task == "MC":
            u, wash, tr, te = make_mc_input(rng)
            Win, b = F.masked_win(n, 1, drive, rng)
            X_clean = run_res(W, Win, b, u, LEAK0)
            intact = mc_from_X(X_clean, u, wash, tr, te)
            higher = True
            target = u
        else:
            u, y, wash, tr, te = make_narma_target(rng)
            Win, b = F.masked_win(n, 1, drive, rng)
            X_clean = run_res(W, Win, b, u, LEAK0)
            intact = narma_from_X(X_clean, y, wash, tr, te)
            higher = False
            target = y

        # state noise: reuse X_clean
        auc_state = []
        for sig in NOISE_LEVELS:
            rng_n = np.random.default_rng(seed + 3000 + int(sig * 100))
            if sig == 0:
                Xs = X_clean
            else:
                Xs = X_clean + sig * rng_n.standard_normal(X_clean.shape)
            if task == "MC":
                val = mc_from_X(Xs, target, wash, tr, te)
            else:
                val = narma_from_X(Xs, target, wash, tr, te)
            ret = retention(val, intact, higher)
            auc_state.append((sig, ret))
            rows.append(dict(
                test="noise", arm=arm, seed=seed, task=task,
                channel="state", sigma=sig, value=val,
                retention=ret, intact=intact, n=n, sec=time.time() - t0,
            ))

        # input noise: re-sim
        auc_in = []
        for sig in NOISE_LEVELS:
            rng_n = np.random.default_rng(seed + 4000 + int(sig * 100))
            if sig == 0:
                Xi = X_clean
                val = intact
            else:
                u_noisy = u + sig * rng_n.standard_normal(u.shape)
                Xi = run_res(W, Win, b, u_noisy, LEAK0)
                if task == "MC":
                    val = mc_from_X(Xi, u, wash, tr, te)  # decode clean target
                else:
                    val = narma_from_X(Xi, y, wash, tr, te)
            ret = retention(val, intact, higher)
            auc_in.append((sig, ret))
            rows.append(dict(
                test="noise", arm=arm, seed=seed, task=task,
                channel="input", sigma=sig, value=val,
                retention=ret, intact=intact, n=n, sec=time.time() - t0,
            ))

        def trap_auc(pts):
            xs = np.array([p[0] for p in pts], float)
            ys = np.array([p[1] for p in pts], float)
            if np.any(~np.isfinite(ys)):
                return float("nan")
            return float(np.trapezoid(ys, xs))

        rows.append(dict(
            test="noise_auc", arm=arm, seed=seed, task=task,
            channel="state", auc=trap_auc(auc_state),
            intact=intact, n=n, sec=time.time() - t0,
        ))
        rows.append(dict(
            test="noise_auc", arm=arm, seed=seed, task=task,
            channel="input", auc=trap_auc(auc_in),
            intact=intact, n=n, sec=time.time() - t0,
        ))
    return rows


# -------------------- FEW-SHOT --------------------
def score_fewshot(X, target, wash, tr, te, n_train, task):
    n_train = min(n_train, tr)
    sl = slice(wash, wash + n_train)
    if task == "MC":
        D = 100
        Y = np.stack([np.roll(target, k) for k in range(1, D + 1)], 1)
        B = K.ridge(X[sl], Y[sl], 1e-6)
        P = K.pred(X[wash + tr:], B)
        Yt = Y[wash + tr:]
        return float(sum(np.nan_to_num(np.corrcoef(P[:, k], Yt[:, k])[0, 1]) ** 2 for k in range(D)))
    else:
        B = K.ridge(X[sl], target[sl], 1e-6)
        p = K.pred(X[wash + tr:], B)
        yt = target[wash + tr:]
        if (not np.all(np.isfinite(p))) or np.std(yt) < 1e-12:
            return float("nan")
        v = float(np.sqrt(np.mean((p - yt) ** 2)) / np.std(yt))
        return v if np.isfinite(v) else float("nan")


def n90(ns, scores, full, higher_better):
    """Smallest n_train whose score reaches 90% of full."""
    if not np.isfinite(full):
        return float("nan")
    thr = 0.9 * full if higher_better else full / 0.9
    for n, s in zip(ns, scores):
        if not np.isfinite(s):
            continue
        if higher_better and s >= thr:
            return float(n)
        if (not higher_better) and s <= thr:
            return float(n)
    return float("nan")


def run_fewshot_one(arm, seed):
    t0 = time.time()
    W, info = build(arm, seed)
    drive = info["drive"]
    n = W.shape[0]
    rows = []
    for task in ("MC", "NARMA"):
        rng = np.random.default_rng(seed + (0 if task == "MC" else 2))
        higher = task == "MC"
        if task == "MC":
            u, wash, tr, te = make_mc_input(rng)
            Win, b = F.masked_win(n, 1, drive, rng)
            X = run_res(W, Win, b, u, LEAK0)
            target = u
        else:
            u, y, wash, tr, te = make_narma_target(rng)
            Win, b = F.masked_win(n, 1, drive, rng)
            X = run_res(W, Win, b, u, LEAK0)
            target = y
        scores = []
        for nt in FEWSHOT_NS:
            val = score_fewshot(X, target, wash, tr, te, nt, task)
            scores.append(val)
            rows.append(dict(
                test="fewshot", arm=arm, seed=seed, task=task,
                n_train=nt, value=val, n=n, sec=time.time() - t0,
            ))
        full = scores[-1]
        rows.append(dict(
            test="fewshot_n90", arm=arm, seed=seed, task=task,
            n90=n90(FEWSHOT_NS, scores, full, higher),
            full=full, n=n, sec=time.time() - t0,
        ))
    return rows


# -------------------- HYPERPARAM --------------------
def run_hyper_one(arm, seed):
    t0 = time.time()
    # build at rho=1 block / graft then we rescale from a reference W at RHO0
    W0, info = build(arm, seed)  # already at RHO0
    # get unscaled-ish by undoing RHO0: W_unit = W0 / RHO0 * radius(W0) — easier: store radius
    r0 = float(K.radius_cached(W0))
    # W0 = W_raw * (RHO0 / r_raw) so W_raw spectral ~ r_raw; we want W(rho)= W0 * (rho/RHO0)
    drive = info["drive"]
    n = W0.shape[0]
    rows = []
    for task in ("MC", "NARMA"):
        grid_vals = []
        for rho in RHO_GRID:
            W = W0 * (rho / RHO0)
            for leak in LEAK_GRID:
                rng = np.random.default_rng(seed + (0 if task == "MC" else 2) + int(rho * 100) + int(leak * 1000))
                if task == "MC":
                    u, wash, tr, te = make_mc_input(rng)
                    Win, b = F.masked_win(n, 1, drive, rng)
                    X = run_res(W, Win, b, u, leak)
                    val = mc_from_X(X, u, wash, tr, te)
                    higher = True
                else:
                    u, y, wash, tr, te = make_narma_target(rng)
                    Win, b = F.masked_win(n, 1, drive, rng)
                    X = run_res(W, Win, b, u, leak)
                    val = narma_from_X(X, y, wash, tr, te)
                    higher = False
                grid_vals.append(val)
                rows.append(dict(
                    test="hyper", arm=arm, seed=seed, task=task,
                    rho=rho, leak=leak, value=val, n=n, sec=time.time() - t0,
                ))
        arr = np.array(grid_vals, float)
        if higher:
            best = np.nanmax(arr)
            within = np.nanmean(arr >= 0.9 * best) if np.isfinite(best) else float("nan")
        else:
            best = np.nanmin(arr)
            within = np.nanmean(arr <= best / 0.9) if np.isfinite(best) and best > 0 else float("nan")
        rows.append(dict(
            test="hyper_frac", arm=arm, seed=seed, task=task,
            frac_within_90=float(within), best=float(best) if np.isfinite(best) else None,
            n=n, sec=time.time() - t0,
        ))
    return rows


def _job_lesion(args):
    arm, seed = args
    try:
        return run_lesion_one(arm, seed)
    except Exception as e:
        import traceback
        return [dict(test="lesion", arm=arm, seed=seed, error=str(e)[:400],
                     traceback=traceback.format_exc()[-500:])]


def _job_noise(args):
    arm, seed = args
    try:
        return run_noise_one(arm, seed)
    except Exception as e:
        import traceback
        return [dict(test="noise", arm=arm, seed=seed, error=str(e)[:400],
                     traceback=traceback.format_exc()[-500:])]


def _job_fewshot(args):
    arm, seed = args
    try:
        return run_fewshot_one(arm, seed)
    except Exception as e:
        import traceback
        return [dict(test="fewshot", arm=arm, seed=seed, error=str(e)[:400],
                     traceback=traceback.format_exc()[-500:])]


def _job_hyper(args):
    arm, seed = args
    try:
        return run_hyper_one(arm, seed)
    except Exception as e:
        import traceback
        return [dict(test="hyper", arm=arm, seed=seed, error=str(e)[:400],
                     traceback=traceback.format_exc()[-500:])]

"""Frankenstein graft scored against a size-matched random twin.

Recipe, chosen from earlier results in this repo before this run:
  fly CX + mouse MICrONS + human H01, weak fly-hub bridges, fixed delays 1..5.
Delays were the reproducible gain. Extra species blocks and the earlier
designed graph did not beat size-matched random controls.

Real H01 myelin fractions are not applied: the extractor script is not in
this checkout, and the earlier myelin placement win did not transfer to the
Frankenstein graft.

Ridge alpha is tuned per arm and task on seeds 90-92, then evaluated on seeds 0-7.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "compress"))
sys.path.insert(0, str(ROOT / "regions" / "frankenstein"))

import fast_kernels as K  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
JF = OUT / "runs.jsonl"
DATA = ROOT / "regions" / "frankenstein" / "data"

SEEDS = list(range(8))
TUNE_SEEDS = [90, 91, 92]
ALPHAS = [1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0]
ARMS = ["FLY_CX_FIXED", "FRANKEN_FIXED", "ER_FIXED"]
TASKS = ["MC", "NARMA", "PC_HARD"]
LEAK = 0.2
DMAX = 5
RHO = 0.9
BRIDGE_SIGMA = 0.05
PC_HARD_CUE = 0.35
PC_HARD_NOISE = 1.5


def load_mod(name: str):
    z = np.load(DATA / f"{name}_module.npz", allow_pickle=True)
    W = sp.csr_matrix((z["W_data"], z["W_indices"], z["W_indptr"]), shape=tuple(z["W_shape"]))
    return W.tocsr(), z["sign"].astype(np.int8), z["layer"].astype(str)


def scale(W, rho):
    r = float(K.radius_cached(W))
    return W * (rho / (r + 1e-12))


def er_match(W, sign, rng):
    """Size-matched ER twin with the same unique off-diagonal edge count as W."""
    n, nnz = W.shape[0], W.nnz
    if n < 2 or nnz <= 0:
        return sp.csr_matrix((n, n))
    target = min(int(nnz), n * (n - 1))
    pairs: set[tuple[int, int]] = set()
    batch = max(target * 2, 1024)
    while len(pairs) < target:
        rows = rng.integers(0, n, batch)
        cols = rng.integers(0, n, batch)
        for r, c in zip(rows.tolist(), cols.tolist()):
            if r != c:
                pairs.add((r, c))
                if len(pairs) >= target:
                    break
    rows_a = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=target)
    cols_a = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=target)
    mag = np.abs(rng.standard_normal(target))
    # W is W[post, pre]; sign belongs to the presynaptic column.
    data = mag * sign[cols_a].astype(float)
    return sp.csr_matrix((data, (rows_a, cols_a)), shape=(n, n))


def layer_ports(layer, n):
    l4 = np.where(layer == "L4")[0]
    l5 = np.where(layer == "L5")[0]
    l23 = np.where(layer == "L2/3")[0]
    if len(l4) == 0:
        l4 = l23 if len(l23) else np.arange(min(200, n))
    if len(l5) == 0:
        l5 = l23 if len(l23) else np.arange(n // 2, n)
    return l4, l5


def graft(blocks, seed):
    rng = np.random.default_rng(seed + 7)
    names = [b[0] for b in blocks]
    mats = [b[1] for b in blocks]
    layers = [b[2] for b in blocks]
    sizes = [W.shape[0] for W in mats]
    offsets = np.cumsum([0] + sizes)
    n = int(offsets[-1])
    # Place blocks by index. A LIL slice assignment densifies the block and
    # can fail once a module is a few thousand neurons wide.
    rows, cols, data = [], [], []
    for i, mat in enumerate(mats):
        coo = mat.tocoo()
        shift = int(offsets[i])
        rows.append(coo.row.astype(np.int64) + shift)
        cols.append(coo.col.astype(np.int64) + shift)
        data.append(coo.data.astype(np.float64))
    if data:
        W = sp.coo_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, n),
        ).tolil()
    else:
        W = sp.lil_matrix((n, n))
    fly_i = names.index("fly_cx")
    fly_off = int(offsets[fly_i])
    fly_l4, fly_l5 = layer_ports(layers[fly_i], sizes[fly_i])
    tgt = np.unique(np.concatenate([fly_l4, fly_l5])) + fly_off
    for i, name in enumerate(names):
        if name == "fly_cx":
            continue
        l4, l5 = layer_ports(layers[i], sizes[i])
        l4g = l4 + int(offsets[i])
        l5g = l5 + int(offsets[i])
        n_out = min(3000, max(100, len(l5) * 4))
        n_in = min(3000, max(100, len(l4) * 4))
        br_from = rng.choice(l5g, n_out, replace=True)
        br_to = rng.choice(tgt, n_out, replace=True)
        for r, c, d in zip(br_to, br_from, rng.standard_normal(n_out) * BRIDGE_SIGMA):
            W[r, c] += d
        a_from = rng.choice(tgt, n_in, replace=True)
        a_to = rng.choice(l4g, n_in, replace=True)
        for r, c, d in zip(a_to, a_from, rng.standard_normal(n_in) * BRIDGE_SIGMA):
            W[r, c] += d
    W = scale(W.tocsr(), RHO)
    drive = []
    for i, layer in enumerate(layers):
        l4, _ = layer_ports(layer, sizes[i])
        drive.append(l4 + int(offsets[i]))
    drive = np.unique(np.concatenate(drive))
    return W, drive


def build(arm, seed):
    rng = np.random.default_rng(seed + 101)
    if arm == "FLY_CX_FIXED":
        W, sign, layer = load_mod("fly_cx")
        W = scale(W, RHO)
        l4, _ = layer_ports(layer, W.shape[0])
        return W, l4
    blocks = []
    for name in ("mouse", "human", "fly_cx"):
        W, sign, layer = load_mod(name)
        if arm == "ER_FIXED":
            W = er_match(W, sign, rng)
        blocks.append((name, scale(W, 1.0), layer))
    return graft(blocks, seed)


def fixed_delays(W, seed):
    rng = np.random.default_rng(seed + 909)
    coo = W.tocoo()
    delay = rng.integers(1, DMAX + 1, coo.nnz).astype(np.int32)
    return coo, delay


class DelayNet:
    def __init__(self, W, seed):
        coo, delay = fixed_delays(W, seed)
        self.n = W.shape[0]
        self.buckets = []
        for d in range(1, DMAX + 1):
            m = delay == d
            if m.any():
                self.buckets.append(
                    sp.csr_matrix((coo.data[m], (coo.row[m], coo.col[m])), shape=(self.n, self.n))
                )
            else:
                self.buckets.append(None)
        self.buf = np.zeros((DMAX + 1, self.n))
        self.t = 0

    def step(self, drive):
        self.t += 1
        h = np.zeros(self.n)
        for i, Wd in enumerate(self.buckets):
            if Wd is None:
                continue
            src = (self.t - (i + 1)) % (DMAX + 1)
            h += Wd @ self.buf[src]
        y = np.tanh(h + drive)
        self.buf[self.t % (DMAX + 1)] = y
        return y


def run_states(W, seed, drive_idx, U):
    rng = np.random.default_rng(seed + 17)
    n = W.shape[0]
    win = np.zeros((n, U.shape[1] if U.ndim == 2 else 1))
    win[drive_idx] = rng.standard_normal((len(drive_idx), win.shape[1])) * 0.5
    bias = rng.standard_normal(n) * 0.1
    net = DelayNet(W, seed)
    X = np.empty((len(U), n))
    x = np.zeros(n)
    multi = U.ndim == 2
    for t in range(len(U)):
        drive = win @ U[t] + bias if multi else win[:, 0] * U[t] + bias
        y = net.step(drive)
        x = (1.0 - LEAK) * x + LEAK * y
        net.buf[net.t % (DMAX + 1)] = x
        X[t] = x
    return X


def nrmse_or_score(task, X, target, alpha):
    wash, tr = 200, 1500 if task != "PC_HARD" else 800
    if task == "PC_HARD":
        B = K.ridge(X[wash:tr], target[wash:tr], alpha)
        pred = K.pred(X[tr:], B)
        yt = target[tr:]
        return float(1 - ((yt - pred) ** 2).sum() / (((yt - yt.mean(0)) ** 2).sum() + 1e-12))
    B = K.ridge(X[wash:wash + tr], target[wash:wash + tr], alpha)
    pred = K.pred(X[wash + tr:], B)
    yt = target[wash + tr:]
    if task == "MC":
        return float(
            sum(np.nan_to_num(np.corrcoef(pred[:, k], yt[:, k])[0, 1]) ** 2 for k in range(yt.shape[1]))
        )
    return float(np.sqrt(np.mean((pred - yt) ** 2)) / (np.std(yt) + 1e-12))


def task_xy(task, seed):
    rng = np.random.default_rng(seed + 1000)
    if task == "MC":
        T, D = 2200, 100
        u = rng.uniform(-1, 1, T)
        Y = np.stack([np.roll(u, k) for k in range(1, D + 1)], 1)
        return u, Y
    if task == "NARMA":
        T = 2200
        u = rng.uniform(0, 0.5, T)
        y = np.zeros(T)
        for i in range(10, T - 1):
            y[i + 1] = 0.3 * y[i] + 0.05 * y[i] * y[i - 9:i + 1].sum() + 1.5 * u[i - 9] * u[i] + 0.1
        return u, y
    T = 1200
    theta = np.linspace(0, 8 * np.pi, T)
    clean = np.stack([np.cos(theta), np.sin(theta)], 1)
    noisy = clean + PC_HARD_NOISE * rng.standard_normal(clean.shape)
    return noisy, clean


_STATE_CACHE = {}


def states_for(arm, task, seed):
    key = (arm, task, seed)
    if key not in _STATE_CACHE:
        W, drive = build(arm, seed)
        U, Y = task_xy(task, seed)
        if task == "PC_HARD":
            rng = np.random.default_rng(seed + 333)
            k = max(1, int(round(PC_HARD_CUE * len(drive))))
            drive_idx = rng.choice(drive, size=min(k, len(drive)), replace=False)
        else:
            drive_idx = drive
        X = run_states(W, seed, drive_idx, np.asarray(U))
        _STATE_CACHE[key] = (X, Y)
    return _STATE_CACHE[key]


def eval_one(arm, task, seed, alpha):
    X, Y = states_for(arm, task, seed)
    return nrmse_or_score(task, X, Y, alpha)


def better(task, a, b):
    return a > b if task != "NARMA" else a < b


def main():
    t0 = time.time()
    chosen = {}
    rows = []
    for arm in ARMS:
        for task in TASKS:
            best_alpha = ALPHAS[0]
            best_score = None
            for alpha in ALPHAS:
                scores = [eval_one(arm, task, seed, alpha) for seed in TUNE_SEEDS]
                mean = float(np.mean(scores))
                print(f"tune {arm} {task} alpha={alpha} mean={mean:.4f}", flush=True)
                if best_score is None or better(task, mean, best_score):
                    best_score = mean
                    best_alpha = alpha
            chosen[f"{arm}:{task}"] = best_alpha
            for seed in TUNE_SEEDS:
                _STATE_CACHE.pop((arm, task, seed), None)
            for seed in SEEDS:
                score = eval_one(arm, task, seed, best_alpha)
                row = {"arm": arm, "task": task, "seed": seed, "alpha": best_alpha, "score": score}
                rows.append(row)
                with JF.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"eval {arm} {task} seed={seed} {score:.4f}", flush=True)
    summary = {"chosen_alpha": chosen, "rows": rows, "elapsed_sec": time.time() - t0}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("done", summary["elapsed_sec"], flush=True)


if __name__ == "__main__":
    if JF.exists():
        JF.unlink()
    main()

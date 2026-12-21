"""Classical solver arms for Y/Z/G vs strong baselines. No QPU."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

# Y/Z/G primitives
PRIM = Path("/workspace/pr164/quantacap/src")
sys.path.insert(0, str(PRIM))
from quantacap.primitives.ybit import YBit
from quantacap.primitives.zbit import ZBit
from quantacap.primitives.ggraph import GGraph

ADAPTER_DIR = Path("/workspace/yzg_classical/results/adapters")
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)


def _clip_p(p: np.ndarray, lo: float = 1e-3, hi: float = 1.0 - 1e-3) -> np.ndarray:
    return np.clip(p, lo, hi)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def uniform_search(evaluate: Callable, n: int, budget: int, rng: np.random.Generator):
    best, best_x, evals = -1e300, None, 0
    hist = []
    t0 = time.perf_counter()
    while evals < budget:
        x = (rng.random(n) < 0.5).astype(np.int8)
        sc = evaluate(x)
        evals += 1
        if sc > best:
            best, best_x = sc, x.copy()
        if evals % max(1, budget // 10) == 0 or evals == budget:
            hist.append((evals, best))
    return {"best": best, "best_x": best_x, "evals": evals, "wall": time.perf_counter() - t0, "hist": hist}


def sim_anneal(evaluate: Callable, n: int, budget: int, rng: np.random.Generator, temp0: float = 1.0):
    x = (rng.random(n) < 0.5).astype(np.int8)
    cur = evaluate(x)
    best, best_x, evals = cur, x.copy(), 1
    temp = temp0
    hist = []
    t0 = time.perf_counter()
    while evals < budget:
        i = int(rng.integers(0, n))
        x[i] = 1 - x[i]
        sc = evaluate(x)
        evals += 1
        dE = -(sc - cur)  # minimize energy-like; we maximize sc
        if sc >= cur or rng.random() < math.exp(-max(dE, 0.0) / max(temp, 1e-9)):
            cur = sc
        else:
            x[i] = 1 - x[i]
        if cur > best:
            best, best_x = cur, x.copy()
        temp *= 0.995
        if evals % max(1, budget // 10) == 0 or evals == budget:
            hist.append((evals, best))
    return {"best": best, "best_x": best_x, "evals": evals, "wall": time.perf_counter() - t0, "hist": hist}


def greedy_ls(evaluate: Callable, n: int, budget: int, rng: np.random.Generator):
    best, best_x, evals = -1e300, None, 0
    hist = []
    t0 = time.perf_counter()
    while evals < budget:
        x = (rng.random(n) < 0.5).astype(np.int8)
        cur = evaluate(x)
        evals += 1
        improved = True
        while improved and evals < budget:
            improved = False
            for i in rng.permutation(n):
                if evals >= budget:
                    break
                x[i] = 1 - x[i]
                sc = evaluate(x)
                evals += 1
                if sc > cur:
                    cur = sc
                    improved = True
                else:
                    x[i] = 1 - x[i]
        if cur > best:
            best, best_x = cur, x.copy()
        if evals % max(1, budget // 10) == 0 or evals >= budget:
            hist.append((min(evals, budget), best))
    return {"best": best, "best_x": best_x, "evals": min(evals, budget), "wall": time.perf_counter() - t0, "hist": hist}


def parallel_temper(evaluate: Callable, n: int, budget: int, rng: np.random.Generator, n_replicas: int = 4):
    temps = np.geomspace(0.05, 2.0, n_replicas)
    xs = [(rng.random(n) < 0.5).astype(np.int8) for _ in range(n_replicas)]
    curs = [evaluate(x) for x in xs]
    evals = n_replicas
    best = max(curs)
    best_x = xs[int(np.argmax(curs))].copy()
    hist = []
    t0 = time.perf_counter()
    while evals < budget:
        # local moves
        for r in range(n_replicas):
            if evals >= budget:
                break
            i = int(rng.integers(0, n))
            xs[r][i] = 1 - xs[r][i]
            sc = evaluate(xs[r])
            evals += 1
            dE = -(sc - curs[r])
            T = float(temps[r])
            if sc >= curs[r] or rng.random() < math.exp(-max(dE, 0.0) / max(T, 1e-9)):
                curs[r] = sc
            else:
                xs[r][i] = 1 - xs[r][i]
            if curs[r] > best:
                best, best_x = curs[r], xs[r].copy()
        # swap neighbors
        for r in range(n_replicas - 1):
            if evals >= budget:
                break
            # Metropolis swap on scores (maximize)
            beta_i, beta_j = 1.0 / max(temps[r], 1e-9), 1.0 / max(temps[r + 1], 1e-9)
            # energy E = -score
            d = (beta_i - beta_j) * (-curs[r] + curs[r + 1])
            if d <= 0 or rng.random() < math.exp(-d):
                xs[r], xs[r + 1] = xs[r + 1], xs[r]
                curs[r], curs[r + 1] = curs[r + 1], curs[r]
        if evals % max(1, budget // 10) == 0 or evals >= budget:
            hist.append((min(evals, budget), best))
    return {"best": best, "best_x": best_x, "evals": min(evals, budget), "wall": time.perf_counter() - t0, "hist": hist}


def classical_pair_search(
    evaluate: Callable,
    n: int,
    budget: int,
    rng: np.random.Generator,
    structure: np.ndarray | None = None,
):
    """Pairwise-correlated sampler: fit a quick pairwise model on a small probe,
    then sample. Probe uses part of budget so total evals == budget.
    """
    t0 = time.perf_counter()
    probe = max(20, min(budget // 5, 100))
    X = np.zeros((probe, n), dtype=np.int8)
    scores = np.zeros(probe)
    for i in range(probe):
        X[i] = (rng.random(n) < 0.5).astype(np.int8)
        scores[i] = evaluate(X[i])
    # elite for fitting
    k = max(5, probe // 5)
    elite_idx = np.argpartition(scores, -k)[-k:]
    elite = X[elite_idx]
    # empirical means and pairwise correlations -> Gaussian copula Bernoulli
    mu = elite.mean(axis=0)
    mu = _clip_p(mu)
    # correlation of ±1 spins
    S = 2 * elite.astype(np.float64) - 1
    if len(elite) > 1:
        C = np.cov(S.T)
        # PSD fix
        eigvals, eigvecs = np.linalg.eigh(C + 1e-6 * np.eye(n))
        eigvals = np.maximum(eigvals, 1e-6)
        C = eigvecs @ np.diag(eigvals) @ eigvecs.T
    else:
        C = np.eye(n)
    # sample remaining budget
    rem = budget - probe
    best = float(scores.max())
    best_x = X[int(np.argmax(scores))].copy()
    hist = [(probe, best)]
    # Cholesky
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        L = np.eye(n)
    # thresholds from mu via Phi^{-1}
    from scipy.stats import norm

    thr = norm.ppf(mu)
    # Standardize C to correlation (unit diagonal) for copula thresholds
    d = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    Ccorr = C / np.outer(d, d)
    np.fill_diagonal(Ccorr, 1.0)
    try:
        L = np.linalg.cholesky(Ccorr + 1e-8 * np.eye(n))
    except np.linalg.LinAlgError:
        L = np.eye(n)
    for t in range(rem):
        z = L @ rng.normal(size=n)
        x = (z <= thr).astype(np.int8)  # P(z_i<=thr_i)=mu_i when marginal N(0,1)
        sc = evaluate(x)
        if sc > best:
            best, best_x = sc, x.copy()
        if (probe + t + 1) % max(1, budget // 10) == 0 or (probe + t + 1) == budget:
            hist.append((probe + t + 1, best))
    return {"best": best, "best_x": best_x, "evals": budget, "wall": time.perf_counter() - t0, "hist": hist}


# ---------------------------------------------------------------------------
# CEM and Y/Z/G variants
# ---------------------------------------------------------------------------

def _sample_bernoulli(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(len(p)) < p).astype(np.int8)


def cem_search(
    evaluate: Callable,
    n: int,
    budget: int,
    rng: np.random.Generator,
    alpha: float = 0.7,
    elite_frac: float = 0.2,
    p0: np.ndarray | None = None,
):
    p = _clip_p(np.full(n, 0.5) if p0 is None else p0.astype(np.float64).copy())
    pop = max(20, n)
    best, best_x, evals = -1e300, None, 0
    hist = []
    t0 = time.perf_counter()
    while evals < budget:
        batch = min(pop, budget - evals)
        X = np.stack([_sample_bernoulli(p, rng) for _ in range(batch)])
        scores = np.array([evaluate(X[i]) for i in range(batch)])
        evals += batch
        for i in range(batch):
            if scores[i] > best:
                best, best_x = float(scores[i]), X[i].copy()
        k = max(2, int(math.ceil(elite_frac * batch)))
        elite = X[np.argpartition(scores, -k)[-k:]]
        p = _clip_p((1 - alpha) * p + alpha * elite.mean(axis=0))
        if evals % max(1, budget // 10) < batch or evals >= budget:
            hist.append((evals, best))
    return {"best": best, "best_x": best_x, "evals": evals, "wall": time.perf_counter() - t0, "hist": hist, "p_final": p}


def _ybit_prob(f: float, zbit: ZBit | None, lam: float = 0.85) -> float:
    """Map elite fraction f to a YBit-adjusted probability."""
    f = float(np.clip(f, 1e-6, 1 - 1e-6))
    alpha = complex(math.sqrt(1 - f), 0.0)
    beta = complex(math.sqrt(f), 0.0)
    if zbit is None:
        # Neutral ZBit far left → bias_sigma near 0 or 1 depending; use fixed seed side left mild
        zbit = ZBit(seed=0, side="left")
    y = YBit(alpha_beta=(alpha, beta), zbit=zbit, lam=lam, eps_phase=0.02, bias_k=1.0)
    return float(y.adjusted_prob_1())


def y_family_search(
    evaluate: Callable,
    n: int,
    budget: int,
    rng: np.random.Generator,
    mode: str = "y",  # y | yz | yzg
    structure: np.ndarray | None = None,
    alpha: float = 0.7,
    elite_frac: float = 0.2,
    p0: np.ndarray | None = None,
    trial_seed: int = 0,
):
    assert mode in {"y", "yz", "yzg"}
    p = _clip_p(np.full(n, 0.5) if p0 is None else p0.astype(np.float64).copy())
    pop = max(20, n)
    best, best_x, evals = -1e300, None, 0
    hist = []
    t0 = time.perf_counter()

    # GGraph relevance over problem structure
    relevance = np.ones(n)
    if mode == "yzg" and structure is not None:
        # Build a small GGraph; map problem nodes → G nodes via structure neighbors
        g = GGraph(n=max(n, 32), out_degree=min(3, max(1, n - 1)), gamma=0.87, seed=trial_seed + 7)
        # For each variable, use influence of seed_id based on its high-weight neighbors
        for i in range(n):
            nbrs = np.where(structure[i] > 0)[0]
            key = f"var:{i}:nbrs:{','.join(map(str, sorted(nbrs[:5])))}"
            even, odd = g.influence(key)
            # relevance in (0.5, 1.5)-ish
            relevance[i] = 0.5 + even + odd  # ~1.5 always actually; use even-odd contrast
            relevance[i] = 1.0 + 0.5 * (even - odd)  # in [0.5, 1.5]
        relevance = np.clip(relevance, 0.5, 1.5)

    while evals < budget:
        batch = min(pop, budget - evals)
        # YZ: mix ZBit bias into sampling probs slightly
        p_sample = p.copy()
        if mode in {"yz", "yzg"}:
            for i in range(n):
                zb = ZBit(seed=trial_seed * 10007 + i, side="auto")
                bias = zb.bias_sigma(1.0)
                p_sample[i] = float(np.clip(0.9 * p[i] + 0.1 * bias, 1e-3, 1 - 1e-3))
        X = np.stack([_sample_bernoulli(p_sample, rng) for _ in range(batch)])
        scores = np.array([evaluate(X[i]) for i in range(batch)])
        evals += batch
        for i in range(batch):
            if scores[i] > best:
                best, best_x = float(scores[i]), X[i].copy()
        k = max(2, int(math.ceil(elite_frac * batch)))
        elite = X[np.argpartition(scores, -k)[-k:]]
        f = elite.mean(axis=0)
        p_new = np.zeros(n)
        for i in range(n):
            if mode == "y":
                zb = ZBit(seed=0, side="left")  # fixed neutral-ish
                p_new[i] = _ybit_prob(float(f[i]), zb, lam=0.85)
            else:
                zb = ZBit(seed=trial_seed * 10007 + i, side="auto")
                p_new[i] = _ybit_prob(float(f[i]), zb, lam=0.85)
        # GGraph reweights step size
        if mode == "yzg":
            step = alpha * relevance
            p = _clip_p((1 - step) * p + step * p_new)
        else:
            p = _clip_p((1 - alpha) * p + alpha * p_new)
        if evals % max(1, budget // 10) < batch or evals >= budget:
            hist.append((evals, best))
    return {"best": best, "best_x": best_x, "evals": evals, "wall": time.perf_counter() - t0, "hist": hist, "p_final": p}


def save_adapter(key: str, p: np.ndarray, meta: dict | None = None):
    path = ADAPTER_DIR / f"{key}.json"
    payload = {"p": p.tolist(), "meta": meta or {}, "ts": time.time()}
    path.write_text(json.dumps(payload))
    return path


def load_adapter(key: str) -> np.ndarray | None:
    path = ADAPTER_DIR / f"{key}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return np.asarray(data["p"], dtype=np.float64)


def run_arm(
    arm: str,
    evaluate: Callable,
    n: int,
    budget: int,
    rng: np.random.Generator,
    structure: np.ndarray | None = None,
    trial_seed: int = 0,
    adapter_key: str | None = None,
    p0: np.ndarray | None = None,
):
    if arm == "uniform":
        return uniform_search(evaluate, n, budget, rng)
    if arm == "sim_anneal":
        return sim_anneal(evaluate, n, budget, rng)
    if arm == "greedy_ls":
        return greedy_ls(evaluate, n, budget, rng)
    if arm == "parallel_temper":
        return parallel_temper(evaluate, n, budget, rng)
    if arm == "classical_pair":
        return classical_pair_search(evaluate, n, budget, rng, structure)
    if arm == "cem":
        return cem_search(evaluate, n, budget, rng, p0=p0)
    if arm == "y_only":
        return y_family_search(evaluate, n, budget, rng, mode="y", structure=structure, trial_seed=trial_seed, p0=p0)
    if arm == "y_z":
        return y_family_search(evaluate, n, budget, rng, mode="yz", structure=structure, trial_seed=trial_seed, p0=p0)
    if arm == "y_z_g":
        return y_family_search(evaluate, n, budget, rng, mode="yzg", structure=structure, trial_seed=trial_seed, p0=p0)
    if arm == "yzg_adapter":
        # Warm-start from caller-provided p0 (previous graph), else cold.
        if p0 is not None and len(p0) != n:
            p0 = None
        return y_family_search(
            evaluate, n, budget, rng, mode="yzg", structure=structure, trial_seed=trial_seed, p0=p0
        )
    raise ValueError(f"unknown arm {arm}")

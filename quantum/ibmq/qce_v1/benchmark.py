#!/usr/bin/env python3
"""MaxCut optimization benchmark across QCE v1 arms. Preregistered win criteria."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
BENCH = ROOT / "bench"
BENCH.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from maxcut import erdos_renyi, cycle_plus_chords, cut_value_fast, brute_opt, approx_ratio
from learn import (
    gibbs_sample_ising,
    sample_autoregressive,
    sample_from_counts,
    fit_autoregressive,
)
from circuits import qaoa_maxcut

# ---- locked budget ----
B = 200  # evaluations per arm per (graph, seed)
N_GRAPHS = 10
SEEDS_PER_GRAPH = 3  # -> 30 paired comparisons (>=20 required)
N_QUBITS = 8


def load_ising(path):
    z = np.load(path, allow_pickle=True)
    d = {"h": z["h"], "J": z["J"]}
    if "K" in z.files:
        d["K"] = z["K"]
        d["trips"] = [tuple(map(int, t)) for t in z["trips"]]
    return d


def sa_search(A, budget, rng, temp0=1.0):
    n = A.shape[0]
    x = (rng.random(n) < 0.5).astype(np.int8)
    cur = cut_value_fast(A, x)
    best_x, best = x.copy(), cur
    temp = temp0
    evals = 1
    while evals < budget:
        i = int(rng.integers(0, n))
        x[i] = 1 - x[i]
        sc = cut_value_fast(A, x)
        evals += 1
        dE = -(sc - cur)  # maximize cut -> minimize -cut
        if sc >= cur or rng.random() < np.exp(-max(dE, 0) / max(temp, 1e-6)):
            cur = sc
        else:
            x[i] = 1 - x[i]
        if cur > best:
            best, best_x = cur, x.copy()
        temp *= 0.985
    return best_x, best, evals


def greedy_restart(A, budget, rng):
    n = A.shape[0]
    evals = 0
    best_x = None
    best = -1.0
    while evals < budget:
        x = (rng.random(n) < 0.5).astype(np.int8)
        cur = cut_value_fast(A, x)
        evals += 1
        improved = True
        while improved and evals < budget:
            improved = False
            order = rng.permutation(n)
            for i in order:
                if evals >= budget:
                    break
                x[i] = 1 - x[i]
                sc = cut_value_fast(A, x)
                evals += 1
                if sc > cur:
                    cur = sc
                    improved = True
                else:
                    x[i] = 1 - x[i]
        if cur > best:
            best, best_x = cur, x.copy()
    return best_x, best, evals


def best_of_samples(A, samples, opt):
    """Evaluate up to B samples; return best approx ratio and cut."""
    best_c = -1.0
    best_r = 0.0
    for row in samples:
        c = cut_value_fast(A, row)
        if c > best_c:
            best_c = c
            best_r = c / opt if opt > 0 else 0.0
    return best_r, best_c


def ideal_qaoa_samples(A, n_samples, rng, angles=((0.7, 0.4),)):
    """Sample from ideal QAOA statevector via Qiskit Aer / statevector probs."""
    from qiskit.quantum_info import Statevector

    # mix a few angle settings
    probs = None
    for g, b in angles:
        qc = qaoa_maxcut(A, [g], [b])
        qc_nom = qc.remove_final_measurements(inplace=False)
        sv = Statevector.from_instruction(qc_nom)
        p = np.abs(sv.data) ** 2
        probs = p if probs is None else probs + p
    probs = probs / probs.sum()
    n = A.shape[0]
    idx = rng.choice(2**n, size=n_samples, replace=True, p=probs)
    X = np.zeros((n_samples, n), dtype=np.int8)
    for r, v in enumerate(idx):
        for c in range(n):
            # big-endian qubit0 leftmost matches our labels
            X[r, c] = (v >> (n - 1 - c)) & 1
    return X


def noisy_aer_samples(A, n_samples, rng, backend_name_hint="ibm_marrakesh"):
    """Try Aer noise model from saved calibration; fallback to depolarizing."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    qc = qaoa_maxcut(A, [0.7], [0.4])
    # simple noise
    nm = NoiseModel()
    err1 = depolarizing_error(0.001, 1)
    err2 = depolarizing_error(0.01, 2)
    nm.add_all_qubit_quantum_error(err1, ["rx", "ry", "rz", "h", "x", "sx"])
    nm.add_all_qubit_quantum_error(err2, ["cx", "cz"])
    sim = AerSimulator(noise_model=nm)
    tqc = transpile(qc, sim, optimization_level=1, seed_transpiler=0)
    job = sim.run(tqc, shots=n_samples, seed_simulator=int(rng.integers(0, 1e9)))
    counts = job.result().get_counts()
    # normalize endian
    n = A.shape[0]
    out_counts = {}
    for k, v in counts.items():
        kk = k.replace(" ", "")
        if len(kk) < n:
            kk = kk.zfill(n)
        label = kk[::-1]
        out_counts[label] = out_counts.get(label, 0) + int(v)
    return sample_from_counts(out_counts, n, n_samples, rng)


def make_graphs(rng):
    graphs = []
    # fixed collection-like
    graphs.append(("cycle_chords", cycle_plus_chords(N_QUBITS)))
    for i in range(N_GRAPHS - 1):
        p = float(rng.uniform(0.35, 0.55))
        graphs.append((f"er_{i}_p{p:.2f}", erdos_renyi(N_QUBITS, p, rng)))
    return graphs


def run():
    rng_master = np.random.default_rng(123)
    pair = load_ising(MODELS / "ising_pair.npz")
    trip = load_ising(MODELS / "ising_trip.npz")
    with open(MODELS / "ar.json") as f:
        ar_raw = json.load(f)
    ar = {
        "n": ar_raw["n"],
        "params": [{"a": p["a"], "w": np.array(p["w"], dtype=np.float64)} for p in ar_raw["params"]],
    }
    with open(DATA / "hw_counts.json") as f:
        hw_counts = json.load(f)
    # pool 8q counts
    pooled = {}
    for name, cts in hw_counts.items():
        # detect width
        if not cts:
            continue
        nbits = len(next(iter(cts)))
        if nbits != 8:
            continue
        for k, v in cts.items():
            pooled[k] = pooled.get(k, 0) + v

    graphs = make_graphs(rng_master)
    # precompute OPT
    opts = {}
    for name, A in graphs:
        opt, _ = brute_opt(A)
        opts[name] = opt
        print(f"graph {name}: edges={int(A.sum()/2)} OPT={opt}")

    arms = ["uniform", "classical_pair", "classical_triplet", "ideal_qaoa", "noisy_aer", "raw_hw", "learned_hw", "sa_greedy"]
    records = []

    t0 = time.time()
    trial = 0
    for gname, A in graphs:
        opt = opts[gname]
        for s_i in range(SEEDS_PER_GRAPH):
            seed = int(rng_master.integers(0, 1_000_000_000))
            rng = np.random.default_rng(seed)
            row = {"graph": gname, "seed": seed, "opt": opt, "B": B}
            # (a) uniform
            U = (rng.random((B, N_QUBITS)) < 0.5).astype(np.int8)
            r, c = best_of_samples(A, U, opt)
            row["uniform"] = r
            row["uniform_cut"] = c
            # (b2) classical pair
            S = gibbs_sample_ising(pair["h"], pair["J"], B, rng, burn=30, thin=2)
            r, c = best_of_samples(A, S, opt)
            row["classical_pair"] = r
            # (b3) classical triplet
            S = gibbs_sample_ising(trip["h"], trip["J"], B, rng, burn=30, thin=2, K=trip["K"], trips=trip["trips"])
            r, c = best_of_samples(A, S, opt)
            row["classical_triplet"] = r
            # (c) ideal qaoa — for THIS graph
            S = ideal_qaoa_samples(A, B, rng)
            r, c = best_of_samples(A, S, opt)
            row["ideal_qaoa"] = r
            # (d) noisy aer
            try:
                S = noisy_aer_samples(A, B, rng)
                r, c = best_of_samples(A, S, opt)
            except Exception as e:
                print("noisy_aer fail", e)
                r = float("nan")
            row["noisy_aer"] = r
            # (e) raw hw resample
            S = sample_from_counts(pooled, N_QUBITS, B, rng)
            r, c = best_of_samples(A, S, opt)
            row["raw_hw"] = r
            # (f) learned_hw — primary: AR fit to HW (higher-order sequential); also report Ising-trip as it is the classical_triplet twin
            # Prereg: learned generator from HW. Use AR as primary "learned" (captures higher-order via conditionals).
            S = sample_autoregressive(ar, B, rng)
            r, c = best_of_samples(A, S, opt)
            row["learned_hw"] = r
            # also Ising-trip resample labeled learned_ising (exploratory)
            S = gibbs_sample_ising(trip["h"], trip["J"], B, rng, burn=30, thin=2, K=trip["K"], trips=trip["trips"])
            r2, _ = best_of_samples(A, S, opt)
            row["learned_ising_trip"] = r2  # exploratory; same model as b3 — should match
            # (g) SA + greedy hybrid: half budget each, take best
            _, c_sa, _ = sa_search(A, B // 2, rng)
            _, c_gr, _ = greedy_restart(A, B - B // 2, np.random.default_rng(seed + 1))
            best_c = max(c_sa, c_gr)
            row["sa_greedy"] = best_c / opt if opt > 0 else 0.0

            records.append(row)
            trial += 1
            print(f"[{trial}] {gname} seed={seed}: f={row['learned_hw']:.3f} b2={row['classical_pair']:.3f} b3={row['classical_triplet']:.3f} a={row['uniform']:.3f} g={row['sa_greedy']:.3f}")

    # aggregate
    def col(name):
        return np.array([r[name] for r in records], dtype=np.float64)

    summary = {"B": B, "n_trials": len(records), "arms": {}}
    for a in arms:
        v = col(a)
        summary["arms"][a] = {
            "mean": float(np.nanmean(v)),
            "sem": float(np.nanstd(v, ddof=1) / np.sqrt(np.sum(~np.isnan(v)))),
            "std": float(np.nanstd(v, ddof=1)),
            "median": float(np.nanmedian(v)),
        }

    f = col("learned_hw")
    b2 = col("classical_pair")
    b3 = col("classical_triplet")
    bmax = np.maximum(b2, b3)
    delta = f - bmax
    # one-sided Wilcoxon: H1: f > bmax
    try:
        w_stat, w_p_two = stats.wilcoxon(f, bmax, zero_method="wilcox", alternative="two-sided")
        w_stat1, w_p = stats.wilcoxon(f, bmax, zero_method="wilcox", alternative="greater")
    except ValueError as e:
        w_stat, w_p, w_p_two = float("nan"), 1.0, 1.0
        print("wilcoxon issue:", e)

    mean_delta = float(np.mean(delta))
    win = (mean_delta >= 0.005) and (w_p < 0.05)

    summary["primary"] = {
        "mean_learned_hw": float(np.mean(f)),
        "mean_best_classical_corr": float(np.mean(bmax)),
        "mean_delta_f_minus_best_b": mean_delta,
        "wilcoxon_greater_p": float(w_p),
        "wilcoxon_two_sided_p": float(w_p_two),
        "win_prereg": bool(win),
        "criterion": "mean_delta>=0.005 AND wilcoxon_greater p<0.05",
    }
    summary["seconds"] = time.time() - t0

    with open(BENCH / "records.json", "w") as fh:
        json.dump(records, fh, indent=2)
    with open(BENCH / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"WIN={win} mean_delta={mean_delta:.4f} p={w_p:.4g}")
    return summary


if __name__ == "__main__":
    run()

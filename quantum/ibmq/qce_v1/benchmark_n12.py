#!/usr/bin/env python3
"""Harder MaxCut n=12 benchmark — ceiling-aware follow-up (same arms/B, prereg allows n=12)."""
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
sys.path.insert(0, str(ROOT))

from maxcut import erdos_renyi, cycle_plus_chords, cut_value_fast, brute_opt
from learn import (
    fit_ising_pairwise,
    fit_ising_triplet,
    fit_autoregressive,
    empirics,
    gibbs_sample_ising,
    sample_autoregressive,
    sample_from_counts,
)
from circuits import qaoa_maxcut

B = 200
N_GRAPHS = 10
SEEDS_PER_GRAPH = 3
N = 12


def ideal_qaoa_samples(A, n_samples, rng):
    from qiskit.quantum_info import Statevector

    probs = None
    for g, b in ((0.6, 0.35), (0.9, 0.5)):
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
            X[r, c] = (v >> (n - 1 - c)) & 1
    return X


def noisy_aer_samples(A, n_samples, rng):
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    qc = qaoa_maxcut(A, [0.7], [0.4])
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.001, 1), ["rx", "ry", "rz", "h", "x", "sx"])
    nm.add_all_qubit_quantum_error(depolarizing_error(0.01, 2), ["cx", "cz"])
    sim = AerSimulator(noise_model=nm)
    tqc = transpile(qc, sim, optimization_level=1, seed_transpiler=0)
    counts = sim.run(tqc, shots=n_samples, seed_simulator=int(rng.integers(0, 1e9))).result().get_counts()
    n = A.shape[0]
    out = {}
    for k, v in counts.items():
        kk = k.replace(" ", "").zfill(n)[-n:]
        label = kk[::-1]
        out[label] = out.get(label, 0) + int(v)
    return sample_from_counts(out, n, n_samples, rng)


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
        dE = -(sc - cur)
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
    best_x, best = None, -1.0
    while evals < budget:
        x = (rng.random(n) < 0.5).astype(np.int8)
        cur = cut_value_fast(A, x)
        evals += 1
        improved = True
        while improved and evals < budget:
            improved = False
            for i in rng.permutation(n):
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
    best_c = -1.0
    for row in samples:
        c = cut_value_fast(A, row)
        if c > best_c:
            best_c = c
    return (best_c / opt if opt > 0 else 0.0), best_c


def main():
    rng = np.random.default_rng(99)
    X12 = np.load(DATA / "bits_pool_12.npy")
    print("fitting 12q models on", X12.shape)
    if len(X12) > 4096:
        Xfit = X12[rng.choice(len(X12), 4096, replace=False)]
    else:
        Xfit = X12
    emp = empirics(Xfit)
    pair = fit_ising_pairwise(Xfit)
    trip = fit_ising_triplet(Xfit, emp["trips"])
    ar = fit_autoregressive(Xfit)
    print(f"pair nll={pair['nll']:.3f} trip={trip['nll']:.3f} ar={ar['nll']:.3f}")
    np.savez(MODELS / "ising_pair_12.npz", h=pair["h"], J=pair["J"])
    np.savez(MODELS / "ising_trip_12.npz", h=trip["h"], J=trip["J"], K=trip["K"], trips=np.array(trip["trips"]))

    with open(DATA / "hw_counts.json") as f:
        hw_counts = json.load(f)
    pooled = hw_counts.get("hea_12_l2", {})

    graphs = [("cycle_chords", cycle_plus_chords(N))]
    for i in range(N_GRAPHS - 1):
        p = float(rng.uniform(0.3, 0.45))
        graphs.append((f"er_{i}", erdos_renyi(N, p, rng)))

    opts = {}
    for name, A in graphs:
        opt, _ = brute_opt(A)
        opts[name] = opt
        print(f"graph {name}: edges={int(A.sum()/2)} OPT={opt}")

    records = []
    arms = ["uniform", "classical_pair", "classical_triplet", "ideal_qaoa", "noisy_aer", "raw_hw", "learned_hw", "sa_greedy"]
    t0 = time.time()
    trial = 0
    master = np.random.default_rng(456)
    for gname, A in graphs:
        opt = opts[gname]
        for _ in range(SEEDS_PER_GRAPH):
            seed = int(master.integers(0, 1_000_000_000))
            r = np.random.default_rng(seed)
            row = {"graph": gname, "seed": seed, "opt": opt, "B": B, "n": N}
            U = (r.random((B, N)) < 0.5).astype(np.int8)
            row["uniform"], _ = best_of_samples(A, U, opt)
            S = gibbs_sample_ising(pair["h"], pair["J"], B, r, burn=40, thin=2)
            row["classical_pair"], _ = best_of_samples(A, S, opt)
            S = gibbs_sample_ising(trip["h"], trip["J"], B, r, burn=40, thin=2, K=trip["K"], trips=trip["trips"])
            row["classical_triplet"], _ = best_of_samples(A, S, opt)
            S = ideal_qaoa_samples(A, B, r)
            row["ideal_qaoa"], _ = best_of_samples(A, S, opt)
            try:
                S = noisy_aer_samples(A, B, r)
                row["noisy_aer"], _ = best_of_samples(A, S, opt)
            except Exception as e:
                print("noisy fail", e)
                row["noisy_aer"] = float("nan")
            S = sample_from_counts(pooled, N, B, r)
            row["raw_hw"], _ = best_of_samples(A, S, opt)
            S = sample_autoregressive(ar, B, r)
            row["learned_hw"], _ = best_of_samples(A, S, opt)
            _, c_sa, _ = sa_search(A, B // 2, r)
            _, c_gr, _ = greedy_restart(A, B - B // 2, np.random.default_rng(seed + 7))
            row["sa_greedy"] = max(c_sa, c_gr) / opt
            records.append(row)
            trial += 1
            print(
                f"[{trial}] {gname}: f={row['learned_hw']:.3f} b2={row['classical_pair']:.3f} "
                f"b3={row['classical_triplet']:.3f} a={row['uniform']:.3f} e={row['raw_hw']:.3f} "
                f"c={row['ideal_qaoa']:.3f} g={row['sa_greedy']:.3f}"
            )

    def col(name):
        return np.array([r[name] for r in records], dtype=np.float64)

    summary = {"B": B, "n": N, "n_trials": len(records), "arms": {}}
    for a in arms:
        v = col(a)
        summary["arms"][a] = {
            "mean": float(np.nanmean(v)),
            "sem": float(np.nanstd(v, ddof=1) / np.sqrt(np.sum(~np.isnan(v)))),
            "std": float(np.nanstd(v, ddof=1)),
            "median": float(np.nanmedian(v)),
            "frac_opt": float(np.mean(v >= 1.0 - 1e-9)),
        }
    f, b2, b3 = col("learned_hw"), col("classical_pair"), col("classical_triplet")
    bmax = np.maximum(b2, b3)
    delta = f - bmax
    try:
        _, w_p = stats.wilcoxon(f, bmax, zero_method="wilcox", alternative="greater")
        _, w_p2 = stats.wilcoxon(f, bmax, zero_method="wilcox", alternative="two-sided")
    except ValueError:
        w_p, w_p2 = 1.0, 1.0
    mean_delta = float(np.mean(delta))
    win = (mean_delta >= 0.005) and (w_p < 0.05)
    summary["primary"] = {
        "mean_learned_hw": float(np.mean(f)),
        "mean_best_classical_corr": float(np.mean(bmax)),
        "mean_delta_f_minus_best_b": mean_delta,
        "wilcoxon_greater_p": float(w_p),
        "wilcoxon_two_sided_p": float(w_p2),
        "win_prereg": bool(win),
    }
    # also vs uniform
    u = col("uniform")
    try:
        _, p_u = stats.wilcoxon(f, u, alternative="greater")
    except ValueError:
        p_u = 1.0
    summary["vs_uniform"] = {"mean_delta": float(np.mean(f - u)), "wilcoxon_greater_p": float(p_u)}
    summary["seconds"] = time.time() - t0

    with open(BENCH / "records_n12.json", "w") as fh:
        json.dump(records, fh, indent=2)
    with open(BENCH / "summary_n12.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"WIN={win} mean_delta={mean_delta:.4f} p={w_p:.4g}")


if __name__ == "__main__":
    main()

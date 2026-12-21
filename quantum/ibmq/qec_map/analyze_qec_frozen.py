#!/usr/bin/env python3
"""FROZEN reanalysis for Quantum Error Cartography audit — NO QPU.

Prereg settings enforced:
  - MI permutation test: 2000 shuffles
  - Holdout: all depth-8 mirror circuits (train depths {2,4,16})
  - CET: pairwise + greedy triplets under train BIC (exact enum NLL)
  - All random seeds fixed; script is deterministic given raw bits/

Fixes vs v1 analyze_qec.py / RESULTS:
  - independent NLL reported in BITS (v1 used nats via np.log → unit mismatch)
  - nperm=2000 (v1 call site used 1000)
  - greedy BIC triplet rule with safety cap (v1 call used max_trip=5; report claimed 6)
  - Aer baseline on patch-only 8q NoiseModel from saved calibration (v1 full-backend transpile failed)
  - pairwise/CET fit by exact-MLE refine of PL init (enumeration n=8)
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGS = ROOT / "figs"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
AUDIT = ROOT / "audit"
for p in (FIGS, MODELS, RESULTS, AUDIT):
    p.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))

# ---- frozen constants (prereg) ----
NPERM = 2000
NBOOT_CI = 2000
NBOOT_DELTA = 2000
HOLDOUT_DEPTH = 8
TRAIN_DEPTHS = (2, 4, 16)
MAX_TRIP_CAP = 12  # safety; BIC greedy stops earlier
SEED_BOOT = 0
SEED_PERM_BASE = 50
SEED_FIT = 0
SEED_AER = 123


def load_bits(name: str) -> np.ndarray | None:
    p = DATA / f"bits_{name}.npy"
    return np.load(p) if p.exists() else None


def error_events(bits: np.ndarray) -> np.ndarray:
    return (bits != 0).astype(np.int8)


def mi_plugin(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    if n == 0:
        return 0.0
    joint = np.zeros((2, 2), dtype=np.float64)
    for a, b in zip(x, y):
        joint[int(a), int(b)] += 1
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    mi = 0.0
    for i in range(2):
        for j in range(2):
            if joint[i, j] > 0 and px[i] > 0 and py[j] > 0:
                mi += (joint[i, j] / n) * math.log2((joint[i, j] * n) / (px[i] * py[j]))
    rx = int((px > 0).sum())
    ry = int((py > 0).sum())
    rxy = int((joint > 0).sum())
    mi += (rxy - rx - ry + 1) / (2 * n * math.log(2))
    return float(max(mi, 0.0))


def bootstrap_ci(vals, nboot=NBOOT_CI, alpha=0.05, seed=SEED_BOOT):
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return float("nan"), (float("nan"), float("nan"))
    boots = [float(np.mean(rng.choice(v, size=len(v), replace=True))) for _ in range(nboot)]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.mean(v)), (float(lo), float(hi))


def perm_test_mi(E, pairs, nperm=NPERM, seed=1):
    rng = np.random.default_rng(seed)
    obs = float(np.mean([mi_plugin(E[:, i], E[:, j]) for i, j in pairs]))
    null = []
    for _ in range(nperm):
        Ep = E.copy()
        for c in range(E.shape[1]):
            rng.shuffle(Ep[:, c])
        null.append(float(np.mean([mi_plugin(Ep[:, i], Ep[:, j]) for i, j in pairs])))
    null = np.asarray(null)
    p = float((np.sum(null >= obs) + 1) / (nperm + 1))
    return obs, p, float(null.mean()), float(null.std())


# ---- Exp2 crosstalk ----
def analyze_xtalk():
    meta = json.loads((DATA / "xtalk_pairs.json").read_text())
    target = tuple(meta["target"])
    rates = defaultdict(list)
    for d in (4, 8):
        for s in range(4):
            for tag in ("iso", "sim"):
                bits = load_bits(f"xtalk_{tag}_d{d}_s{s}")
                if bits is None:
                    continue
                E = error_events(bits[:, :2])
                rates[(tag, d)].append(float(E.mean()))
    summary = {}
    for d in (4, 8):
        iso = rates[("iso", d)]
        sim = rates[("sim", d)]
        mi, ci = bootstrap_ci(iso, seed=10 + d)
        ms, cs = bootstrap_ci(sim, seed=20 + d)
        deltas = [sim[i] - iso[i] for i in range(min(len(iso), len(sim)))]
        md, cd = bootstrap_ci(deltas, seed=30 + d) if deltas else (float("nan"), (float("nan"),) * 2)
        rel = md / mi if mi else float("nan")
        # honest note: n=4 paired seeds
        summary[str(d)] = {
            "iso_mean": mi,
            "iso_ci": list(ci),
            "sim_mean": ms,
            "sim_ci": list(cs),
            "delta_mean": md,
            "delta_ci": list(cd),
            "relative_delta": rel,
            "n_paired_seeds": len(deltas),
            "h1_ci_excludes_0": bool(cd[0] > 0) if deltas else False,
            "caveat": "n=4 paired seeds only; CIs are bootstrap over these 4",
        }
    with open(RESULTS / "exp2_xtalk_audit.json", "w") as f:
        json.dump({"target": list(target), "by_depth": summary}, f, indent=2)
    return summary


# ---- Exp3 ----
def analyze_exp3(patch, edges):
    phys = patch
    log_edges = [(phys.index(a), phys.index(b)) for a, b in edges]
    by_depth = {}
    all_train, all_test = [], []
    for d in (2, 4, 8, 16):
        files = sorted(DATA.glob(f"bits_mir_d{d}_s*.npy"))
        mis_adj, Es = [], []
        for fp in files:
            bits = np.load(fp)
            E = error_events(bits)
            Es.append(E)
            mis_adj.append(float(np.mean([mi_plugin(E[:, i], E[:, j]) for i, j in log_edges])))
            if d == HOLDOUT_DEPTH:
                all_test.append(E)
            else:
                all_train.append(E)
        Ecat = np.concatenate(Es, axis=0) if Es else np.zeros((0, len(patch)), dtype=np.int8)
        mean_mi, ci = bootstrap_ci(mis_adj, seed=40 + d)
        obs, p, nmu, nsd = (
            perm_test_mi(Ecat, log_edges, nperm=NPERM, seed=SEED_PERM_BASE + d)
            if len(Ecat)
            else (0.0, 1.0, 0.0, 0.0)
        )
        by_depth[str(d)] = {
            "n_circuits": len(files),
            "n_shots": int(Ecat.shape[0]),
            "mean_adj_MI": mean_mi,
            "MI_ci": list(ci),
            "perm_obs_MI": obs,
            "perm_p": p,
            "perm_n": NPERM,
            "null_mean": nmu,
            "null_std": nsd,
            "mean_flip_rate": float(Ecat.mean()) if len(Ecat) else None,
            "p_floor": 1.0 / (NPERM + 1),
        }
    with open(RESULTS / "exp3_correlations_audit.json", "w") as f:
        json.dump({"by_depth": by_depth, "holdout_depth": HOLDOUT_DEPTH, "nperm": NPERM}, f, indent=2)
    return by_depth, all_train, all_test, log_edges


def analyze_drift():
    pairs = []
    for d in (4, 8):
        for fp in sorted(DATA.glob(f"bits_rep2_d{d}_s*.npy")):
            seed = int(fp.stem.split("_s")[-1])
            mir = DATA / f"bits_mir_d{d}_s{seed}.npy"
            if not mir.exists():
                continue
            A = error_events(np.load(mir))
            B = error_events(np.load(fp))

            def tvd(X, Y):
                def counts(Z):
                    c = defaultdict(int)
                    for row in Z:
                        c[tuple(row.tolist())] += 1
                    return c

                c1, c2 = counts(X), counts(Y)
                keys = set(c1) | set(c2)
                n1, n2 = len(X), len(Y)
                return 0.5 * sum(abs(c1[k] / n1 - c2[k] / n2) for k in keys)

            pairs.append(
                {
                    "depth": d,
                    "seed": seed,
                    "tvd_error_patterns": tvd(A, B),
                    "flip_rate_mir": float(A.mean()),
                    "flip_rate_rep": float(B.mean()),
                }
            )
    out = {
        "matched_pairs": pairs,
        "mean_tvd": float(np.mean([p["tvd_error_patterns"] for p in pairs])) if pairs else None,
    }
    with open(RESULTS / "exp4_drift_audit.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


# ---- models: exact enum helpers ----
def bits_to_index(row) -> int:
    idx = 0
    for i, b in enumerate(row):
        idx |= int(b) << i
    return idx


def empirical_counts(E: np.ndarray) -> np.ndarray:
    d = E.shape[1]
    counts = np.zeros(1 << d, dtype=np.float64)
    for row in E:
        counts[bits_to_index(row)] += 1
    return counts


def pack_params(h, Jdict, Tdict, edges, trips):
    theta = list(h)
    for a, b in edges:
        theta.append(Jdict.get((a, b), Jdict.get((b, a), 0.0)))
    for t in trips:
        theta.append(Tdict.get(tuple(t), 0.0))
    return np.asarray(theta, dtype=float)


def unpack_params(theta, d, edges, trips):
    h = theta[:d].copy()
    J = {}
    o = d
    for a, b in edges:
        J[(a, b)] = float(theta[o])
        o += 1
    T = {}
    for t in trips:
        T[tuple(t)] = float(theta[o])
        o += 1
    return h, J, T


def energies_all(h, J, T, d):
    """Return energy array length 2^d for all bitstrings (bit i = (mask>>i)&1)."""
    nconf = 1 << d
    # s = ±1
    bits = np.zeros((nconf, d), dtype=float)
    for i in range(d):
        bits[:, i] = (np.arange(nconf) >> i) & 1
    s = 2 * bits - 1
    e = -s @ h
    for (a, b), w in J.items():
        e = e - w * s[:, a] * s[:, b]
    for (a, b, c), w in T.items():
        e = e - w * s[:, a] * s[:, b] * s[:, c]
    return e


def nll_bits_from_counts(counts, h, J, T, d):
    e = energies_all(h, J, T, d)
    # logZ = logsumexp(-e)
    m = -e.max()  # careful: use -e for Boltzmann
    # Z = sum exp(-e)
    ne = -e
    mne = ne.max()
    logZ = mne + math.log(np.exp(ne - mne).sum())
    # NLL nats = sum (count_k/N) * (e_k + logZ)
    N = counts.sum()
    nll_nats = float((counts @ (e + logZ)) / N)
    return nll_nats / math.log(2)


def nll_independent_bits(E, model) -> float:
    """Joint NLL under product-Bernoulli, in BITS / shot."""
    p = np.asarray(model["p"], dtype=float)
    ll = E * np.log(p) + (1 - E) * np.log(1 - p)  # nats, summed over qubits
    return float(-ll.sum() / len(E) / math.log(2))


def fit_independent(E):
    p = E.mean(axis=0).clip(1e-6, 1 - 1e-6)
    return {"p": p.tolist()}


def fit_pairwise_pl(E, edges, n_iter=60, lr=0.15, seed=SEED_FIT):
    X = 2 * E.astype(float) - 1
    n, d = X.shape
    rng = np.random.default_rng(seed)
    h = rng.normal(0, 0.01, size=d)
    J = {(a, b): 0.0 for a, b in edges}
    for _ in range(n_iter):
        grads_h = np.zeros(d)
        grads_J = {e: 0.0 for e in J}
        for i in range(d):
            fi = np.full(n, h[i])
            for (a, b), w in J.items():
                if a == i:
                    fi = fi + w * X[:, b]
                elif b == i:
                    fi = fi + w * X[:, a]
            ppos = 1 / (1 + np.exp(-2 * fi))
            grads_h[i] = np.mean(X[:, i] - (2 * ppos - 1))
            for (a, b) in grads_J:
                if a == i:
                    grads_J[(a, b)] += np.mean((X[:, i] - (2 * ppos - 1)) * X[:, b]) / 2
                elif b == i:
                    grads_J[(a, b)] += np.mean((X[:, i] - (2 * ppos - 1)) * X[:, a]) / 2
        h += lr * grads_h
        for e in J:
            J[e] += lr * grads_J[e]
    return h, J


def fit_ising_exact(E, edges, trips=(), pl_init=True):
    """Exact-MLE Ising (+ optional triplets) via L-BFGS on enum NLL."""
    d = E.shape[1]
    counts = empirical_counts(E)
    trips = [tuple(t) for t in trips]
    if pl_init:
        h0, J0 = fit_pairwise_pl(E, edges)
        T0 = {tuple(t): 0.0 for t in trips}
    else:
        h0 = np.zeros(d)
        J0 = {(a, b): 0.0 for a, b in edges}
        T0 = {tuple(t): 0.0 for t in trips}
    x0 = pack_params(h0, J0, T0, edges, trips)

    def obj(theta):
        h, J, T = unpack_params(theta, d, edges, trips)
        return nll_bits_from_counts(counts, h, J, T, d)

    res = minimize(obj, x0, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-10})
    h, J, T = unpack_params(res.x, d, edges, trips)
    model = {
        "h": h.tolist(),
        "J": {f"{a}_{b}": float(w) for (a, b), w in J.items()},
        "T": {f"{a}_{b}_{c}": float(w) for (a, b, c), w in T.items()},
        "edges": [list(e) for e in edges],
        "trips": [list(t) for t in trips],
        "success": bool(res.success),
        "nll_train_opt": float(res.fun),
    }
    return model


def model_nll_bits(E, model):
    d = len(model["h"])
    counts = empirical_counts(E)
    h = np.asarray(model["h"], dtype=float)
    J = {tuple(map(int, k.split("_"))): v for k, v in model["J"].items()}
    T = {}
    for k, v in model.get("T", {}).items():
        parts = tuple(map(int, k.split("_")))
        if len(parts) == 3:
            T[parts] = v
    return nll_bits_from_counts(counts, h, J, T, d)


def bic_train(nll_bits, k, n):
    # standard BIC on log-likelihood in nats: -2 ln L + k ln n
    # ln L = -nll_bits * n * ln(2)
    return 2 * nll_bits * n * math.log(2) + k * math.log(n)


def candidate_triplets(d, edges):
    edge_set = {frozenset(e) for e in edges}
    trips = []
    for i, j, k in combinations(range(d), 3):
        n_e = sum(1 for a, b in ((i, j), (j, k), (i, k)) if frozenset((a, b)) in edge_set)
        if n_e >= 2:
            trips.append((i, j, k))
    return trips


def fit_ising_exact_warm(E, edges, trips, warm_model=None):
    """Exact MLE with optional warm start from a previous model."""
    d = E.shape[1]
    counts = empirical_counts(E)
    trips = [tuple(t) for t in trips]
    if warm_model is not None:
        h0 = np.asarray(warm_model["h"], dtype=float)
        J0 = {tuple(map(int, k.split("_"))): v for k, v in warm_model["J"].items()}
        T0 = {}
        for k, v in warm_model.get("T", {}).items():
            parts = tuple(map(int, k.split("_")))
            if len(parts) == 3:
                T0[parts] = v
        for t in trips:
            T0.setdefault(tuple(t), 0.0)
    else:
        h0, J0 = fit_pairwise_pl(E, edges)
        T0 = {tuple(t): 0.0 for t in trips}
    x0 = pack_params(h0, J0, T0, edges, trips)

    def obj(theta):
        h, J, T = unpack_params(theta, d, edges, trips)
        return nll_bits_from_counts(counts, h, J, T, d)

    res = minimize(obj, x0, method="L-BFGS-B", options={"maxiter": 120, "ftol": 1e-10})
    h, J, T = unpack_params(res.x, d, edges, trips)
    return {
        "h": h.tolist(),
        "J": {f"{a}_{b}": float(w) for (a, b), w in J.items()},
        "T": {f"{a}_{b}_{c}": float(w) for (a, b, c), w in T.items()},
        "edges": [list(e) for e in edges],
        "trips": [list(t) for t in trips],
        "success": bool(res.success),
        "nll_train_opt": float(res.fun),
    }


def fit_cet_greedy(E, edges, max_trip=MAX_TRIP_CAP):
    """Prereg: pairwise + greedy triplets under train BIC (exact NLL)."""
    d = E.shape[1]
    base = fit_ising_exact(E, edges, trips=())
    best_model = base
    best_nll = model_nll_bits(E, base)
    k0 = d + len(edges)
    best_bic = bic_train(best_nll, k0, len(E))
    remaining = candidate_triplets(d, edges)
    chosen = []
    history = [{"trips": [], "nll": best_nll, "bic": best_bic, "k": k0}]

    for _ in range(max_trip):
        if not remaining:
            break
        scored = []
        for trip in remaining:
            trial_trips = chosen + [trip]
            m = fit_ising_exact_warm(E, edges, trial_trips, warm_model=best_model)
            nll = model_nll_bits(E, m)
            k = d + len(edges) + len(trial_trips)
            bic = bic_train(nll, k, len(E))
            scored.append((bic, nll, trip, m, k))
        scored.sort(key=lambda x: x[0])
        bic, nll, trip, m, k = scored[0]
        if bic < best_bic - 1e-6:
            chosen.append(trip)
            remaining.remove(trip)
            best_bic, best_nll, best_model = bic, nll, m
            history.append({"trips": [list(t) for t in chosen], "nll": nll, "bic": bic, "k": k})
        else:
            break

    best_model["bic_train"] = best_bic
    best_model["type"] = "cet_pair_triplet_exactMLE"
    best_model["greedy_history"] = history
    return best_model


def cal_independent_proxy(E_test, E_train, cal_path: Path):
    cal = json.loads(cal_path.read_text())
    # use patch qubit order
    p = []
    qmap = {q["index"]: q for q in cal["qubits"]}
    patch = cal["patch"]
    ge = cal.get("patch_score", {}).get("mean_2q", 0.003)
    for q in patch:
        p.append(float(qmap[q].get("readout_error", 0.02)) + 4 * ge)
    p = np.clip(np.asarray(p), 1e-4, 0.49)
    model = {"p": p.tolist(), "note": "calibration readout+4*mean_2q independent Bernoulli proxy"}
    return model, nll_independent_bits(E_train, model), nll_independent_bits(E_test, model)


def build_patch_noise_model(cal: dict, patch: list[int]):
    from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

    nm = NoiseModel()
    qmap = {q["index"]: q for q in cal["qubits"]}
    # gates indexed by physical qubit ids in calibration
    gmap = {}
    for g in cal["gates"]:
        key = (g["gate"], tuple(g["qubits"]))
        gmap[key] = g["parameters"]

    # map physical -> logical
    phys_to_log = {p: i for i, p in enumerate(patch)}

    for p in patch:
        li = phys_to_log[p]
        q = qmap[p]
        p0 = float(q.get("prob_meas1_prep0", q.get("readout_error", 0.01) / 2))
        p1 = float(q.get("prob_meas0_prep1", q.get("readout_error", 0.01) / 2))
        # ReadoutError[[P(0|0), P(1|0)], [P(0|1), P(1|1)]]
        ro = ReadoutError([[1 - p0, p0], [p1, 1 - p1]])
        nm.add_readout_error(ro, [li])

        for gname in ("sx", "x", "id"):
            pars = gmap.get((gname, (p,)), {})
            ge = float(pars.get("gate_error", 1e-4))
            ge = min(max(ge, 0.0), 0.5)
            if ge > 0:
                nm.add_quantum_error(depolarizing_error(ge, 1), [gname], [li])

    # CZ on logical edges
    for a, b in cal.get("coupling_map_edges_in_patch", []):
        if a not in phys_to_log or b not in phys_to_log:
            continue
        la, lb = phys_to_log[a], phys_to_log[b]
        pars = gmap.get(("cz", (a, b))) or gmap.get(("cz", (b, a))) or {}
        ge = float(pars.get("gate_error", 0.005))
        ge = min(max(ge, 0.0), 0.75)
        if ge > 0:
            err = depolarizing_error(ge, 2)
            nm.add_quantum_error(err, ["cz"], [la, lb])
            nm.add_quantum_error(err, ["cz"], [lb, la])
    return nm


def aer_patch_nll(patch, edges, test_names, cal_path: Path, shots_sim=8192):
    """Simulate mirror circuits as 8q circuits with patch-restricted NoiseModel."""
    from qiskit_aer import AerSimulator
    from qiskit import transpile
    from circuits_qec import mirror_circuit

    cal = json.loads(cal_path.read_text())
    nm = build_patch_noise_model(cal, patch)
    # coupling map on logical qubits
    phys_to_log = {p: i for i, p in enumerate(patch)}
    cmap = [[phys_to_log[a], phys_to_log[b]] for a, b in edges]
    cmap += [[b, a] for a, b in cmap]
    sim = AerSimulator(noise_model=nm)
    n = len(patch)
    nlls = []
    details = []
    rng = np.random.default_rng(SEED_AER)
    for name in test_names:
        parts = name.split("_")
        d = int(parts[1][1:])
        seed = int(parts[2][1:])
        qc = mirror_circuit(patch, edges, d, seed)
        # already n-qubit logical
        tqc = transpile(qc, sim, coupling_map=cmap, optimization_level=0, seed_transpiler=SEED_AER)
        result = sim.run(tqc, shots=shots_sim, seed_simulator=int(rng.integers(0, 2**31 - 1))).result()
        counts = result.get_counts()
        probs = np.zeros(1 << n)
        tot = sum(counts.values())
        for k, v in counts.items():
            kk = str(k).replace(" ", "")
            # qiskit little-endian: rightmost bit is qubit 0
            if len(kk) < n:
                kk = kk.zfill(n)
            elif len(kk) > n:
                kk = kk[-n:]
            # bitstring kk[::-1] would swap; Aer get_counts is little-endian: kk[-1]=q0
            idx = 0
            for i, ch in enumerate(reversed(kk)):
                # wait: standard qiskit: string 'b_{n-1}...b_0', so kk[-1] is q0
                pass
            # parse: kk[j] corresponds to qubit n-1-j
            for qi in range(n):
                bit = int(kk[n - 1 - qi])
                idx |= bit << qi
            probs[idx] += v / tot
        probs = np.clip(probs, 1e-12, 1.0)
        bits = load_bits(name)
        nll = 0.0
        for row in bits:
            idx = bits_to_index(row)
            nll += -math.log2(probs[idx])
        nll /= len(bits)
        nlls.append(float(nll))
        details.append({"name": name, "nll": float(nll), "support": int((probs > 1e-12).sum())})
    return float(np.mean(nlls)) if nlls else None, details


def boot_delta_nll(E, nll_a_fn, nll_b_fn, nboot=NBOOT_DELTA, seed=SEED_BOOT):
    """Positive mean means model A better (lower NLL) than B: nll_b - nll_a."""
    rng = np.random.default_rng(seed)
    n = len(E)
    # circuit-level would be better but shots mixed; use shot bootstrap as v1
    deltas = []
    for _ in range(nboot):
        idx = rng.choice(n, size=n, replace=True)
        deltas.append(nll_b_fn(E[idx]) - nll_a_fn(E[idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(np.mean(deltas)), (float(lo), float(hi))


def analyze_models(patch, edges, log_edges, all_train, all_test):
    Etr = np.concatenate(all_train, axis=0)
    Ete = np.concatenate(all_test, axis=0)

    m1 = fit_independent(Etr)
    nll1_tr = nll_independent_bits(Etr, m1)
    nll1_te = nll_independent_bits(Ete, m1)

    m2 = fit_ising_exact(Etr, log_edges, trips=())
    nll2_tr = model_nll_bits(Etr, m2)
    nll2_te = model_nll_bits(Ete, m2)

    m4 = fit_cet_greedy(Etr, log_edges, max_trip=MAX_TRIP_CAP)
    nll4_tr = model_nll_bits(Etr, m4)
    nll4_te = model_nll_bits(Ete, m4)

    cal_path = DATA / "calibration_current_fez.json"
    m3, nll3_tr, nll3_te = cal_independent_proxy(Ete, Etr, cal_path)

    test_names = [f.stem.replace("bits_", "") for f in sorted(DATA.glob("bits_mir_d8_s*.npy"))]
    aer_nll, aer_details = aer_patch_nll(patch, edges, test_names, cal_path)

    d_pair_indep, ci_pair_indep = boot_delta_nll(
        Ete, lambda X: model_nll_bits(X, m2), lambda X: nll_independent_bits(X, m1), seed=11
    )
    d_cet_indep, ci_cet_indep = boot_delta_nll(
        Ete, lambda X: model_nll_bits(X, m4), lambda X: nll_independent_bits(X, m1), seed=12
    )
    d_cet_pair, ci_cet_pair = boot_delta_nll(
        Ete, lambda X: model_nll_bits(X, m4), lambda X: model_nll_bits(X, m2), seed=13
    )

    k1 = len(patch)
    k2 = len(patch) + len(log_edges)
    k4 = len(patch) + len(log_edges) + len(m4.get("trips", []))
    bic1 = bic_train(nll1_tr, k1, len(Etr))
    bic2 = bic_train(nll2_tr, k2, len(Etr))
    bic4 = bic_train(nll4_tr, k4, len(Etr))
    bic_pref = ["independent", "pairwise", "cet"][int(np.argmin([bic1, bic2, bic4]))]

    # H3 criteria (prereg)
    cet_beats_indep = bool(ci_cet_indep[0] > 0)
    cet_beats_pair = bool(ci_cet_pair[0] > 0)
    # also need to beat Aer OR pairwise; and BIC not prefer smaller
    aer_ok = aer_nll is not None and nll4_te < aer_nll
    beats_baseline = cet_beats_pair or (aer_ok and (aer_nll - nll4_te) > 0)
    bic_ok = bic_pref == "cet"
    h3_win = bool(cet_beats_indep and beats_baseline and bic_ok)

    out = {
        "holdout": f"depth {HOLDOUT_DEPTH}",
        "n_train": int(len(Etr)),
        "n_test": int(len(Ete)),
        "units": "bits/shot",
        "models": {
            "independent": {"nll_train": nll1_tr, "nll_test": nll1_te, "k": k1, "bic_train": bic1},
            "pairwise_ising_exactMLE": {
                "nll_train": nll2_tr,
                "nll_test": nll2_te,
                "k": k2,
                "bic_train": bic2,
                "J": m2["J"],
            },
            "cal_independent_proxy": {"nll_train": nll3_tr, "nll_test": nll3_te},
            "aer_patch_noise_model": {
                "nll_test": aer_nll,
                "details": aer_details,
                "note": "8q remapped NoiseModel from saved calibration; no full-backend transpile",
            },
            "cet": {
                "nll_train": nll4_tr,
                "nll_test": nll4_te,
                "k": k4,
                "bic_train": bic4,
                "trips": m4.get("trips", []),
                "T": m4.get("T", {}),
                "greedy_history": m4.get("greedy_history", []),
            },
        },
        "delta_nll_pair_vs_indep_test": {
            "mean": d_pair_indep,
            "ci95": list(ci_pair_indep),
            "positive_means_pair_better": True,
        },
        "delta_nll_cet_vs_indep_test": {"mean": d_cet_indep, "ci95": list(ci_cet_indep)},
        "delta_nll_cet_vs_pair_test": {"mean": d_cet_pair, "ci95": list(ci_cet_pair)},
        "bic_prefers": bic_pref,
        "h3_win": h3_win,
        "h3_checks": {
            "cet_beats_indep_ci": cet_beats_indep,
            "cet_beats_pairwise_ci": cet_beats_pair,
            "cet_beats_aer": bool(aer_ok),
            "bic_prefers_cet": bic_ok,
        },
    }

    with open(RESULTS / "models_audit.json", "w") as f:
        json.dump(out, f, indent=2)
    with open(MODELS / "independent_audit.json", "w") as f:
        json.dump(m1, f, indent=2)
    with open(MODELS / "pairwise_exact_audit.json", "w") as f:
        json.dump(m2, f, indent=2)
    with open(MODELS / "cet_exact_audit.json", "w") as f:
        json.dump(m4, f, indent=2)

    # plot
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = ["Indep", "Pairwise", "Cal proxy", "Aer patch", "CET"]
    vals = [nll1_te, nll2_te, nll3_te, aer_nll if aer_nll is not None else float("nan"), nll4_te]
    colors = ["gray", "steelblue", "orange", "crimson", "purple"]
    ax.bar(labels, vals, color=colors)
    ax.set_ylabel("Held-out NLL (bits / shot)")
    ax.set_title("Audit reanalysis: depth-8 holdout (frozen script)")
    fig.tight_layout()
    fig.savefig(FIGS / "models_nll_audit.png", dpi=140)
    plt.close(fig)
    return out


def fingerprint_payload(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else "run1"
    patch_info = json.loads((DATA / "patch.json").read_text())
    patch = patch_info["patch"]
    edges = [tuple(e) for e in patch_info["edges"]]

    print("Exp2 xtalk...")
    xt = analyze_xtalk()
    print("Exp3 MI...")
    by_depth, tr, te, log_edges = analyze_exp3(patch, edges)
    print("Exp4 drift...")
    drift = analyze_drift()
    print("Models (exact MLE + Aer patch)...")
    models = analyze_models(patch, edges, log_edges, tr, te)

    summary = {
        "script": "analyze_qec_frozen.py",
        "run_id": run_id,
        "prereg": {
            "nperm": NPERM,
            "holdout_depth": HOLDOUT_DEPTH,
            "train_depths": list(TRAIN_DEPTHS),
            "triplet_rule": "greedy under train BIC with exact enum NLL; max_trip safety cap",
            "max_trip_cap": MAX_TRIP_CAP,
        },
        "backend": patch_info["backend"],
        "patch": patch,
        "h1_xtalk": xt,
        "h2_mi": {
            d: {
                "MI": by_depth[d]["mean_adj_MI"],
                "MI_ci": by_depth[d]["MI_ci"],
                "p": by_depth[d]["perm_p"],
                "p_floor": by_depth[d]["p_floor"],
                "nperm": by_depth[d]["perm_n"],
            }
            for d in by_depth
        },
        "h3_models": models,
        "drift_mean_tvd": drift.get("mean_tvd"),
    }
    fp = fingerprint_payload(
        {
            "h1": xt,
            "h2": summary["h2_mi"],
            "h3_nll": {k: models["models"][k].get("nll_test") for k in models["models"]},
            "trips": models["models"]["cet"]["trips"],
            "bic": models["bic_prefers"],
            "h3_win": models["h3_win"],
        }
    )
    summary["fingerprint_sha256"] = fp
    out_path = AUDIT / f"summary_{run_id}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"run_id": run_id, "fingerprint": fp, "h3_win": models["h3_win"], "bic": models["bic_prefers"], "nll_test": {k: models["models"][k].get("nll_test") for k in models["models"]}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Offline analysis for Quantum Error Cartography — no QPU."""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGS = ROOT / "figs"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
for p in (FIGS, MODELS, RESULTS):
    p.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))


def load_bits(name: str) -> np.ndarray | None:
    p = DATA / f"bits_{name}.npy"
    if not p.exists():
        return None
    return np.load(p)


def error_events(bits: np.ndarray, ideal: np.ndarray | None = None) -> np.ndarray:
    if ideal is None:
        ideal = np.zeros(bits.shape[1], dtype=np.int8)
    return (bits != ideal).astype(np.int8)


def mi_plugin(x: np.ndarray, y: np.ndarray) -> float:
    """Mutual information bits; Miller-Madow correction."""
    n = len(x)
    if n == 0:
        return 0.0
    # joint 2x2
    joint = np.zeros((2, 2), dtype=np.float64)
    for a, b in zip(x, y):
        joint[int(a), int(b)] += 1
    # MM: add correction (r-1)/(2n)
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    mi = 0.0
    for i in range(2):
        for j in range(2):
            if joint[i, j] > 0 and px[i] > 0 and py[j] > 0:
                mi += (joint[i, j] / n) * math.log2((joint[i, j] * n) / (px[i] * py[j]))
    # Miller-Madow: +(rx*ry - rx - ry)/(2 n ln2) roughly for support
    rx = int((px > 0).sum())
    ry = int((py > 0).sum())
    rxy = int((joint > 0).sum())
    mi += (rxy - rx - ry + 1) / (2 * n * math.log(2))
    return float(max(mi, 0.0))


def bootstrap_ci(vals: list[float], nboot: int = 2000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return float("nan"), (float("nan"), float("nan"))
    boots = []
    for _ in range(nboot):
        boots.append(float(np.mean(rng.choice(v, size=len(v), replace=True))))
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.mean(v)), (float(lo), float(hi))


def perm_test_mi(E: np.ndarray, pairs: list[tuple[int, int]], nperm: int = 2000, seed: int = 1):
    """Permutation test: shuffle columns independently, compare mean adjacent MI."""
    rng = np.random.default_rng(seed)
    obs = np.mean([mi_plugin(E[:, i], E[:, j]) for i, j in pairs])
    null = []
    for _ in range(nperm):
        Ep = E.copy()
        for c in range(E.shape[1]):
            rng.shuffle(Ep[:, c])
        null.append(np.mean([mi_plugin(Ep[:, i], Ep[:, j]) for i, j in pairs]))
    null = np.asarray(null)
    p = float((np.sum(null >= obs) + 1) / (nperm + 1))
    return float(obs), p, float(null.mean()), float(null.std())


# ---------- Exp1 readout ----------
def analyze_readout(patch, edges):
    singles = {}
    for q in patch:
        m = np.zeros((2, 2))  # prep, meas
        for b in (0, 1):
            bits = load_bits(f"ro1_q{q}_b{b}")
            if bits is None:
                continue
            for row in bits:
                m[b, int(row[0])] += 1
        if m.sum():
            m = m / m.sum(axis=1, keepdims=True)
        singles[q] = m.tolist()
    joints = {}
    corr_ro = []
    for a, b in edges:
        mats = {}
        # joint 4x4 indexed by prep 00,01,10,11 -> meas
        M = np.zeros((4, 4))
        for si, st in enumerate(("00", "01", "10", "11")):
            bits = load_bits(f"ro2_{a}_{b}_{st}")
            if bits is None:
                continue
            for row in bits:
                mj = int(row[0]) * 2 + int(row[1])
                M[si, mj] += 1
        if M.sum():
            Mn = M / M.sum(axis=1, keepdims=True)
        else:
            Mn = M
        mats["assignment"] = Mn.tolist()
        # correlated readout: P(both flip | prep 00) vs product of marginals
        # from prep 00: meas errors
        if M[0].sum() > 0:
            p = M[0] / M[0].sum()
            # bits: 00,01,10,11
            p_e0 = p[2] + p[3]  # first bit flipped
            p_e1 = p[1] + p[3]
            p_both = p[3]
            indep = p_e0 * p_e1
            corr_ro.append({"pair": [a, b], "p_both_flip_prep00": float(p_both), "indep": float(indep), "delta": float(p_both - indep)})
        joints[f"{a}_{b}"] = mats
    out = {"singles": singles, "joints": joints, "correlated_readout_prep00": corr_ro}
    with open(RESULTS / "exp1_readout.json", "w") as f:
        json.dump(out, f, indent=2)
    # plot readout errors
    fig, ax = plt.subplots(figsize=(8, 4))
    qs = list(singles.keys())
    ro = [1 - singles[q][0][0] * 0 + (singles[q][0][1] + singles[q][1][0]) / 2 for q in qs]  # rough
    # better: avg assignment error
    errs = []
    for q in qs:
        m = np.array(singles[q])
        errs.append(0.5 * (m[0, 1] + m[1, 0]))
    ax.bar([str(q) for q in qs], errs, color="steelblue")
    ax.set_ylabel("Readout assignment error")
    ax.set_xlabel("Physical qubit")
    ax.set_title("Exp1: single-qubit readout error (measured)")
    fig.tight_layout()
    fig.savefig(FIGS / "exp1_readout_errors.png", dpi=140)
    plt.close(fig)
    # correlated readout deltas
    if corr_ro:
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = [f"{c['pair'][0]}-{c['pair'][1]}" for c in corr_ro]
        ax.bar(labels, [c["delta"] for c in corr_ro], color="darkorange")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel(r"$P(both\ flip)-P_0 P_1$ (prep $|00\rangle$)")
        ax.set_title("Exp1: joint readout correlation excess")
        fig.tight_layout()
        fig.savefig(FIGS / "exp1_joint_readout_corr.png", dpi=140)
        plt.close(fig)
    return out


# ---------- Exp2 crosstalk ----------
def analyze_xtalk():
    meta = json.loads((DATA / "xtalk_pairs.json").read_text())
    target = tuple(meta["target"])
    rates = defaultdict(list)  # (tag, depth) -> list of mean error on target qubits
    for d in (4, 8):
        for s in range(4):
            for tag in ("iso", "sim"):
                name = f"xtalk_{tag}_d{d}_s{s}"
                bits = load_bits(name)
                if bits is None:
                    continue
                # first two columns are target phys order [target0, target1, ...]
                E = error_events(bits[:, :2])
                # mean Hamming / 2 = per-qubit flip rate
                rates[(tag, d)].append(float(E.mean()))
    summary = {}
    for d in (4, 8):
        iso = rates[("iso", d)]
        sim = rates[("sim", d)]
        mi, ci = bootstrap_ci(iso, seed=10 + d)
        ms, cs = bootstrap_ci(sim, seed=20 + d)
        # paired deltas per seed
        deltas = [sim[i] - iso[i] for i in range(min(len(iso), len(sim)))]
        md, cd = bootstrap_ci(deltas, seed=30 + d) if deltas else (float("nan"), (float("nan"),)*2)
        rel = md / mi if mi else float("nan")
        summary[str(d)] = {
            "iso_mean": mi,
            "iso_ci": ci,
            "sim_mean": ms,
            "sim_ci": cs,
            "delta_mean": md,
            "delta_ci": cd,
            "relative_delta": rel,
            "n": len(deltas),
            "h1_ci_excludes_0": bool(cd[0] > 0) if deltas else False,
        }
    with open(RESULTS / "exp2_xtalk.json", "w") as f:
        json.dump({"target": list(target), "by_depth": summary}, f, indent=2)
    # plot
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = np.arange(2)
    iso_m = [summary[str(d)]["iso_mean"] for d in (4, 8)]
    sim_m = [summary[str(d)]["sim_mean"] for d in (4, 8)]
    iso_e = [[summary[str(d)]["iso_mean"] - summary[str(d)]["iso_ci"][0] for d in (4, 8)],
             [summary[str(d)]["iso_ci"][1] - summary[str(d)]["iso_mean"] for d in (4, 8)]]
    sim_e = [[summary[str(d)]["sim_mean"] - summary[str(d)]["sim_ci"][0] for d in (4, 8)],
             [summary[str(d)]["sim_ci"][1] - summary[str(d)]["sim_mean"] for d in (4, 8)]]
    ax.bar(xs - 0.15, iso_m, 0.3, yerr=iso_e, label="isolated", color="steelblue", capsize=4)
    ax.bar(xs + 0.15, sim_m, 0.3, yerr=sim_e, label="simultaneous", color="crimson", capsize=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(["depth 4", "depth 8"])
    ax.set_ylabel("Target-pair mean flip rate")
    ax.set_title(f"Exp2: crosstalk on target {target}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "exp2_crosstalk.png", dpi=140)
    plt.close(fig)
    return summary


# ---------- Exp3 correlations ----------
def analyze_exp3(patch, edges):
    # map phys edge -> logical indices
    phys = patch
    log_edges = [(phys.index(a), phys.index(b)) for a, b in edges]
    by_depth = {}
    all_train = []
    all_test = []
    circuit_records = []
    # prereg: depth 8 held out entirely
    for d in (2, 4, 8, 16):
        seeds = list(range(100 + (0 if d == 2 else (6 if d == 4 else (12 if d == 8 else 18))),
                           100 + (6 if d == 2 else (12 if d == 4 else (18 if d == 8 else 24)))))
        # rebuild seed list from actual files
        files = sorted(DATA.glob(f"bits_mir_d{d}_s*.npy"))
        mis_adj = []
        Es = []
        for fp in files:
            name = fp.stem.replace("bits_", "")
            seed = int(name.split("_s")[-1])
            bits = np.load(fp)
            E = error_events(bits)
            Es.append(E)
            mi_vals = [mi_plugin(E[:, i], E[:, j]) for i, j in log_edges]
            mis_adj.append(float(np.mean(mi_vals)))
            circuit_records.append({"name": name, "depth": d, "seed": seed, "mean_adj_mi": float(np.mean(mi_vals)), "mean_flip": float(E.mean())})
            if d == 8:
                all_test.append(E)
            else:
                all_train.append(E)
        Ecat = np.concatenate(Es, axis=0) if Es else np.zeros((0, len(patch)), dtype=np.int8)
        mean_mi, ci = bootstrap_ci(mis_adj, seed=40 + d)
        obs, p, nmu, nsd = perm_test_mi(Ecat, log_edges, nperm=1000, seed=50 + d) if len(Ecat) else (0, 1, 0, 0)
        by_depth[str(d)] = {
            "n_circuits": len(files),
            "n_shots": int(Ecat.shape[0]),
            "mean_adj_MI": mean_mi,
            "MI_ci": ci,
            "perm_obs_MI": obs,
            "perm_p": p,
            "null_mean": nmu,
            "mean_flip_rate": float(Ecat.mean()) if len(Ecat) else None,
        }
    with open(RESULTS / "exp3_correlations.json", "w") as f:
        json.dump({"by_depth": by_depth, "circuits": circuit_records, "holdout_depth": 8}, f, indent=2)

    # plot MI vs depth
    fig, ax = plt.subplots(figsize=(6, 4))
    ds = [2, 4, 8, 16]
    means = [by_depth[str(d)]["mean_adj_MI"] for d in ds]
    los = [by_depth[str(d)]["MI_ci"][0] for d in ds]
    his = [by_depth[str(d)]["MI_ci"][1] for d in ds]
    ax.errorbar(ds, means, yerr=[np.array(means) - np.array(los), np.array(his) - np.array(means)], fmt="-o", color="purple", capsize=4)
    ax.set_xlabel("Mirror depth")
    ax.set_ylabel("Mean adjacent MI (bits)")
    ax.set_title("Exp3: error-event mutual information vs depth")
    fig.tight_layout()
    fig.savefig(FIGS / "exp3_mi_vs_depth.png", dpi=140)
    plt.close(fig)

    # heatmap of pairwise MI at deepest
    files16 = sorted(DATA.glob("bits_mir_d16_s*.npy"))
    if files16:
        E = np.concatenate([error_events(np.load(f)) for f in files16], axis=0)
        n = E.shape[1]
        M = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i == j:
                    M[i, j] = 0
                else:
                    M[i, j] = mi_plugin(E[:, i], E[:, j])
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(M, cmap="magma")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([str(q) for q in patch], rotation=45)
        ax.set_yticklabels([str(q) for q in patch])
        ax.set_title("Pairwise MI of error events (depth 16)")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(FIGS / "exp3_mi_heatmap.png", dpi=140)
        plt.close(fig)

    return by_depth, all_train, all_test, log_edges


# ---------- Exp4 drift ----------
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
            # TVD between empirical bitstring distributions (full bits)
            def tvd(X, Y):
                # hash rows
                def counts(Z):
                    c = defaultdict(int)
                    for row in Z:
                        c[tuple(row.tolist())] += 1
                    return c
                c1, c2 = counts(X), counts(Y)
                keys = set(c1) | set(c2)
                n1, n2 = len(X), len(Y)
                return 0.5 * sum(abs(c1[k] / n1 - c2[k] / n2) for k in keys)
            pairs.append({
                "depth": d,
                "seed": seed,
                "tvd_error_patterns": tvd(A, B),
                "flip_rate_mir": float(A.mean()),
                "flip_rate_rep": float(B.mean()),
                "delta_flip": float(B.mean() - A.mean()),
            })
    out = {"matched_pairs": pairs, "mean_tvd": float(np.mean([p["tvd_error_patterns"] for p in pairs])) if pairs else None}
    with open(RESULTS / "exp4_drift.json", "w") as f:
        json.dump(out, f, indent=2)
    if pairs:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter([p["depth"] for p in pairs], [p["tvd_error_patterns"] for p in pairs], c="teal")
        ax.set_xlabel("Depth")
        ax.set_ylabel("TVD (error-event patterns) mir vs repeat")
        ax.set_title("Exp4: drift between matched circuits")
        fig.tight_layout()
        fig.savefig(FIGS / "exp4_drift.png", dpi=140)
        plt.close(fig)
    return out


# ---------- Models ----------
def fit_independent(E: np.ndarray):
    p = E.mean(axis=0).clip(1e-6, 1 - 1e-6)
    return {"p": p.tolist()}


def nll_independent(E: np.ndarray, model) -> float:
    p = np.asarray(model["p"])
    # binary NLL
    ll = E * np.log(p) + (1 - E) * np.log(1 - p)
    return float(-ll.sum() / len(E))


def fit_pairwise_ising(E: np.ndarray, edges: list[tuple[int, int]], n_iter: int = 40, lr: float = 0.2):
    """Pseudolikelihood Ising on {0,1} mapped to ±1."""
    X = 2 * E.astype(float) - 1  # ±1
    n, d = X.shape
    h = np.zeros(d)
    J = {}
    for i, j in edges:
        J[(i, j)] = 0.0
    # also weak all-pairs? stick to graph edges + optional nonedges zero
    for _ in range(n_iter):
        # PL gradient
        for i in range(d):
            field = h[i] + sum(J.get((min(i, j), max(i, j)), J.get((i, j), 0.0)) * X[:, j] for j in range(d) if j != i and ((min(i,j), max(i,j)) in J or (i,j) in J or (j,i) in J))
            # rebuild properly
        # simpler PL update
        grads_h = np.zeros(d)
        grads_J = {e: 0.0 for e in J}
        for i in range(d):
            fi = np.full(n, h[i])
            for (a, b), w in J.items():
                if a == i:
                    fi = fi + w * X[:, b]
                elif b == i:
                    fi = fi + w * X[:, a]
            # P(x_i=1) = sigmoid(2 fi) for ±1 Ising convention with energy -x_i fi
            # using logistic: p(+)=1/(1+e^{-2fi})
            ppos = 1 / (1 + np.exp(-2 * fi))
            # observed x in ±1; gradient of PL
            grads_h[i] = np.mean(X[:, i] - (2 * ppos - 1))
            for (a, b) in list(grads_J.keys()):
                if a == i:
                    grads_J[(a, b)] += np.mean((X[:, i] - (2 * ppos - 1)) * X[:, b]) / 2
                elif b == i:
                    grads_J[(a, b)] += np.mean((X[:, i] - (2 * ppos - 1)) * X[:, a]) / 2
        h += lr * grads_h
        for e in J:
            J[e] += lr * grads_J[e]
    return {"h": h.tolist(), "J": {f"{a}_{b}": w for (a, b), w in J.items()}, "edges": [list(e) for e in edges]}


def nll_pairwise(E: np.ndarray, model) -> float:
    """Exact NLL via enumeration for n<=8."""
    h = np.asarray(model["h"])
    J = {}
    for k, w in model["J"].items():
        a, b = map(int, k.split("_"))
        J[(a, b)] = w
    d = len(h)
    assert d <= 12
    # partition Z
    Z = 0.0
    # energy of config x in {0,1}: map to s=±1
    def energy(bits):
        s = 2 * np.asarray(bits) - 1
        e = -np.dot(h, s)
        for (a, b), w in J.items():
            e -= w * s[a] * s[b]
        return e

    configs = []
    for mask in range(1 << d):
        bits = [(mask >> i) & 1 for i in range(d)]
        en = energy(bits)
        configs.append((bits, en))
        Z += math.exp(-en)
    nll = 0.0
    for row in E:
        en = energy(row.tolist())
        nll += en + math.log(Z)
    return float(nll / len(E) / math.log(2))  # bits


def fit_cet_triplets(E: np.ndarray, edges: list[tuple[int, int]], max_trip: int = 6):
    """Pairwise + greedy triplets under train BIC using exact enum NLL."""
    base = fit_pairwise_ising(E, edges)
    # candidate triangles from edges
    from itertools import combinations
    d = E.shape[1]
    edge_set = {frozenset(e) for e in edges}
    trips = []
    for i, j, k in combinations(range(d), 3):
        # prefer if at least 2 edges present
        n_e = sum(1 for a, b in ((i, j), (j, k), (i, k)) if frozenset((a, b)) in edge_set)
        if n_e >= 2:
            trips.append((i, j, k))
    X = 2 * E.astype(float) - 1
    h = np.array(base["h"], dtype=float)
    J = {tuple(map(int, k.split("_"))): v for k, v in base["J"].items()}
    T = {}
    # greedy
    def bic_of():
        model = {"h": h.tolist(), "J": {f"{a}_{b}": w for (a, b), w in J.items()}, "T": {f"{a}_{b}_{c}": w for (a, b, c), w in T.items()}, "edges": [list(e) for e in edges]}
        nll = nll_cet(E, model)
        kparam = d + len(J) + len(T)
        bic = 2 * nll * len(E) * math.log(2) + kparam * math.log(len(E))  # nll in bits
        return bic, nll, model

    best_bic, best_nll, best_model = bic_of()
    remaining = list(trips)
    rng = np.random.default_rng(0)
    for _ in range(max_trip):
        if not remaining:
            break
        scored = []
        for trip in remaining:
            T[trip] = 0.0
            # few PL steps for this triplet
            for _it in range(15):
                a, b, c = trip
                # update T via PL on node a
                for i in (a, b, c):
                    fi = np.full(len(E), h[i])
                    for (u, v), w in J.items():
                        if u == i:
                            fi = fi + w * X[:, v]
                        elif v == i:
                            fi = fi + w * X[:, u]
                    for (u, v, w3), tw in T.items():
                        others = [u, v, w3]
                        if i not in others:
                            continue
                        others = [o for o in others if o != i]
                        fi = fi + tw * X[:, others[0]] * X[:, others[1]]
                    ppos = 1 / (1 + np.exp(-2 * fi))
                    # grad for T
                    if True:
                        others = [o for o in trip if o != i]
                        gT = np.mean((X[:, i] - (2 * ppos - 1)) * X[:, others[0]] * X[:, others[1]])
                        T[trip] = T.get(trip, 0.0) + 0.15 * gT
            bic, nll, model = bic_of()
            scored.append((bic, trip, T[trip], nll, model))
            del T[trip]
        scored.sort()
        bic, trip, w, nll, model = scored[0]
        if bic < best_bic - 1e-6:
            T[trip] = w
            best_bic, best_nll, best_model = bic, nll, model
            remaining.remove(trip)
        else:
            break
    best_model["bic_train"] = best_bic
    best_model["type"] = "cet_pair_triplet"
    return best_model


def nll_cet(E: np.ndarray, model) -> float:
    h = np.asarray(model["h"])
    J = {tuple(map(int, k.split("_"))): v for k, v in model["J"].items()}
    T = {}
    if "T" in model:
        for k, v in model["T"].items():
            parts = tuple(map(int, k.split("_")))
            T[parts] = v
    d = len(h)

    def energy(bits):
        s = 2 * np.asarray(bits) - 1.0
        e = -np.dot(h, s)
        for (a, b), w in J.items():
            e -= w * s[a] * s[b]
        for (a, b, c), w in T.items():
            e -= w * s[a] * s[b] * s[c]
        return float(e)

    Z = 0.0
    for mask in range(1 << d):
        bits = [(mask >> i) & 1 for i in range(d)]
        Z += math.exp(-energy(bits))
    nll = 0.0
    for row in E:
        nll += energy(row.tolist()) + math.log(Z)
    return float(nll / len(E) / math.log(2))


def aer_nll_proxy(E_test: np.ndarray, patch, edges, cal_path: Path):
    """Simulate independent readout+depolarizing from calibration as baseline (3).
    Approximate: Bernoulli flips with p from readout_error + depth-scaled gate error.
    We don't re-simulate each mirror here; use calibration-derived independent noise
    matched to mean flip — reported as 'cal_independent_proxy' plus true Aer if available.
    """
    cal = json.loads(cal_path.read_text())
    p = []
    for q in cal["qubits"]:
        p.append(float(q.get("readout_error", 0.02)))
    # inflate slightly for gate noise using mean 2q error
    ge = cal.get("patch_score", {}).get("mean_2q", 0.003)
    p = np.clip(np.asarray(p) + 4 * ge, 1e-4, 0.49)  # rough
    model = {"p": p.tolist(), "note": "calibration-derived independent Bernoulli proxy"}
    return model, nll_independent(E_test, model)


def try_aer_noise_nll(patch, edges, test_names: list[str]):
    """Optional: NoiseModel.from_backend sim for a few mirror circuits — expensive but offline."""
    try:
        import os
        from qiskit_ibm_runtime import QiskitRuntimeService
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel
        from qiskit import transpile
        from circuits_qec import mirror_circuit
        from collect_qec import map_circuit

        svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["IBM_QUANTUM_TOKEN"], instance="open-instance")
        backend = svc.backend("ibm_fez")
        nm = NoiseModel.from_backend(backend)
        sim = AerSimulator(noise_model=nm)
        nlls = []
        for name in test_names[:4]:  # cap
            # parse depth seed
            # mir_d8_s112
            parts = name.split("_")
            d = int(parts[1][1:])
            seed = int(parts[2][1:])
            qc = mirror_circuit(patch, edges, d, seed)
            tqc = map_circuit(qc, patch, backend)
            tqc = transpile(tqc, sim, optimization_level=0)
            job = sim.run(tqc, shots=2048)
            counts = job.result().get_counts()
            # build prob dist over error events
            # normalize labels
            n = len(patch)
            probs = np.zeros(1 << n)
            tot = sum(counts.values())
            for k, v in counts.items():
                kk = str(k).replace(" ", "")
                if len(kk) < n:
                    kk = kk.zfill(n)
                elif len(kk) > n:
                    kk = kk[-n:]
                label = kk[::-1]
                # error event = bits themselves since ideal 0
                idx = int(label[::-1], 2)  # standard
                # actually for NLL of observed shots we need P(bitstring)
                idx = int(label, 2)
                probs[idx] += v / tot
            probs = np.clip(probs, 1e-12, 1)
            bits = load_bits(name)
            nll = 0.0
            for row in bits:
                s = "".join(str(int(b)) for b in row)
                idx = int(s, 2)
                nll += -math.log2(probs[idx])
            nlls.append(nll / len(bits))
        return float(np.mean(nlls)) if nlls else None
    except Exception as e:
        print("Aer noise NLL failed:", type(e).__name__, e)
        return None


def analyze_models(patch, edges, log_edges, all_train, all_test):
    Etr = np.concatenate(all_train, axis=0) if all_train else None
    Ete = np.concatenate(all_test, axis=0) if all_test else None
    # also seed-based split within non-8 for robustness: already depth-8 holdout
    assert Etr is not None and Ete is not None

    m1 = fit_independent(Etr)
    nll1_tr = nll_independent(Etr, m1)
    nll1_te = nll_independent(Ete, m1)

    m2 = fit_pairwise_ising(Etr, log_edges)
    # store
    nll2_tr = nll_pairwise(Etr, m2)
    nll2_te = nll_pairwise(Ete, m2)

    m4 = fit_cet_triplets(Etr, log_edges, max_trip=5)
    nll4_tr = nll_cet(Etr, m4)
    nll4_te = nll_cet(Ete, m4)

    cal_path = DATA / "calibration_current_fez.json"
    m3, nll3_te = aer_nll_proxy(Ete, patch, edges, cal_path)
    nll3_tr = nll_independent(Etr, m3)

    # bootstrap CI for delta nll
    def boot_delta(Ea, Eb_model_nll_fn, base_nll_fn, nboot=500):
        rng = np.random.default_rng(0)
        deltas = []
        n = len(Ea)
        for _ in range(nboot):
            idx = rng.choice(n, size=n, replace=True)
            deltas.append(base_nll_fn(Ea[idx]) - Eb_model_nll_fn(Ea[idx]))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        return float(np.mean(deltas)), (float(lo), float(hi))

    d41, ci41 = boot_delta(Ete, lambda X: nll_cet(X, m4), lambda X: nll_independent(X, m1))
    d42, ci42 = boot_delta(Ete, lambda X: nll_cet(X, m4), lambda X: nll_pairwise(X, m2))

    # BIC on train
    def bic(nll_bits, k, n):
        return 2 * nll_bits * n * math.log(2) + k * math.log(n)

    k1 = len(patch)
    k2 = len(patch) + len(log_edges)
    k4 = len(patch) + len(m4["J"]) + len(m4.get("T", {}))
    bic1 = bic(nll1_tr, k1, len(Etr))
    bic2 = bic(nll2_tr, k2, len(Etr))
    bic4 = bic(nll4_tr, k4, len(Etr))

    # Aer true noise model (subset)
    test_names = [f.stem.replace("bits_", "") for f in sorted(DATA.glob("bits_mir_d8_s*.npy"))]
    aer_nll = try_aer_noise_nll(patch, edges, test_names)

    out = {
        "holdout": "depth 8 circuits",
        "n_train_shots": int(len(Etr)),
        "n_test_shots": int(len(Ete)),
        "models": {
            "independent": {"nll_train": nll1_tr, "nll_test": nll1_te, "k": k1, "bic_train": bic1},
            "pairwise_ising": {"nll_train": nll2_tr, "nll_test": nll2_te, "k": k2, "bic_train": bic2},
            "cal_independent_proxy": {"nll_train": nll3_tr, "nll_test": nll3_te, "note": m3.get("note")},
            "cet": {"nll_train": nll4_tr, "nll_test": nll4_te, "k": k4, "bic_train": bic4, "T": m4.get("T", {}), "type": m4.get("type")},
            "aer_noise_from_backend": {"nll_test_subset": aer_nll},
        },
        "delta_nll_cet_vs_indep_test": {"mean": d41, "ci95": ci41},
        "delta_nll_cet_vs_pairwise_test": {"mean": d42, "ci95": ci42},
        "h3_cet_beats_indep_ci": bool(ci41[0] > 0),
        "h3_cet_beats_pairwise_ci": bool(ci42[0] > 0),
        "bic_prefers": ["independent", "pairwise", "cet"][int(np.argmin([bic1, bic2, bic4]))],
    }
    with open(RESULTS / "models.json", "w") as f:
        json.dump(out, f, indent=2)
    with open(MODELS / "independent.json", "w") as f:
        json.dump(m1, f)
    with open(MODELS / "pairwise.json", "w") as f:
        json.dump(m2, f)
    with open(MODELS / "cet.json", "w") as f:
        json.dump(m4, f)

    # plot NLL bars
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ["Indep", "Pairwise", "Cal proxy", "CET"]
    vals = [nll1_te, nll2_te, nll3_te, nll4_te]
    colors = ["gray", "steelblue", "orange", "purple"]
    ax.bar(labels, vals, color=colors)
    if aer_nll is not None:
        ax.axhline(aer_nll, color="crimson", ls="--", label=f"Aer NoiseModel NLL≈{aer_nll:.3f}")
        ax.legend()
    ax.set_ylabel("Held-out NLL (bits / shot)")
    ax.set_title("Model comparison on depth-8 holdout")
    fig.tight_layout()
    fig.savefig(FIGS / "models_nll.png", dpi=140)
    plt.close(fig)
    return out


def secondary_qce_v1(patch_note: str):
    """Exploratory MI on prior HEA/QAOA bits — not flip-vs-ideal."""
    qce = Path("/workspace/ibmq/qce_v1/data")
    out = {}
    for name in ("bits_pool_8.npy", "bits_hea_8_l2.npy", "bits_hea_12_l2.npy"):
        fp = qce / name
        if not fp.exists():
            continue
        X = np.load(fp)
        d = X.shape[1]
        mis = []
        for i in range(d - 1):
            mis.append(mi_plugin(X[:, i], X[:, i + 1]))
        out[name] = {"mean_chain_MI": float(np.mean(mis)), "n": int(len(X)), "width": d}
    with open(RESULTS / "secondary_qce_v1_outcome_mi.json", "w") as f:
        json.dump({"note": "outcome MI not error-events; excluded from H3", "stats": out, "patch_note": patch_note}, f, indent=2)
    return out


def main():
    patch_info = json.loads((DATA / "patch.json").read_text())
    patch = patch_info["patch"]
    edges = [tuple(e) for e in patch_info["edges"]]

    print("Exp1...")
    analyze_readout(patch, edges)
    print("Exp2...")
    xt = analyze_xtalk()
    print("Exp3...")
    by_depth, tr, te, log_edges = analyze_exp3(patch, edges)
    print("Exp4...")
    drift = analyze_drift()
    print("Models...")
    models = analyze_models(patch, edges, log_edges, tr, te)
    print("Secondary qce_v1...")
    secondary_qce_v1(str(patch))

    usage_log = json.loads((DATA / "usage_log.json").read_text()) if (DATA / "usage_log.json").exists() else []
    per_exp = {r["tag"]: r["delta_seconds"] for r in usage_log}
    final = json.loads((DATA / "usage_collect_final.json").read_text()) if (DATA / "usage_collect_final.json").exists() else {}
    # refresh final usage
    try:
        import os
        from qiskit_ibm_runtime import QiskitRuntimeService
        svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["IBM_QUANTUM_TOKEN"], instance="open-instance")
        u = dict(svc.usage())
        final_usage = {k: u.get(k) for k in ("usage_consumed_seconds", "usage_remaining_seconds", "usage_limit_seconds")}
    except Exception as e:
        final_usage = final.get("final", {})
        print("usage refresh fail", e)

    summary = {
        "backend": patch_info["backend"],
        "patch": patch,
        "qpu_seconds_per_job": per_exp,
        "project_spent_approx": sum(per_exp.values()),
        "usage_now": final_usage,
        "h1_xtalk": xt,
        "h2_mi": {d: {"MI": by_depth[d]["mean_adj_MI"], "p": by_depth[d]["perm_p"]} for d in by_depth},
        "h3_models": {
            "nll_test": {k: models["models"][k].get("nll_test") for k in models["models"] if "nll_test" in models["models"][k]},
            "cet_vs_indep": models["delta_nll_cet_vs_indep_test"],
            "cet_vs_pair": models["delta_nll_cet_vs_pairwise_test"],
            "bic_prefers": models["bic_prefers"],
            "aer": models["models"]["aer_noise_from_backend"],
        },
        "drift_mean_tvd": drift.get("mean_tvd"),
    }
    with open(RESULTS / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

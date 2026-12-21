#!/usr/bin/env python3
"""Run classical Y/Z/G vs strong solvers. NO QPU. Prereg-locked."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "problems"))

from maxcut import erdos_renyi, brute_opt, cut_value_fast
from qubo_knapsack import knapsack, random_qubo, maxcut_as_problem
from solvers import run_arm, save_adapter, load_adapter, sim_anneal

BENCH = ROOT / "bench"
BENCH.mkdir(exist_ok=True)

ARMS = [
    "uniform",
    "sim_anneal",
    "greedy_ls",
    "parallel_temper",
    "classical_pair",
    "cem",
    "y_only",
    "y_z",
    "y_z_g",
    "yzg_adapter",
]

# Primary tests for Bonferroni (K=3)
PRIMARY_PAIRS = [("y_z_g", "cem"), ("y_z_g", "sim_anneal"), ("y_only", "cem")]


def budget_for(n: int) -> int:
    return 50 * n


def heavy_sa_ref(evaluate, n, B, seed: int) -> float:
    """Independent heavy SA reference for n>16. Disjoint seed family."""
    rng = np.random.default_rng(10_000_000 + seed)
    out = sim_anneal(evaluate, n, 50 * B, rng, temp0=2.0)
    # also a greedy pass
    rng2 = np.random.default_rng(20_000_000 + seed)
    from solvers import greedy_ls

    out2 = greedy_ls(evaluate, n, 10 * B, rng2)
    return float(max(out["best"], out2["best"]))


def make_maxcut_instances(n: int, n_graphs: int, base_seed: int = 42):
    instances = []
    for g in range(n_graphs):
        rng = np.random.default_rng(base_seed + 1000 * n + g)
        A = erdos_renyi(n, 0.3, rng)
        prob = maxcut_as_problem(A)
        B = budget_for(n)
        if n <= 16:
            opt, _ = brute_opt(A)
            ref = float(opt)
            ref_kind = "brute"
        else:
            ref = heavy_sa_ref(prob.evaluate, n, B, seed=base_seed + 1000 * n + g)
            ref_kind = "heavy_sa"
        instances.append({"id": f"maxcut_n{n}_g{g}", "problem": prob, "ref": ref, "ref_kind": ref_kind})
    return instances


def make_knapsack_instances(n: int, n_graphs: int, base_seed: int = 42):
    instances = []
    B = budget_for(n)
    for g in range(n_graphs):
        rng = np.random.default_rng(base_seed + 5000 * n + g)
        prob = knapsack(n, rng)
        ref = heavy_sa_ref(prob.evaluate, n, B, seed=base_seed + 5000 * n + g)
        instances.append({"id": f"knapsack_n{n}_g{g}", "problem": prob, "ref": ref, "ref_kind": "heavy_sa"})
    return instances


def make_qubo_instances(n: int, n_graphs: int, base_seed: int = 42):
    instances = []
    B = budget_for(n)
    for g in range(n_graphs):
        rng = np.random.default_rng(base_seed + 7000 * n + g)
        prob = random_qubo(n, rng)
        ref = heavy_sa_ref(prob.evaluate, n, B, seed=base_seed + 7000 * n + g)
        instances.append({"id": f"qubo_n{n}_g{g}", "problem": prob, "ref": ref, "ref_kind": "heavy_sa"})
    return instances


def run_family(name: str, instances: list, seeds_per: int = 3):
    records = []
    # Warm-start p-vector from previous graph (same family+n); never from current graph.
    prev_p_by_n: dict[int, object] = {}

    for inst in instances:
        prob = inst["problem"]
        n = prob.n
        B = budget_for(n)
        ref = inst["ref"]
        if abs(ref) < 1e-12:
            ref = 1e-12
        warm_p = prev_p_by_n.get(n)
        yzg_p_this_graph = None
        for s in range(seeds_per):
            trial_seed = hash((inst["id"], s)) % (2**31 - 1)
            row = {
                "family": name,
                "instance": inst["id"],
                "n": n,
                "seed": s,
                "ref": ref,
                "ref_kind": inst["ref_kind"],
                "B": B,
                "arms": {},
            }
            for arm in ARMS:
                rng = np.random.default_rng(trial_seed + 17 * (ARMS.index(arm) + 1))
                p0 = warm_p if arm == "yzg_adapter" else None
                out = run_arm(
                    arm,
                    prob.evaluate,
                    n,
                    B,
                    rng,
                    structure=prob.structure,
                    trial_seed=trial_seed,
                    p0=p0,
                )
                best = float(out["best"])
                # For maximization with possibly negative QUBO: ratio = best/ref if ref>0,
                # else 1 - (best-ref)/|ref| style → use best/ref when ref != 0, clamp reporting
                if ref > 0:
                    ratio = best / ref
                elif ref < 0:
                    # both negative: closer to 0 is better if maximizing? No — maximizing,
                    # ref is best known; ratio = best/ref if same sign (best<=ref<=0 → ratio>=1? wait)
                    # If maximizing and ref is best known (highest), best <= ref.
                    # If ref > 0: ratio in [?, 1]. If ref < 0 (QUBO): best <= ref < 0 → best/ref >= 1.
                    # Better metric: 1 - (ref - best) / max(|ref|, 1)  → 1 at optimum
                    ratio = 1.0 - (ref - best) / max(abs(ref), 1e-9)
                else:
                    ratio = 0.0
                # Cap absurd ratios if ref underestimates
                row["arms"][arm] = {
                    "best": best,
                    "ratio": float(ratio),
                    "evals": int(out["evals"]),
                    "wall": float(out["wall"]),
                    "hist": [(int(e), float(b)) for e, b in out.get("hist", [])],
                }
                if arm == "y_z_g" and s == 0 and "p_final" in out:
                    yzg_p_this_graph = out["p_final"]
            records.append(row)
            print(
                f"  {inst['id']} seed={s} YZG={row['arms']['y_z_g']['ratio']:.4f} "
                f"CEM={row['arms']['cem']['ratio']:.4f} SA={row['arms']['sim_anneal']['ratio']:.4f}",
                flush=True,
            )
        if yzg_p_this_graph is not None:
            prev_p_by_n[n] = yzg_p_this_graph
    return records


def summarize(records: list) -> dict:
    by_arm = {a: [] for a in ARMS}
    for r in records:
        for a in ARMS:
            by_arm[a].append(r["arms"][a]["ratio"])
    summary = {"n_trials": len(records), "arms": {}}
    for a in ARMS:
        arr = np.asarray(by_arm[a], dtype=np.float64)
        summary["arms"][a] = {
            "mean": float(arr.mean()),
            "sem": float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0,
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "median": float(np.median(arr)),
            "mean_wall": float(np.mean([r["arms"][a]["wall"] for r in records])),
        }
    # Paired tests
    tests = {}
    K = len(PRIMARY_PAIRS)
    for a, b in PRIMARY_PAIRS + [
        ("y_z_g", "greedy_ls"),
        ("y_z_g", "parallel_temper"),
        ("yzg_adapter", "y_z_g"),
        ("y_z", "cem"),
        ("classical_pair", "uniform"),
    ]:
        da = np.array([r["arms"][a]["ratio"] - r["arms"][b]["ratio"] for r in records])
        # one-sided: a > b
        if np.allclose(da, 0):
            p = 1.0
            stat = 0.0
        else:
            stat, p_two = stats.wilcoxon(da, zero_method="wilcox", alternative="greater")
            p = float(p_two)
            stat = float(stat)
        entry = {
            "mean_delta": float(da.mean()),
            "wilcoxon_stat": stat,
            "p_greater": p,
            "primary": (a, b) in PRIMARY_PAIRS,
        }
        if (a, b) in PRIMARY_PAIRS:
            entry["p_bonferroni"] = min(1.0, p * K)
        tests[f"{a}_vs_{b}"] = entry
    summary["tests"] = tests

    # Primary win check (for pooled MaxCut informative)
    t1 = tests["y_z_g_vs_cem"]
    t2 = tests["y_z_g_vs_sim_anneal"]
    t3 = tests["y_only_vs_cem"]
    summary["win_primary"] = bool(
        t1["mean_delta"] >= 0.005
        and t1.get("p_bonferroni", 1) < 0.05
        # prereg: all three primary tests — actually re-read
        # "raw p < 0.05/K where K=3 primary tests: (YZG vs CEM), (YZG vs SA), (Y vs CEM)"
        # So we need YZG>CEM by 0.005 AND Bonferroni on the three tests.
        # Strict reading: criterion 1 is only YZG vs CEM margin; criterion 2 is all three p-values.
        # I'll require criterion 1 + all three Bonferroni p < 0.05 for full win.
        and t1.get("p_bonferroni", 1) < 0.05
        and t2.get("p_bonferroni", 1) < 0.05
        and t3.get("p_bonferroni", 1) < 0.05
    )
    # Softer note
    summary["yzg_beats_cem"] = bool(t1["mean_delta"] >= 0.005 and t1.get("p_bonferroni", 1) < 0.05)
    return summary




def main():
    t_all = time.perf_counter()
    all_records = []
    summaries = {}

    # MaxCut sizes
    for n in [12, 16, 24, 32]:
        print(f"\n=== MaxCut n={n} ===", flush=True)
        inst = make_maxcut_instances(n, n_graphs=10)
        recs = run_family("maxcut", inst, seeds_per=3)
        all_records.extend(recs)
        summaries[f"maxcut_n{n}"] = summarize(recs)
        (BENCH / f"records_maxcut_n{n}.json").write_text(json.dumps(recs, indent=2))
        (BENCH / f"summary_maxcut_n{n}.json").write_text(json.dumps(summaries[f"maxcut_n{n}"], indent=2))
        print(json.dumps(summaries[f"maxcut_n{n}"]["arms"], indent=2)[:800], flush=True)

    # Pooled MaxCut informative n in {16,24,32}
    pooled = [r for r in all_records if r["family"] == "maxcut" and r["n"] in (16, 24, 32)]
    summaries["maxcut_pooled_16_24_32"] = summarize(pooled)
    (BENCH / "summary_maxcut_pooled.json").write_text(
        json.dumps(summaries["maxcut_pooled_16_24_32"], indent=2)
    )

    # Knapsack secondary
    for n in [16, 24]:
        print(f"\n=== Knapsack n={n} ===", flush=True)
        inst = make_knapsack_instances(n, n_graphs=10)
        recs = run_family("knapsack", inst, seeds_per=3)
        all_records.extend(recs)
        summaries[f"knapsack_n{n}"] = summarize(recs)
        (BENCH / f"records_knapsack_n{n}.json").write_text(json.dumps(recs, indent=2))
        (BENCH / f"summary_knapsack_n{n}.json").write_text(json.dumps(summaries[f"knapsack_n{n}"], indent=2))

    # QUBO secondary
    for n in [16, 24]:
        print(f"\n=== QUBO n={n} ===", flush=True)
        inst = make_qubo_instances(n, n_graphs=10)
        recs = run_family("qubo", inst, seeds_per=3)
        all_records.extend(recs)
        summaries[f"qubo_n{n}"] = summarize(recs)
        (BENCH / f"records_qubo_n{n}.json").write_text(json.dumps(recs, indent=2))
        (BENCH / f"summary_qubo_n{n}.json").write_text(json.dumps(summaries[f"qubo_n{n}"], indent=2))

    (BENCH / "summary_all.json").write_text(json.dumps(summaries, indent=2))
    (BENCH / "records_all.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "arms"} | {"arms": {a: {kk: vv for kk, vv in info.items() if kk != "hist"} for a, info in r["arms"].items()}} for r in all_records], indent=2)
    )
    print(f"\nDone in {time.perf_counter() - t_all:.1f}s", flush=True)
    print("Pooled win_primary:", summaries["maxcut_pooled_16_24_32"]["win_primary"])
    print("Pooled yzg_beats_cem:", summaries["maxcut_pooled_16_24_32"]["yzg_beats_cem"])


if __name__ == "__main__":
    main()

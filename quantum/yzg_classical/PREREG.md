# Classical Y/Z/G vs Strong Classical Solvers — Preregistration

**Date locked:** 2026-11-03 ~10:20 AM America/New_York  
**Author:** Grok Bot (executor) for lanner yen  
**QPU:** **NONE.** This experiment uses zero IBM Quantum time.  
**Code under test:** `/workspace/pr164/quantacap/src/quantacap/primitives/{ybit,zbit,ggraph}.py`  
**Working dir:** `/workspace/yzg_classical/`

## Research objective (reframed)

Can the **classical** Y/Z/G architecture (plus adapter-style warm-start) **outperform strong classical solvers** on useful combinatorial optimization?

This is **not** a quantum claim. Prior work showed Y/Z/G does not add accuracy beyond ideal quantum math on hardware, and Correlation Engine v1 did not beat matched classical samplers. Here we ask whether Y/Z/G is a better **classical** search architecture than CEM, SA, local search, and parallel tempering.

## Problems

1. **MaxCut** on Erdős–Rényi graphs, edge prob `p=0.3`, sizes **n ∈ {12, 16, 24, 32}**.  
   - OPT: brute force for **n ≤ 16**.  
   - For **n > 16**: reference cut = best of an independent heavy SA (budget `50 × B`, seed family disjoint from test seeds). Approximation ratio = cut / ref.  
2. **0-1 Knapsack** (QUBO-encoded via penalty): n ∈ {16, 24}, random weights/values, capacity ≈ 0.4 × sum(weights).  
3. **Random QUBO** (dense Ising / spin-glass style): n ∈ {16, 24}, symmetric J ~ N(0,1), h ~ N(0,0.5). Maximize xᵀQx (binary).

## Evaluation budget

- Per arm, per trial: **B = 50 × n** objective evaluations (fixed before runs).  
- Wall time recorded but **not** the primary budget (eval-count is).  
- All arms see identical graphs and paired seeds.

## Arms (locked)

| ID | Arm | Role |
| --- | --- | --- |
| U | `uniform` | Independent Bernoulli(0.5) samples |
| SA | `sim_anneal` | Simulated annealing, 1-bit flips |
| LS | `greedy_ls` | Multi-start 1-opt local search |
| PT | `parallel_temper` | Parallel tempering (4 replicas) |
| CP | `classical_pair` | Pairwise-correlated Bernoulli (empirical Ising fit on elite pool from short SA probe, or Gaussian-copula on random elite — **fit only on independent probe samples**, not test evals stolen) |
| CEM | `cem` | Plain cross-entropy method (elite quantile 0.2, α=0.7 smoothing) — **control for Y** |
| Y | `y_only` | CEM-style but per-bit probs maintained via YBit amplitude+adjusted_prob updates |
| YZ | `y_z` | Y + ZBit seeded bias mixed into init / sampling |
| YZG | `y_z_g` | Y+Z + GGraph relevance over the **problem graph** (edge adjacency for MaxCut; |Q| for QUBO) to reweight which variables update |
| AD | `yzg_adapter` | YZG warm-started from an adapter (elite p-vector) saved from a **different** same-n graph |

**Fairness note:** Y/Z/G is designed as a probabilistic model-based search like CEM, not as a drop-in qubit. If Y ≈ CEM, Y adds nothing. ZBit is a seeded classical scalar; GGraph is a deterministic mass-propagation graph.

## Design of Y/Z/G search (locked before results)

1. Maintain vector `p ∈ (0,1)^n`. Sample candidates ~ indep Bernoulli(p).  
2. Each generation: sample `pop` candidates (pop = max(20, n)), evaluate, take elite top 20%.  
3. **CEM:** `p ← (1−α)p + α · mean(elite)`.  
4. **Y-only:** for each bit i, set YBit amplitudes from elite fraction f_i = mean(elite[:,i]), ZBit neutral/fixed; set `p_i = YBit.adjusted_prob_1()` with `lam` mixing amplitude p and a mild prior 0.5.  
5. **Y+Z:** ZBit(seed=trial_seed+i) supplies `bias_sigma` into YBit.  
6. **Y+Z+G:** build GGraph with `n_nodes=n` (or small multiple), edges from problem adjacency; `influence` mass on even/odd used as a soft multiplier on update step-size per variable (variables with high relevance update faster).  
7. **Adapter:** after finishing graph g of size n, save elite `p` via JSON adapter; next same-n graph loads it as warm start (else cold 0.5).

## Trials & stats

- **30 paired trials** per problem family×size (10 instances × 3 seeds).  
- Primary metric: **best-found approximation ratio** (or normalized objective for knapsack/QUBO vs reference).  
- Also report wall time and ratio-vs-evals curves (checkpoint every B/10).  
- Tests: paired Wilcoxon signed-rank, one-sided “arm A > arm B”.  
- **Bonferroni:** multiply p by number of **primary** pairwise tests (see win criteria).

## Win criteria (locked)

**Primary win (all must hold):**

1. Mean approx. ratio of **`y_z_g` exceeds `cem` by ≥ 0.005** absolute, pooled across MaxCut n∈{16,24,32} (the informative sizes; n=12 reported but may ceiling).  
2. One-sided Wilcoxon on paired trial deltas: raw p < 0.05 / K where **K = 3** primary tests: (YZG vs CEM), (YZG vs SA), (Y vs CEM). Bonferroni-corrected.  
3. Equal eval budgets as defined above.

**Secondary (informative, not required to “win”):**

- Does any Y* arm beat SA / PT / LS at equal B?  
- Does `yzg_adapter` beat cold `y_z_g`?  
- Knapsack / QUBO: same comparisons, labeled secondary family.

**Null / fail (default expectation if architecture is just CEM in costume):**  
If YZG ≤ CEM within 0.005 or corrected p ≥ 0.05 → **Y/Z/G does not beat plain CEM**; Y adds nothing beyond standard model-based search. Report honestly. No quantum language.

## Honesty constraints

- Matching or wrapping classical probabilities in YBit/ZBit/GGraph does not create quantum capability.  
- Strong local search often dominates sampling methods at equal eval counts (seen in QCE v1).  
- Ceiling effects at small n will be flagged, not spun as wins.

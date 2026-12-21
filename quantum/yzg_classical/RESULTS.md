# Classical Y/Z/G vs Strong Classical Solvers — RESULTS

**Date:** Tuesday Nov 3, 2026 (~10:20–10:25 AM America/New_York)  
**Prereg:** [`PREREG.md`](PREREG.md) (locked before runs)  
**QPU used:** **0 seconds** (none)  
**Code:** `/workspace/pr164/quantacap/src/quantacap/primitives/{ybit,zbit,ggraph}.py`  
**Runtime:** ~95 s wall for full suite on this box

## Plain-language summary (<200 words)

We tested whether classical Y/Z/G search beats strong classical solvers on MaxCut (n=12–32), knapsack, and random QUBO — **no quantum hardware**. Every method got the same evaluation budget (B=50×n), 30 paired trials per size, Wilcoxon + Bonferroni.

On the prereg primary pool (MaxCut n=16+24+32, 90 trials), mean approx. ratios were: **greedy local search 0.996**, parallel tempering **0.990**, simulated annealing **0.990**, **Y-only 0.980**, Y+Z **0.970**, Y+Z+G **0.968**, adapter-warm YZG **0.971**, plain CEM **0.955**, pairwise correlated **0.946**, uniform **0.906**.

YZG beat CEM by **+0.013** (Bonferroni p≈0.0037), and Y-only beat CEM by **+0.025** — so the YBit probability wrap is not identical to CEM. But YZG **lost to SA by −0.022** and to local search by −0.029. **Prereg primary win = false** (needed YZG≫CEM *and* YZG≫SA). Adding Z/G did not help over Y-only. Adapter warm-start was a wash (+0.003, p≈0.26). Local search still wins MaxCut/QUBO. Knapsack favors model-based methods because 1-bit SA struggles with the soft capacity penalty (secondary).

**Verdict:** Y/Z/G is a decent CEM-style classical searcher, slightly above plain CEM, **not** better than strong local-search solvers. No reason to prefer it over greedy/SA/PT for JARVIS optimization.

---

## Setup recap

| Item | Value |
| --- | --- |
| Arms | uniform, SA, greedy LS, parallel tempering (4), classical pairwise, CEM, Y, Y+Z, Y+Z+G, YZG-adapter |
| Budget | B = 50×n objective evals |
| Trials | 10 instances × 3 seeds = 30 per size |
| MaxCut OPT | brute n≤16; independent heavy SA (50×B) + greedy for n>16 |
| Primary pool | MaxCut n∈{16,24,32} |
| Primary tests (K=3 Bonferroni) | YZG>CEM, YZG>SA, Y>CEM |

---

## Primary: MaxCut pooled n=16,24,32 (90 trials)

| Arm | Mean ratio | SEM | Mean wall (s) |
| --- | ---: | ---: | ---: |
| greedy_ls | **0.9965** | 0.0008 | 0.011 |
| parallel_temper | 0.9905 | 0.0015 | 0.014 |
| sim_anneal | 0.9899 | 0.0018 | 0.013 |
| y_only | 0.9798 | 0.0027 | 0.040 |
| yzg_adapter | 0.9707 | 0.0028 | 0.060 |
| y_z | 0.9696 | 0.0029 | 0.058 |
| y_z_g | 0.9679 | 0.0031 | 0.059 |
| cem | 0.9548 | 0.0039 | 0.014 |
| classical_pair | 0.9460 | 0.0036 | 0.015 |
| uniform | 0.9055 | 0.0032 | 0.012 |

### Prereg tests

| Comparison | Mean Δ | p (greater) | Bonferroni p | Pass? |
| --- | ---: | ---: | ---: | --- |
| YZG vs CEM | **+0.0131** | 0.00123 | **0.0037** | margin+sig yes |
| YZG vs SA | **−0.0220** | ~1 | 1.0 | **no** |
| Y vs CEM | **+0.0250** | 2.5e-7 | **7.4e-7** | yes |

**win_primary = false** (YZG does not beat SA).  
**yzg_beats_cem = true** (informative, not a full win).

Secondary: adapter vs cold YZG Δ=+0.0028, p=0.26 (null). YZG vs greedy Δ=−0.0285. YZG vs PT Δ=−0.0226.

---

## Per-size MaxCut

| Arm | n=12 | n=16 | n=24 | n=32 |
| --- | ---: | ---: | ---: | ---: |
| greedy_ls | 1.000 | 0.999 | 0.997 | 0.993 |
| sim_anneal | 1.000 | 0.993 | 0.988 | 0.989 |
| parallel_temper | 1.000 | 0.996 | 0.991 | 0.984 |
| y_only | 0.998 | 0.977 | 0.987 | 0.975 |
| y_z_g | 0.996 | 0.977 | 0.972 | 0.955 |
| cem | 0.973 | 0.954 | 0.955 | 0.956 |
| uniform | 0.972 | 0.927 | 0.901 | 0.888 |

n=12 is near-ceiling for local search (flagged in prereg). At n=32, YZG ≈ CEM (Δ=−0.001); Y-only still leads the model-based pack.

---

## Secondary families

### Knapsack (soft penalty QUBO)

SA is a **weak** baseline here (1-bit flips fight the capacity penalty). Model-based arms often beat the heavy-SA reference (ratios > 1) — that means the reference underestimated OPT, not that methods exceed true OPT. Rank-order among arms is still informative:

| Arm | n=16 | n=24 |
| --- | ---: | ---: |
| y_only | 1.038 | 1.059 |
| y_z_g | 1.030 | 1.028 |
| cem | 0.958 | 1.000 |
| parallel_temper | 0.942 | 0.910 |
| greedy_ls | 0.931 | 0.918 |
| sim_anneal | 0.703 | 0.702 |

YZG≫CEM holds; YZG also beats SA/LS on this landscape. Treat as **secondary**, landscape-specific.

### Random QUBO

| Arm | n=16 | n=24 |
| --- | ---: | ---: |
| greedy_ls | 1.000 | 1.000 |
| parallel_temper | 1.000 | 0.996 |
| sim_anneal | 0.995 | 0.979 |
| y_z_g | 0.994 | 0.972 |
| y_only | 0.991 | 0.989 |
| cem | 0.949 | 0.922 |
| uniform | 0.823 | 0.694 |

Same pattern as MaxCut: YZG > CEM, but LS/PT/SA still on top or tied.

---

## Interpretation (honest)

1. **YBit is not a free lunch over CEM, but it is not a no-op either.** The nonlinear YBit probability map + elite updates beat plain CEM on MaxCut/QUBO/knapsack at equal budgets. That is a real classical modeling effect, not quantum.
2. **ZBit and GGraph did not add value** on MaxCut: Y-only ≥ Y+Z ≥ Y+Z+G in the primary pool. G’s even/odd relevance reweighting is too crude for these graphs.
3. **Adapter warm-start** across same-n graphs did not significantly help.
4. **Strong local search wins** the prereg question for MaxCut and QUBO. Y/Z/G should not replace SA/LS/PT as a JARVIS optimization primitive.
5. Knapsack results show where population/model-based search can beat naive SA — useful, but not the primary win criterion.

## What this means for the research direction

Reframing to “better classical architecture” was the right call. Evidence so far: Y/Z/G ≈ CEM+ (mild upgrade), **≪** local search on standard combinatorial objectives. Next classical work should either (a) hybridize Y-probs with local search (e.g., CEM proposals + 1-opt polish, counted in the same budget), or (b) pick tasks where model-based search is known to dominate — not claim Y/Z/G alone as a solver.

---

## Reproducibility

```text
/workspace/yzg_classical/
  PREREG.md
  RESULTS.md
  run_bench.py
  solvers.py
  problems/maxcut.py
  problems/qubo_knapsack.py
  bench/summary_*.json
  bench/records_*.json
  bench/run.log
```

```bash
cd /workspace/yzg_classical && python3 run_bench.py
```

No IBM token, no QPU.

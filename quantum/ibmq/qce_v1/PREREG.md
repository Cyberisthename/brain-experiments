# Quantum Correlation Engine v1 — Preregistration

**Date locked:** 2026-11-03 ~10:12 AM America/New_York  
**Author:** Grok Bot (executor) for lanner yen  
**QPU budget (HARD CAP):** 90 seconds wall/charge for this experiment. Remaining monthly free time (~594 s at start) is reserved for later work.  
**Backend preference:** least-busy operational IBM Quantum backend with ≥16 qubits (likely `ibm_marrakesh`).

## Research question

Do **hardware-derived higher-order correlations** from IBM measurement bitstrings contain useful structure for discrete optimization that a **classical sampler matched to the same low-order statistics** misses?

This is **not** a quantum-advantage claim. At 8–16 qubits the distributions are classically simulable. Matching quantum math ≠ quantum computer. The comparison of interest is **HW-learned generator vs classical correlated baselines** that see the same data statistics.

## What we will collect (QPU)

On one least-busy real backend, **one batched job**:

| Circuit family | Qubits | Role |
| --- | ---: | --- |
| QAOA p=1 MaxCut, 3 angle settings | 8 | Problem-aligned correlated samples |
| QAOA p=2 MaxCut, 2 angle settings | 8 | Deeper problem correlations |
| Hardware-efficient entangler (2 layers RY+CX ring) | 8 & 12 | Generic multipartite correlations |

- Shots: **4096** per circuit (target total ~7 circuits → ~28k shots).  
- Save: raw counts, bitstrings (or counts), calibration snapshot, job metadata, usage before/after.  
- If queue/transpile cost threatens the 90 s **usage** cap, shrink to 8q-only and/or fewer angles **before** submit (never exceed 90 s charge).

## Generators / arms (fixed before looking at opt results)

All arms draw candidates under the **same evaluation budget** \(B\) (number of objective evaluations). Many random seeds; paired across arms.

| ID | Arm | Description |
| --- | --- | --- |
| a | `uniform` | Independent fair Bernoulli bits |
| b2 | `classical_pair` | Classical sampler matched to HW empirical 1st + 2nd-order stats (Ising / pairwise Boltzmann / Gaussian-copula Bernoulli) |
| b3 | `classical_triplet` | Same + selected 3rd-order (triplet) terms |
| c | `ideal_qaoa` | Ideal statevector / noiseless Aer samples of the same QAOA circuits (or MaxCut-optimal QAOA angles if cheap) |
| d | `noisy_aer` | Aer + `NoiseModel.from_backend` samples of those circuits |
| e | `raw_hw` | Resample / bootstrap from collected HW counts (no extra model) |
| f | `learned_hw` | Generator fit to HW samples (small autoregressive **or** Bernoulli mixture **or** pairwise+triplet Ising — choose one primary in code, note the other as ablation if time) |
| g | `sa_greedy` | Simulated annealing / greedy local search at **equal** evaluation count (strong classical baseline) |

**Primary generator for (f):** pairwise+triplet Ising / Boltzmann (pseudolikelihood), with a small order-1 autoregressive (MADE-style / sequential Bernoulli) as backup if Ising fit is unstable.

## Optimization tasks

1. **MaxCut** on several Erdős–Rényi / regular random graphs with **n = 8** (and n = 12 if we have 12q samples; else pad/truncate consistently). Metric: **approximation ratio** = cut(s) / OPT (OPT via brute force for n≤16 or Goemans-style upper bound if needed; for n=8/12 we brute-force OPT).  
2. **Fly-wiring discrete search** in `/workspace/flybrain/sbqa` **only if easily adaptable** within this run; otherwise **MaxCut/QUBO only** (explicit fallback — fly-wiring needs torch reservoir evals and is not required for the correlation question).

## Win criteria (locked)

**Primary (must meet all):**

1. On MaxCut, across ≥20 graph×seed pairs, mean best-found approximation ratio of **`learned_hw` (f)** exceeds the better of **`classical_pair` (b2)** and **`classical_triplet` (b3)** by **≥ 0.005 absolute** (0.5 percentage points).  
2. One-sided Wilcoxon signed-rank (or paired permutation) on paired best-ratios: **p < 0.05**.  
3. Same evaluation budget \(B\) for every arm; \(B\) fixed before running (default \(B=200\) candidate evals for pure sampling arms; SA/greedy also capped at 200 evals).

**Secondary (informative, not win):**

- Does (f) or (e) beat `uniform` (a)?  
- Does (f) beat `ideal_qaoa` (c) / `noisy_aer` (d)? (Not expected if HW ≈ ideal+noise.)  
- Does any correlation arm beat `sa_greedy` (g)? (Unlikely at equal evals; report honestly.)

**Fail / null (expected default):** If (f) ≤ max(b2, b3) within tolerance, verdict is: **hardware-derived structure does not beat a classical sampler matched to the same low-order stats** at this scale. Say so plainly. No quantum-advantage language.

## Analysis rules

- Preregistered comparisons only for the win call; exploratory plots allowed but labeled.  
- Report mean ± SEM and paired deltas.  
- Document QPU seconds used and remaining estimate.  
- Never log/print/commit `IBM_QUANTUM_TOKEN`.

## Honesty constraints

- Small-qubit HW distributions are classically simulable.  
- Ideal QAOA samples already encode the same designed correlations without a QPU.  
- Useful outcome of a null: calibrates expectations for Correlation Engine claims before spending more QPU time.

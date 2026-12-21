# Quantum Correlation Engine v1 — RESULTS

**Date:** Tuesday Nov 3, 2026 (~10:15–10:18 AM America/New_York)  
**Prereg:** [`PREREG.md`](PREREG.md) (locked before QPU submit)  
**Backend:** `ibm_fez` (least-busy; job `dbkvla56p51s73cnfkt0`)  
**QPU charge this experiment:** **10 seconds** (hard cap was 90 s)  
**Monthly usage after:** consumed **16 s** / 600 s → **~584 s (~9 m 44 s) remaining**  
**Shots:** 4096 × 7 circuits (5× QAOA-8 MaxCut angles, HEA-8, HEA-12)  
**No quantum-advantage claim.** 8–12 qubit distributions are classically simulable.

Fly-wiring discrete search in `/workspace/flybrain/sbqa` was **not** adapted (reservoir/torch eval path); prereg fallback → **MaxCut only**.

---

## Plain-language summary (<220 words)

We spent **10 s** of IBM time on `ibm_fez` (under the 90 s cap; **~9 m 44 s** free time left) collecting ~28k correlated bitstrings from QAOA MaxCut and entangling circuits. From those samples we fit classical generators (pairwise Ising, triplet Ising, autoregressive) and compared them to uniform random, matched classical correlated samplers, ideal/noisy QAOA samples, raw hardware resampling, and SA/greedy — all with **200** candidate evaluations × 30 graph/seed trials.

On **8-node** MaxCut almost every method hit the optimum (too easy; ceiling). On informative **12-node** MaxCut, mean best approximation ratios were:

| Arm | Mean approx. ratio |
| --- | ---: |
| SA / greedy | **0.995** |
| Uniform random | **0.942** |
| Classical triplet-matched | **0.933** |
| Learned-from-HW (AR) | **0.928** |
| Ideal QAOA samples | **0.924** |
| Classical pair-matched | **0.922** |
| Raw HW resample | **0.916** |
| Noisy Aer | **0.911** |

**Prereg win?** No. Learned-HW was **0.011 worse** than the best matched classical correlated sampler (Wilcoxon p≈0.73 for “better”). It also did not beat plain random. **Verdict:** at this scale, hardware-derived correlations do **not** beat a classical sampler that copies the same low-order stats. Local search still wins. Remaining QPU should go to hardware-noise learning (plan C), not more Correlation Engine sampling.

---

## QPU collection

| Circuit | Qubits | Depth (transpiled) | Unique bitstrings / 4096 |
| --- | ---: | ---: | ---: |
| qaoa_p1_a0/a1/a2 | 8 | 85–86 | 253–256 |
| qaoa_p2_a0/a1 | 8 | 176–177 | 256 |
| hea_8_l2 | 8 | 115 | 238 |
| hea_12_l2 | 12 | 98 | 1443 |

Calibration snapshot: `data/calibration.json`. Usage log: `data/usage_before_after.json`.

---

## Generators

Fit on pooled HW bits (8q pool N=24576 subsampled; 12q N=4096):

- Pairwise Ising (pseudolikelihood) → arm `classical_pair`
- Pairwise + selected triplet Ising → arm `classical_triplet`
- Order-1 autoregressive Bernoulli → primary arm `learned_hw`
- Empirical count bootstrap → arm `raw_hw`

Higher-order fit slightly improved train NLL (8q: pair 5.40 → trip 5.37; 12q: 7.24 → 6.78) but that did **not** translate into better MaxCut search.

---

## Benchmark details

- Metric: best-found cut / OPT (brute-force OPT, n≤12).  
- Budget B=200 objective evals per arm per trial.  
- 10 graphs × 3 seeds = 30 paired trials.  
- Primary test (locked): `learned_hw` vs max(`classical_pair`,`classical_triplet`); need mean Δ≥0.005 and one-sided Wilcoxon p<0.05.

### n=8 (ceiling; supplementary)

Almost all arms median 1.0. Mean `learned_hw` 0.982 vs best classical-corr 1.000 (Δ=−0.018, p_greater≈0.98). **Null.** SA/greedy 1.000. See `bench/summary.json`.

### n=12 (primary informative)

| Arm | Mean | SEM | Frac hitting OPT |
| --- | ---: | ---: | ---: |
| sa_greedy | 0.995 | 0.004 | 0.93 |
| uniform | 0.942 | 0.008 | 0.33 |
| classical_triplet | 0.933 | 0.007 | 0.17 |
| learned_hw | 0.928 | 0.009 | 0.23 |
| ideal_qaoa | 0.924 | 0.008 | 0.17 |
| classical_pair | 0.922 | 0.008 | 0.17 |
| raw_hw | 0.916 | 0.008 | 0.13 |
| noisy_aer | 0.911 | 0.007 | 0.07 |

**Primary:** mean Δ (`learned_hw` − best classical corr) = **−0.0106**, Wilcoxon greater p=**0.73** → **win_prereg = false**.  
vs uniform: Δ=−0.014, p=0.87 (not better).

Artifacts: `bench/summary_n12.json`, `bench/records_n12.json`.

---

## Interpretation (honest)

1. Matching / learning HW bitstring stats yields a **classical** generative model. Once you have the samples, the QPU is no longer needed for sampling.  
2. At 8–12 qubits, a classical sampler matched to the same 1st–3rd order moments captures essentially all useful structure for this MaxCut budget; the AR “learned HW” model does not add search value.  
3. Problem-aligned **ideal QAOA** samples did not beat uniform by much here either at B=200 — MaxCut landscape + small n still leave local search dominant.  
4. **Null is useful:** Correlation Engine v1 should not be sold as a JARVIS optimization primitive based on this evidence.

## What not to do next with QPU minutes

Do **not** burn remaining time repeating larger Correlation Engine sampling at ≤16 qubits expecting advantage over matched classical models.

## Better next use of remaining ~584 s (suggestion)

**Plan C — Quantum Hardware Learning System:** train/evaluate a noise + drift model on calibration + targeted tomography-like circuits; that information is not classically free from theory alone. Keep Correlation Engine classical-offline if desired (replay saved counts for free).

---

## Reproducibility

```text
/workspace/ibmq/qce_v1/
  PREREG.md
  RESULTS.md
  collect_hw.py learn.py benchmark.py benchmark_n12.py
  maxcut.py circuits.py
  data/  models/  bench/
```

Token only via env `IBM_QUANTUM_TOKEN` (never written). Classical re-fits and MaxCut benches need no QPU.

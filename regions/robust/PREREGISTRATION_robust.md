# Preregistration: Robustness under lesion, noise, few-shot, hyperparams

**Date:** 2026-10-28  
**Status:** preregistered BEFORE any robust result is written  
**Motivation:** On intact MC / NARMA, same-size ER often beats real wiring because random graphs have a fatter mid-spectrum of eigenvalues (more independent echoes). Brains did not evolve to memorize noise. This suite asks where real topology should win: under neuron loss, input/state noise, limited readout data, and untuned hyperparameters.

## Arms (identical graft protocol to frankenstein)

Reuse `frankenstein.build_arm` / block builders. Block ρ=1 before bridges; bridge σ=0.05; global ρ=0.9 after stacking. Drive = union of L4 / L4-proxy. Leak default 0.2.

| Arm | Definition |
|---|---|
| FLY_CX | fly CX alone |
| FRANKEN | real mouse + real human + real fly CX |
| ER | same-size nnz-matched \|N(0,1)\| ER per block |
| SHUF | degree-preserving shuffle per block |
| DENS_MATCHED | same N+nnz, \|w\| bootstrapped from real \|W.data\| per block |

No BEST_OF, no Hebb, no T0, no maze (out of scope for this suite).

## Seeds / tasks / stats

- Test seeds: **0–7**
- Primary scores: **MC** (↑) and **NARMA NRMSE** (↓), same wash/tr/te as frankenstein fast (MC: 200/1500/500 D=100; NARMA: 200/1500/500)
- Primary contrasts: FRANKEN vs {ER, SHUF, DENS_MATCHED, FLY_CX} on each robustness summary metric
- Bonferroni over all FRANKEN-vs-control contrasts declared below (family-wise across the suite's planned contrasts)
- Mann–Whitney U on per-seed summaries; two-sided

## Tests (run order: lesion → noise → few-shot → hyperparam)

### (1) Lesion

- Conditions: **random** deletion of {5, 10, 20, 40}% of neurons; separately **hub-targeted** deletion of the same fractions by highest total degree (in+out)
- Implementation: silence lesioned neurons each step (`x[les]=0`); **do not retrain W**; **retrain readout** on the lesioned dynamics
- Also run **intact** (0%) once per arm×seed×task as baseline
- Per-seed metric: **retention**  
  - MC: `MC_lesion / MC_intact` (higher = more robust)  
  - NARMA: `NARMA_intact / NARMA_lesion` clipped to [0, 2] (higher = more robust; >1 means lesion somehow helped)
- Summaries for stats: mean retention over the four fractions, separately for random and hub; also retention at 40% alone
- **Planned contrasts (lesion):** FRANKEN vs each control on (mean retention random MC, mean retention hub MC, mean retention random NARMA, mean retention hub NARMA, retention@40% random MC, retention@40% hub MC) → counted in Bonferroni family

### (2) Input / state noise

- Five noise levels σ ∈ {0.0, 0.25, 0.5, 1.0, 2.0}
- **Input noise:** add N(0,σ²) to the drive input each step (re-simulate)
- **State noise:** run clean reservoir once; add N(0,σ²) to state matrix X before ridge train/test (no new simulation; reuse X)
- Per-seed metric: score vs σ; **area under curve** of retention vs σ (trapezoid; retention defined as in lesion for MC/NARMA)
- **Planned contrasts:** FRANKEN vs each control on AUC (input-MC, input-NARMA, state-MC, state-NARMA)

### (3) Few-shot readout

- One clean simulation per arm×seed×task; reuse X
- Train ridge on the first {50, 100, 200, 500, full=1500} wash-excluded training samples; evaluate on the same held-out test split
- Per-seed metric: score at each n_train; also **n_train needed to reach 90% of that arm's own full-train score** (interpolation; NaN if never)
- **Planned contrasts:** FRANKEN vs each control on score at n=100 (MC and NARMA) and on n90 (MC)

### (4) Hyperparameter robustness

- Grid (small, 4×4): global ρ ∈ {0.5, 0.7, 0.9, 1.1} × leak ∈ {0.1, 0.2, 0.4, 0.6}
- Rescale W to each ρ (from the same unscaled graft); vary leak at runtime
- Tasks: MC and NARMA
- Per-seed metric: **fraction of the 16 grid cells within 90% of that arm×seed's own best** (MC: ≥0.9×best; NARMA: ≤ best/0.9 for NRMSE)
- **Planned contrasts:** FRANKEN vs each control on that fraction (MC and NARMA)

## Predictions (locked before run)

1. **Lesion:** FRANKEN and FLY_CX lose less retention than ER under both random and hub lesions (real sparse loop structure is less hub-brittle than fat-spectrum ER). SHUF may be intermediate. DENS_MATCHED unclear vs FRANKEN.
2. **Noise:** FRANKEN / FLY_CX higher AUC retention than ER under input and state noise.
3. **Few-shot:** **unclear** — ER's richer echo space may still win with little data; real wiring might win if its features are more stable. No directional claim.
4. **Hyperparams:** FRANKEN / FLY_CX have a larger fraction of the ρ×leak grid within 90% of their own best than ER (replicates the Round-2 robustness story on the frankenstein graft).

## Deviations

None at prereg time. Any post-hoc change will be labeled in RESULTS.

## Compute policy

Nice'd workers (nice 19), 2–3 workers while mouse hybrid / other high-priority jobs run; more workers after hybrid finishes. Skip T0 and maze.

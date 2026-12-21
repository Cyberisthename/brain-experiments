# Quantum Error Cartography — RESULTS

**Date:** Tuesday Nov 3, 2026 (~10:30–10:40 AM America/New_York)  
**Prereg:** [`PREREG.md`](PREREG.md) (locked before QPU; documents reused vs new)  
**Backend:** `ibm_fez` (least busy; pending=0 at select; prior QCE-v1 data already on fez)  
**Patch:** physical qubits `[25, 37, 44, 45, 46, 47, 48, 57]` (8 connected; edges in `data/patch.json`)  
**Project QPU spent:** **37 s** (hard cap 480 s; reserve ≥90 s kept)  
**Monthly usage after:** **53 / 600 s** → **547 s remaining**  
**Jobs:** `{'exp1_readout': 14, 'exp2_xtalk': 6, 'exp3_mirrors': 9, 'exp4_repeat': 4, 'exp4_matched': 4}`  

**Framing:** reusable mathematical representation of **interacting errors** (not hardware imitation). Crosstalk / correlated noise are known (IBM calibration docs; Hyyppä et al. crosstalk mitigation; Minev-style noise learning). Novelty only if CET wins H3.

---

## Plain-language summary (<250 words)

We mapped real errors on an 8-qubit patch of **ibm_fez** using **37 s** of QPU (well under the 480 s cap; **~547 s** monthly left). Most of Exp1 came **for free** from saved + live calibration; new jobs measured joint readout, simultaneous-vs-isolated mirrors, depth-varying mirrors with known ideal outputs, and a matched drift repeat.

**Crosstalk (H1):** driving neighbor pairs raised the target-pair flip rate by about **+71%** at depth 4 and **+107%** at depth 8 (bootstrap CIs exclude 0).

**Correlated errors (H2):** adjacent error-event mutual information was significant at every depth (permutation p≈0.001), peaking near depth 8 (~0.074 bits).

**Correlated Error Tensor (H3):** on held-out depth-8 mirrors, exact-MLE models gave held-out NLL (bits/shot): independent **4.803**, pairwise Ising **4.467**, CET (pairwise+triplets) **4.433**, calibration/Aer proxies worse (~7.01 / ~5.48). CET beat independent by **0.369** bits/shot and pairwise by **0.034** (both CIs exclude 0); **BIC prefers CET**.

**Verdict:** H1–H3 all pass on this patch. The higher-order error tensor is a **candidate reusable representation** of interacting failures — check prior art before any invention claim. Drift TVD mir↔repeat ≈ **0.103**.

---

## Reuse vs new (executed)

| Item | Status |
| --- | --- |
| T1/T2/readout/gate_error fingerprint | **Reused** prior `qce_v1` cal + **new $0** `calibration_current_fez.json` |
| QCE-v1 HEA/QAOA bitstrings | **Reused** as secondary outcome-MI only (`results/secondary_qce_v1_outcome_mi.json`); **excluded from H3** |
| Joint readout matrices | **New** Exp1 (14 s) |
| Simultaneous vs isolated | **New** Exp2 (6 s) |
| Mirror error events | **New** Exp3 (9 s) |
| Matched drift repeat | **New** Exp4 + Exp4_matched (4+4 s) |

---

## Exp1 — Fingerprint / joint readout

- Per-qubit assignment errors: `figs/exp1_readout_errors.png`, matrices in `results/exp1_readout.json`.
- Joint prep `|00⟩` excess both-flip vs product of marginals: mean Δ ≈ **0.0001** across patch edges (`figs/exp1_joint_readout_corr.png`).
- Full IRB skipped (no qiskit-experiments; budget); gate errors taken from backend properties.

## Exp2 — Crosstalk (H1)

Target edge `[37, 45]` with neighbors driven.

| Depth | Isolated flip | Simultaneous | Δ (sim−iso) | Rel. Δ | CI excludes 0? |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4 | 0.0328 | 0.0562 | 0.0233 | 0.71 | **True** |
| 8 | 0.0471 | 0.0975 | 0.0504 | 1.07 | **True** |

Plot: `figs/exp2_crosstalk.png`.

## Exp3 — Correlated error events (H2)

Ideal = all-zero after mirror. Adjacent MI (bits) and permutation p:

| Depth | Mean adj MI | 95% CI | perm p | mean flip |
| ---: | ---: | --- | ---: | ---: |
| 2 | 0.0174 | [0.0108, 0.0225] | 0.0010 | 0.0414 |
| 4 | 0.0396 | [0.0290, 0.0534] | 0.0010 | 0.0765 |
| 8 | 0.0742 | [0.0492, 0.1078] | 0.0010 | 0.1483 |
| 16 | 0.0528 | [0.0305, 0.0805] | 0.0010 | 0.2930 |

Plots: `figs/exp3_mi_vs_depth.png`, `figs/exp3_mi_heatmap.png`.  
Holdout for H3: **all depth-8 circuits** (prereg).

## Exp4 — Drift

Matched `rep2_*` vs `mir_*` (same depth/seed): mean TVD of error-event patterns **0.1031** (`figs/exp4_drift.png`, `results/exp4_drift.json`).

## Exp4 modeling / H3 — Correlated Error Tensor

Fit on depths {2,4,16}; test depth 8. Exact enumeration MLE (n=8).

| Model | NLL train | NLL test | k | BIC train |
| --- | ---: | ---: | ---: | ---: |
| Independent | 4.4907 | 4.8025 | 8 | 114825 |
| Pairwise Ising | 4.1493 | 4.4674 | 15 | 106171 |
| Cal indep proxy | 6.4586 | 7.0059 | — | — |
| Aer local noise | — | 5.4788 | — | — |
| **CET (pair+trips)** | 4.1138 | **4.4334** | 21 | **105323** |

- ΔNLL CET vs indep (test): **0.3692** bits/shot, 95% CI [0.3404109068456577, 0.4000653002351431]
- ΔNLL CET vs pairwise: **0.0340**, CI [0.025400999416540327, 0.04291816018320624]
- BIC prefers: **cet**
- Prereg H3 win: **True**

Triplets selected: `[[0, 1, 3], [4, 5, 6], [3, 4, 5], [4, 5, 7], [2, 3, 4], [1, 3, 4]]`. Plot: `figs/models_nll.png`. Models: `models/`.

## Limitations

- Small patch (8q); Open Plan; ~37 s total — not a device-wide cartography.
- Aer baseline is a **local** depolarizing+readout model, not full `NoiseModel.from_backend` on 156q (simulator width limit after transpile-to-backend).
- CET improvement over pairwise is real but **modest**; prior art on correlated noise / Gibbs random fields may already cover similar representations.
- Secondary QCE-v1 outcome MI is not flip-vs-ideal.

## Artifacts

- `data/` calibrations, bitstrings, job metadata, usage logs  
- `results/*.json` metrics  
- `figs/*.png`  
- `PREREG.md`, this `RESULTS.md`

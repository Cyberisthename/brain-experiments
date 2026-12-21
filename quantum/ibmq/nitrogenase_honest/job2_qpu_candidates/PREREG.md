# JOB2 PREREG — FBSC braid CHSH on ibm_fez (hardware preparability)

**Locked:** 2026-11-05 ~08:06 America/New_York (before QPU submit)  
**Dir:** `/workspace/ibmq/nitrogenase_honest/job2_qpu_candidates/`  
**Backend:** `ibm_fez`  
**Cap:** ≤ **30 s** QPU charge. Account remaining after JOB1: **389 s**. Floor: remaining ≥ **90 s** after this job.  
**Approval:** user t477u — run AFTER JOB1 finishes.

## Claim under test (honest framing)

Repo classical simulations report Horodecki CHSH **2.8250** (n=2,3) and **2.0351** (n=4) for
`fbsc_braid_state(OWNER_SEED=(0.57721,1.618034,2.71828), n)` from
`docs/artifacts/quantum_likeness/likeness_probes.py`.

**These were never measured on hardware.** This job asks only:

> Is that braid/FBSC state family **physically preparable** on ibm_fez well enough that a CHSH
> estimator (with readout-error mitigation) still **violates** the LHV bound 2?

**Not claimed even if S>2:**
- New physics / beyond-Tsirelson (ideal S≈2.825 < 2√2≈2.828 — standard near-MES Bell physics).
- Nitrogenase / chemistry relevance.
- That FBSC is a universal quantum simulator (family has ≤3 free params; measure-zero).

## Mapping to hardware

| n | Qubits used | What is prepared | What is measured |
|---|---|---|---|
| **2 (PRIMARY)** | 2 physical qubits on a connected fez edge | Full `fbsc_braid_state` via `Initialize`/`StatePreparation` of the exact 4-amp vector | 4 CHSH settings at Horodecki-optimal axes on (qA,qB); + 9 Pauli tomo bases; + 4 readout-cal states |
| 3 | 3 qubits (path) | Full 8-amp state | Measure qubits 0,1 only (reduced CHSH). **Deferred** unless n=2 finishes under budget |
| 4 | 4 qubits | Full 16-amp state | Same. **Deferred** (ideal S only 2.035 — weak under noise) |

Primary qubit pair: prefer high-fidelity connected pair including or near the EUREKA q45 calibration qubit if coupling allows; else best 2Q ECR edge by reported gate error.

## Local gate (must pass before submit)

1. Exact Horodecki on statevector: n=2,3 → CHSH ∈ [2.824, 2.826]; n=4 → ∈ [2.034, 2.036].
2. Aer shot simulation of the **same circuits** (no noise): S within ±0.05 of exact at 8192 shots.
3. Freeze `collect_chsh_hw.py` + `analyze_chsh_hw.py` sha256 into `audit/`.

## QPU protocol (frozen)

- SamplerV2, measure twirling ON.
- Explicit 4-state readout calibration → invert 4×4 confusion matrix in analysis (REM).
- Shots (default; may downscale if usage estimate ≥28 s): CHSH 4×8192; tomo 9×2048; cal 4×2048.
- Single Sampler job if possible.
- Hard abort if remaining < 90+est or est > 30.

## Pass / fail (prereg)

| Outcome | Meaning |
|---|---|
| REM S − 1.96·σ > 2 | Hardware violation: state is preparable enough for standard Bell entanglement |
| REM S > 2 but CI overlaps 2 | Inconclusive |
| REM S ≤ 2 | Preparation/noise killed the violation (family may still be classically CHSH-violating) |
| Fidelity to ideal \|ψ⟩ from tomo | Report F±; no pass threshold (descriptive) |

## Analysis freeze

`analyze_chsh_hw.py` only. No post-hoc axis re-optimization on hardware data.

## Axes note (locked with collect)
Horodecki SVD construction (a1=u1,a2=u2; b± ∝ t1 v1 ± t2 v2). The likeness_probes `chimax_settings` grid returns near-zero S for this state and is NOT used for hardware.


# EINSTEIN-Q — PREREGISTRATION
**Date (America/New_York):** Thursday Nov 5, 2026 ~1:23 PM ET  
**Directory:** `/workspace/physics/einsteinq/`  
**Backend target (if QPU):** `ibm_fez`  
**Budget (locked):** remaining assumed **350 s**; hard cap **≤40 s** this job; remaining after **≥90 s**.  
**Status at write:** classical + ideal Aer + noisy Aer first. QPU submit only after local gate passes AND explicit user approval (t502u).

## What this is / is not
- **Is:** a small **analog** of a free quantum field on a lattice with a Rindler-like (position-dependent) metric, used to test whether a Trotter/Givens circuit + hardware reproduces a **computational prediction of that model**.
- **Is not:** a test of whether Einstein’s GR is “correct,” a real black hole, a proof of Unruh radiation in nature, or a claim of quantum advantage.
- A QPU run only checks that noisy hardware tracks the same model the simulator does.

## Existing ibm_fez data audit (before new circuits)
Inspected: `qdr`, `eureka`, `autocarto`, `qec_map`, `nitrogenase_honest`, plus root `/workspace/ibmq/results`.

| Project | What it measured | Constrains curved-spacetime / gravity-analog model? |
| ------- | ---------------- | --------------------------------------------------- |
| QDR | Ramsey T2*, echo T2, Bloch process map, ZZ η on q45/46 | **No** — only device dynamics / noise |
| EUREKA | Offline equation search on QDR; drift Ramsey; recal follow-ups | **No** — dynamics models, not spacetime analogs |
| AUTOCARTO | Directed pulse-response / memory kernel | **No** — null on H1–H3 |
| QEC_MAP | Crosstalk, MI, CET error cartography on 8q patch | **No** — error correlations only |
| Nitrogenase honest | Classical PySCF + Aer VQE claim-check | **No** — chemistry claim audit |
| Root CHSH/Bell | ibm_marrakesh CHSH S≈2.70 | **No** — entanglement witness, flat spacetime |

**Honest verdict:** none of the archived counts encode a curved-spacetime Hamiltonian, Unruh thermometer, or cosmological quench. The **only** reusable asset is **noise characterization** (T1/T2/readout, patch coupling, Aer NoiseModel / calibration snapshots) for a fez-like noisy simulator and for qubit picking.

## Model (locked)
**Lattice free-fermion / XX chain with Rindler-like hoppings.**

- N ∈ {4, 6} sites (primary **N=4** for QPU).
- Hamiltonian (JW-equivalent XX):
  \[
  H(\kappa)= -\frac12\sum_{j=0}^{N-2} J_j(\kappa)\,(X_j X_{j+1}+Y_j Y_{j+1}),
  \quad
  J_j(\kappa)=\kappa\cdot\big(|j-j_h|+1\big)
  \]
  with horizon index \(j_h=(N-2)/2\) (between the two central bonds for even N).
- Half-filling ground state via exact free-fermion correlation matrix \(C_{ij}=\langle c_i^\dagger c_j\rangle\).
- Region A = left half `{0,...,N/2-1}`. Observables:
  - Entanglement entropy \(S_A=-\mathrm{Tr}\rho_A\log\rho_A\) from eigenvalues of \(C_A\).
  - Entanglement spectrum gaps → effective temperature \(T_\mathrm{eff}\) by fitting Fermi factors of the entanglement Hamiltonian (when spectrum permits).
  - Analytic lattice Unruh-like scale \(T_U=\kappa/(2\pi)\) (**analogy / unit choice**, not a continuum GR derivation).
- **Control:** uniform hopping \(J_j=J_0\) (flat), same N, same fill — expect different \(S_A,T_\mathrm{eff}\).

## Pipelines (all must be reported)
1. **Exact classical** free-fermion diagonalization (correlation matrix).
2. **Ideal Aer** circuit: Givens / matchgate preparation of the Slater GS (exact for free fermions) OR short Trotter adiabatic ramp; reconstruct \(C_A\) from Pauli measurements.
3. **Noisy Aer** with ibm_fez-like NoiseModel from backend properties when `IBM_QUANTUM_TOKEN` is available (read-only; never print token); else from saved fez calibration (`qec_map`/`qdr` snapshots) as fallback.
4. **Hardware** (only after gate + approval): same pubs on `ibm_fez`.

## Local gate (must pass before QPU)
- Ideal-Aer reconstructed \(S_A\) within **0.05 nats** of exact (or relative error <5% when \(S_A>0.2\)), for each κ in the locked list, at ≥4096 shots or statevector tomography path.
- Flat control also matches exact.
- Failure ⇒ **no submit**; report null/gate-fail.

## Hypotheses
- **H1 (reproduce known):** Exact Rindler-like chain shows \(S_A\) and \(T_\mathrm{eff}\) rising with κ roughly tracking \(T_U=\kappa/(2\pi)\) up to an O(1) lattice factor; flat control differs. Label: **known physics / analog**.
- **H2 (model/hardware discrepancy):** Ideal Aer matches exact, but noisy Aer or hardware deviate beyond shot noise in a way explained by T1/T2/readout.
- **H3 (unexplained):** Residual that is **not** accounted for by shot noise, transpilation, or the noise model — requires extraordinary evidence; default is H2.

## κ grid (locked)
`κ ∈ {0.5, 1.0, 2.0}` plus flat control `J=1.0`. Primary QPU may subset to `{1.0}` Rindler + flat if budget tight.

## QPU plan (filled after local gate; submit only with approval)
See amendment at bottom after gate. Constraints:
- ONE job, `ibm_fez`
- Explicit `default_shots` (do **not** rely on per-pub shot tuples — JOB2 overshot when those failed silently)
- Dry-check: `n_pubs * shots` and conservative seconds estimate `n_pubs * (shots/1024) * 0.50`
- Abort if estimate > 40 OR remaining − estimate < 90
- Record usage before/after

## Honesty rules
- Report nulls.
- Never claim quantum advantage.
- Never claim this tests whether Einstein is right.
- Classify every outcome as: reproduces known / model-or-hardware discrepancy / genuinely unexplained.
- Preserve scripts with SHA-256 before submit.

## Deliverables
- `PREREG.md` (this file)
- `code/rindler_free_fermion.py` — exact C, S_A, T_eff
- `code/circuits_einsteinq.py` — Givens prep + measurement pubs
- `code/run_local.py` — exact + ideal + noisy
- `code/collect_qpu.py` — gated submit
- `code/analyze_einsteinq.py` — HW vs ideal vs noisy
- `results/*.json`, `RESULTS.md`
- `audit/*.sha256.json`

---


---

## Amendment A1 — QPU plan (LOCKED after local gate PASS)
**Gate:** PASS at 2026-11-05T13:28:28.499859-05:00 (ideal Aer |dS| ≤ 0.05 on all configs; see `results/local_gate.json`).

**Scientific note locked before submit:** overall κ rescale does not change the Rindler GS (NULL). QPU therefore compares **Rindler-shaped hoppings (κ=1)** vs **flat J=1** only — the shape effect — plus noise discrepancy. Quantitative Unruh T_U=κ/2π factor is a classical lattice-unit question already measured offline (`results/unruh_thermal_fit.json`).

| Item | Value |
| --- | --- |
| Backend | `ibm_fez` |
| Qubits | prefer physical line `[44,45,46,47]` |
| Configs | rindler κ=1.0 ; flat J=1.0 |
| Pubs | 3 per config (Z, XX_0_1, YY_0_1) → **6 pubs** |
| Shots | **2048** via `sampler.options.default_shots` ONLY (no per-pub tuples) |
| Total shots | 6 × 2048 = **12288** |
| Estimate | 6 × (2048/1024) × 0.55 ≈ **6.6 s** |
| Hard cap | **40 s** |
| Remaining floor | **≥ 90 s** (start assumed 350 s) |
| Jobs | **ONE** |
| Abort | est>40 OR remaining−est<90 OR default_shots mismatch |

**Explicit non-claims:** no quantum advantage; does not test whether Einstein is right; hardware result expected to track noisy Aer (decoherence), classified as model/hardware discrepancy unless residuals survive noise.

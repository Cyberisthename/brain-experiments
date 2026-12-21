# NEGATIVE MASS LAB — Phase 1 PREREGISTRATION
**Date (America/New_York):** 2025-11-05 afternoon (box clock: Thu Nov 5 2026; report times in America/New_York)
**Status:** Phase 1 CLASSICAL ONLY. No QPU. No IBM seconds.
**Directory:** `/workspace/physics/negmass/`

## Research question
Can signed gravitational mass produce **stable bound configurations** under Newtonian dynamics, and is there a **measurable signature** that (a) follows from the equations, (b) is not already predicted by standard GR+ΛCDM, and (c) is not already excluded by existing data (Alpha-g/ALPHA 2023, lensing, Planck)?

## Established literature baseline (we do NOT rediscover these as "new")
| Claim | Source | Status we adopt |
| ----- | ------ | --------------- |
| Equal ±m pair undergoes runaway acceleration | Bondi 1957; Luttinger 1951 | **known** |
| Behaviour called "preposterous" | Bonnor 1989 | **known** |
| Momentum/energy bookkeeping can be made consistent for signed mass | Forward 1990 | **known** |
| Negative-mass "dark fluid" as DM+DE candidate | Farnes 2018 | **proposal; strongly critiqued** |
| Farnes model conflicts with halo profiles, structure formation, runaway galaxies | Socas-Navarro 2019; Manfredi et al. / Stepanian 2019; A&A 2021 NMC letter | **critique we treat as serious** |
| Negative energy density violates energy conditions; exotic for wormholes/Alcubierre | standard GR textbooks | **known** |
| Antihydrogen falls DOWN; repulsive antimatter gravity ruled out at ~1g | ALPHA / Alpha-g, Nature 2023, a≈0.75±0.13±0.16 g | **excludes antimatter = negative gravitational mass** |

## Hypotheses (stated before analysis)
**H0 (null we expect):** Mixed-sign Newtonian N-body systems are dominated by Bondi runaway pairs; no long-lived bound mixed-sign configurations exist that survive Lyapunov-stable comparison against all-positive controls at equal |m|, equal N, equal integrator budget.
**H1:** Some mixed-sign configuration class is Lyapunov-stable at rate significantly above chance and above all-positive controls under identical random-init protocol.
**H2 (signature):** There exists a measurable prediction of signed-mass gravity that is (i) derived from the equations, (ii) not already in GR+ΛCDM, (iii) not already excluded. Candidate list (pre-registered): runaway-pair acceleration spectrum; gravitational-lensing sign flip for negative-mass lenses; cosmological bulk runaway of galaxies (Socas-Navarro style). Each will be labeled derived / numerical / literature / speculation.

## Methods (locked)
1. **Derivation (analytic):** Newton with all 8 combinations of signs of inertial / passive / active gravitational mass for 2-body; then weak-equivalence case m_i = m_p = m_a = m (signed). Conservation of momentum and energy. Newtonian limit of GR with ρ < 0 fluid (Poisson ∇²Φ = 4πGρ with signed ρ). Negative-mass Schwarzschild (M < 0): horizon structure, geodesics (repulsive).
2. **N-body:** Velocity-Verlet / leapfrog symplectic integrator; soft-core Plummer ε; G=1 units. Checks every dump: ΔE/E0, total P, COM drift. N ∈ {2,4,8,16,32}. Mass mixes: (a) all +; (b) 50/50 ± equal |m|; (c) one − among +; (d) equal-and-opposite pair in + sea. Seeds: 20 per (N, mix). T_max = 200 dynamical times of mean density. **Stable** = remains bound (all pairwise separations < 5 R_init_rms for > 50 Tdyn) AND max Lyapunov estimate λ_max · Tdyn < 0.05 (finite-difference twin trajectory). Report fraction stable vs all-+ control.
3. **GR compare:** Which of WEC/NEC/SEC/DEC are violated by ρ<0; existence and nature of Schwarzschild–M<0 (naked singularity, repulsive radial geodesics).
4. **Signature hunt:** For each candidate, state prediction, existing constraint, verdict {genuinely new, already known, already excluded, speculation}.
5. **Honesty rules:** Nulls reported. No overclaim. Label every claim. Phase 2 QPU discussed only if Phase 1 finds a mathematical model worth simulating — and any QPU result is a simulation of the model, **not** evidence negative mass exists. Do not submit QPU jobs in Phase 1.

## Deliverables
- `PREREG.md` (this file, written first)
- `code/derive_signed_mass.py` — analytic checks / printed equations
- `code/nbody_signed.py` — N-body + Lyapunov
- `results/phase1_results.json` + `RESULTS.md`
- `lit_notes/BASELINE.md`
- Optional figs under `figs/`

## What would make Phase 2 meaningful
Only if Phase 1 produces a concrete finite-dimensional Hamiltonian (e.g. discretized signed-mass Poisson / few-body quantum analogue) whose classical dynamics we already understand, and we want to ask whether a quantum algorithm approximates that model with any resource advantage vs classical simulation of the **same model**. QPU seconds estimated, not spent.

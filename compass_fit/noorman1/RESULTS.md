# RESULTS: CHEMFLY-NOORMAN-1

- Prereg sha256: `d1b3a1cb1bfb39956f1089eee9f2bf8c7386a93c54be9ee085c4c4f12d3c7a70`
- Freeze: see `PREREG.freeze`. Official run wall time 34444.8 s.
- Fake run: False. One shot, no post-hoc tuning.
- Kernel (Stage A, train B–E): d=0.04, τ_on=0.15, τ_off=0.25
- Alphas: {'377': 0.46286401452641374, '378': 0.4434791665324076, '387': 0.7644540882664989, '388': 0.9254873252269954, '389': 1.0, '390': 1.0, '391': 0.5564091440379351, '392': 0.25, '393': 0.25, '394': 0.2927371985667001}

## Pass / fail per criterion

- S1 (oracle vs data, robust): PASS
  - S1 mean: PASS (mean data gs=0.15503957047545827, oracle gs=0.094873130960102, |Δ|=0.060)
  - S1 median: PASS (median |Δ|=0.065)
  - S1 majority: PASS (5/5 flies within 0.15)
- S2 (shuffled ω): PASS
- S3 (stationary): PASS
- S4 (negated ω): PASS
- Metric valid: PASS
- P1 (Δgs, E−B vs three controls): FAIL
- P2 (Δdrift, E−B vs three controls): FAIL
- P3 (ΔR, E−B vs three controls): FAIL
- OVERALL CHEMFLY SUCCESS (P1 ∧ P2 ∧ P3): FAIL

Per-control beat flags (median Δerr > 0 and Δerr ≥ 0 on ≥ 4 eligible held-out flies):
- P1: OLD_LABELS=beat (median Δerr=0.0025, n=5); PARAM_NUISANCE=beat (median Δerr=0.0042, n=5); SCRAMBLED_RECEPTORS=not-beat (median Δerr=0.0127, n=5)
- P2: OLD_LABELS=beat (median Δerr=0.0034, n=5); PARAM_NUISANCE=not-beat (median Δerr=0.0035, n=5); SCRAMBLED_RECEPTORS=not-beat (median Δerr=0.0011, n=5)
- P3: OLD_LABELS=not-beat (median Δerr=-0.0077, n=5); PARAM_NUISANCE=not-beat (median Δerr=-0.0094, n=5); SCRAMBLED_RECEPTORS=beat (median Δerr=0.0062, n=5)

## Plain summary

The perfect-integrator metric was valid on held-out flies under the pre-registered robust S1 rule (5/5 flies within 0.15; median |Δ|=0.065). CHEMFLY vs OLD_LABELS, PARAM_NUISANCE and SCRAMBLED_RECEPTORS: gain change (P1) FAIL; still-drift change (P2) FAIL; bump-amplitude change (P3) FAIL. Overall success (all three change tests) was not claimed. These numbers are from the single frozen run.

No post-hoc retuning was performed. Seeded-control and ablation tables are in `out/`.

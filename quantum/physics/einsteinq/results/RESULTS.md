# EINSTEIN-Q — RESULTS

**Analyzed:** 2026-11-05T13:39:30.281430-05:00 America/New_York
**QPU job:** `dbmcnfm74qds73ds2oe0`
**QPU used / remaining:** 5 s used / 345 s remaining
**Cap / overrun:** hard cap 40 s; cap_overrun=False

## Honesty banner
- Tests a **computational prediction of a lattice model**, not whether Einstein/GR is correct.
- **No quantum advantage claimed.**
- Archived ibm_fez data (QDR/EUREKA/AUTOCARTO/QEC_MAP/nitrogenase) do **not** constrain curved-spacetime analogs beyond noise characterization.

## Key numbers

| Config | S_A exact | Ideal Aer | Noisy Aer | Hardware |
| --- | ---: | ---: | ---: | ---: |
| rindler κ=0.5 | 0.1552 | 0.1431 | 0.8390 | — |
| rindler κ=1.0 | 0.1552 | 0.1434 | 0.8130 | 0.5024 |
| rindler κ=2.0 | 0.1552 | 0.1573 | 0.8493 | — |
| flat J=1 | 0.4133 | 0.3936 | 0.9110 | 0.6827 |

## Nulls and classifications

1. **κ-sweep on Rindler GS S_A is a NULL** (scale invariance). All κ give S_A≈0.1552.
2. **Rindler-shaped vs flat hoppings differ** (0.155 vs 0.413) — known free-fermion fact / analog.
3. **Flat vacuum looks thermal w.r.t. Rindler H** at best_T≈0.60·κ; Unruh T_U=κ/2π is ~3.8× smaller — lattice unit/model discrepancy, not unexplained new physics.
4. **Noisy Aer / hardware** inflate entanglement toward mixed — model/hardware discrepancy from decoherence.
5. **Genuinely unexplained:** none claimed.

## Local gate
- Passed: **True**
- Ideal shots: 8192

## Paths
- `/workspace/physics/einsteinq/PREREG.md`
- `/workspace/physics/einsteinq/results/local_results.json`
- `/workspace/physics/einsteinq/results/unruh_thermal_fit.json`
- `/workspace/physics/einsteinq/results/analysis.json`
- `/workspace/physics/einsteinq/data/counts_hw.json`
- `/workspace/physics/einsteinq/audit/pre_submit_hashes.json`

## Shots audit (hardware)

| Tag | Requested | Got |
| --- | ---: | ---: |
| rindler_k1.0__Z | 2048 | 2048 |
| rindler_k1.0__XX_0_1 | 2048 | 2048 |
| rindler_k1.0__YY_0_1 | 2048 | 2048 |
| flat_J1.0__Z | 2048 | 2048 |
| flat_J1.0__XX_0_1 | 2048 | 2048 |
| flat_J1.0__YY_0_1 | 2048 | 2048 |

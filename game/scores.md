# EMPN v2b scores (published) and this demo

Official numbers are from `regions/empn/RESULTS_empn_v2b.md`
(8 seeds, τ = 0.85). This video is seed 0 only — not a new comparison.

## Published success (mean ± sd, 8 seeds)

| Agent | success | what it is |
|---|---:|---|
| **RANDMOD** | **0.700 ± 0.174** | same-size random module (best overall) |
| **EMPN+SCNC+ALL3+TR** | **0.637 ± 0.170** | best EMPN / “super fly” organ stack |
| EMPN+SCNC+ALL3RAND+TR | 0.579 ± 0.259 | organ-matched random wiring + TR |
| FLY | 0.562 ± 0.237 | fly circuit, no extra organs |
| FLY+TR | 0.592 ± 0.163 | fly + eligibility traces |
| EMPN | 0.556 ± 0.231 | EMPN without SCNC/organs/TR |

No organ or +TR contrast survived Bonferroni. CFS was a no-op under
the v2b assist-only rule. RANDMOD remains the strongest arm.

## This recording (seed 0, sanity check only)

Trained with `run_fixed(..., seed=0, tau=0.85)` exactly as in v2b.
These are one seed, not a new official table (published sd is 0.15–0.27).

| Agent | seed-0 success (60 eval eps) | steps-to-food | threat-hit when loom | ‖Wq‖ |
|---|---:|---:|---:|---:|
| EMPN+SCNC+ALL3+TR | 0.867 | 16.5 | 0.148 | 1.29 |
| RANDMOD | 0.883 | 17.0 | 0.148 | 1.32 |

Recorded video episodes 400–403 (first 4 eval):
- 400 (odour, loom, door shut): SUPER FLY hits the threat; RANDMOD reaches food.
- 401 (odour, no loom): both take the short corridor and get food in 9 steps.
- 402 (odour, loom): both take the safe right-hand gap and get food.
- 403 (no odour, no loom): both get food (SUPER FLY via the short corridor, RANDMOD via the safe gap).

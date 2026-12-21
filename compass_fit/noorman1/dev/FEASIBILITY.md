# CHEMFLY-NOORMAN-1 train-only feasibility

Checked **before** any held-out fly (IDs 390, 391, 392, 393, 394) was opened for metrics or design. Official Stage A will refit the same kernel family on the same train evaluation frames after the freeze. This note is the pre-freeze record.

## Split (IDs only)

Fixed rule, decided from the author fly IDs and not from any bump or behavior metric: **train = the five lowest IDs (377, 378, 387, 388, 389)**; **held-out = the five highest (390–394)**. Held-out `.npz` files were not opened for values.

## Locked choices (all from train)

- **Polarity.** On every train trial, `gain_slope` of `ω_bump` vs `+rotate` was negative (median −0.233, median corr −0.342) and vs `−rotate` was the exact opposite. Locked: `ω_fly := −deg2rad(rotate_deg_s)`. This matches the authors’ `Bump_AV = −d(BumpHD)/dt` convention relative to `FlyRotate_w2p`.
- **Decoder.** Authors’ `bump_phase_rad` and `bump_R` (not a re-decode of `roi_dfof`).
- **`delay_s`.** STATE-2 / v1 rule: lag the continuous series; apply the turning mask at lagged times.
- **Calibration window.** Entire trial A after `TRIM_S = 3` s. First 2 min and first 5 min of A were tried on train and **failed** the robust S1 rule, because early-A gain is systematically lower than later trials (see below). Those windows were rejected before the freeze.
- **Evaluation.** Trials B–E after trim. Trial A is excluded from S1 and from the primary change scores.
- **Early vs late.** Early = trial B, late = trial E (duration-matched ~20 min).
- **Per-fly scale.** `α_fly = clip(gs_data / gs_oracle, 0.25, 2.0)` on trial A, unscaled drive, frozen kernel. Fallback `α = 1` if `|gs_oracle| < 0.2`, `gs` non-finite, or fewer than 30 turning frames. Applied identically to the oracle and every model arm. `gain_slope` still regresses on unscaled `ω_fly`.
- **Kernel family.** Same v8 grid and loss (gs scale 0.10, delay scale 0.05); ties to smaller `(d, τ_on, τ_off)`. Fit on train B–E (mean of per-fly trial means). Pre-freeze fit landed at `(0.04, 0.15, 0.25)`. Official Stage A refits; this value is not frozen.
- **Robust S1 (stated before freeze).** Mean `|oracle − data| ≤ 0.15` and mean `corr_w > 0`; **and** median `|oracle − data| ≤ 0.15`; **and** `|oracle − data| ≤ 0.15` with `corr_w > 0` on **at least 4 of 5** flies. One odd fly cannot fail the criterion by itself.
- **S2–S4.** Same numeric gates as STATE-2 (`|shuffled mean| < 0.2` and every seed `< 0.5 · oracle gs`; stationary `|gs| < 0.2`; negated `gs < 0`), after each fly’s α, not refit on the null drives.

## Rejected calibration windows (train)

| window | kernel | mean |Δgs| | median |Δgs| | flies within 0.15 | S1 |
|---|---|---|---|---|---|
| first 2 min of A (eval = rest of A + B–E) | full | 0.134 | 0.138 | 3/5 | FAIL (majority) |
| first 5 min of A | full | 0.139 | 0.124 | 3/5 | FAIL (majority) |
| all of trial A (eval = B–E) | pure delay | 0.117 | 0.124 | 3/5 | FAIL (majority) |
| **all of trial A (eval = B–E)** | **full family** | **0.107** | **0.078** | **4/5** | **PASS** |

The 2- and 5-minute windows pulled α down (several flies clipped at 0.25) because early-A data `gain_slope` is much smaller than later trials. That is a train fact, not a held-out peek.

## Locked design, train numbers

Pre-freeze kernel `(d, τ_on, τ_off) = (0.04, 0.15, 0.25)`, loss 0.287, unscaled oracle mean B–E gs 0.178 vs data 0.222, delay 0.260 vs 0.245 s.

Trial-A α (`|gs_oracle| < 0.2` fallback, STATE-2 rule): 377: 0.463, 378: 0.443, 387: 0.764, 388: 0.925, 389: 1.000 (oracle cal gs 0.175, fallback).

After α, B–E mean `gain_slope`:

| fly | data | oracle | Δ | corr | within 0.15 |
|---|---|---|---|---|---|
| 377 | 0.310 | 0.109 | −0.201 | 0.441 | no (the odd train fly) |
| 378 | 0.226 | 0.100 | −0.126 | 0.478 | yes |
| 387 | 0.225 | 0.147 | −0.078 | 0.348 | yes |
| 388 | 0.237 | 0.186 | −0.051 | 0.434 | yes |
| 389 | 0.113 | 0.035 | −0.078 | 0.084 | yes |

- S1 mean: data 0.222, oracle 0.115, |Δ| = 0.107, mean corr > 0 — PASS
- S1 median |Δ| = 0.078 — PASS
- S1 majority 4/5 — PASS
- S2 shuffled mean gs = 0.0028 (all eight seeds ~0.001–0.004) — PASS
- S3 zero gs = 0 — PASS
- S4 negated gs = −0.115 — PASS

**Train feasibility: PASS (S1 robust rule ∧ S2 ∧ S3 ∧ S4).**

## Train B vs E (descriptive; not a selection key)

Using full trials B and E after trim (independent of the 2-min leftover-A table):

| fly | Δgs (E−B) | ΔR (E−B) | Δdrift (E−B) |
|---|---|---|---|
| 377 | −0.100 | +0.039 | −0.070 |
| 378 | −0.077 | +0.024 | +0.009 |
| 387 | −0.270 | −0.053 | +0.076 |
| 388 | −0.125 | −0.013 | −0.001 |
| 389 | +0.101 | −0.114 | +0.077 |

Gain declines on 4 of 5 train flies; bump-R and still-drift do not share a single sign. The official tests ask whether CHEMFLY matches the *observed* per-fly changes, not whether every fly fatigues.

## Other locked simulation details (train-motivated, not peek-based)

- All trials are dark; `stripe is None`, no visual drive.
- Simulate A–E as one concatenated series, with actual inter-trial gaps (train gaps ~17–171 s) at `ω = 0` and `speed = 0`, so DA/OA/glia can decay in the gap. Metrics are sliced back per trial.
- Glia speed proxy is `|forward| / speed_ref`, with `speed_ref = mean |forward|` on all train post-trim frames (official value is computed after the freeze on train only). Train mean was ~0.51, median ~0.01 (skewed walking).
- Initial heading is data bump phase at the first frame of trial A.

## Runtime

A full official CHEMFLY + control grid on 5 train + 5 held-out flies (5 × 20 min plus gaps, 8 `(c, pol)` on train, 5 workers) is estimated well above one hour wall (~2–4 h). Feasibility used the cheap oracle only and was run on this box. The official scoring is packaged for Kaggle after the freeze, not run here.

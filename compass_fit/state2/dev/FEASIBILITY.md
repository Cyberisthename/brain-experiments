# Pre-freeze feasibility (TRAIN flies 1, 2, 3 only)

Run 17 November 2026, America/New_York, before any STATE-2 model was run on held-out flies 5 and 6, and before the prereg was frozen. This script never opened those NPZ files. Outputs sit beside this file.

## Disclosure: STATE-1 already exposed held-out summaries

STATE-1’s official run (after its own freeze) printed held-out zero-contrast mean gain_slope 0.489 (fly 5: 0.497, fly 6: 0.482), S1 failure, and the other held-out summaries in `../state1/RESULTS.md`. STATE-2 does not reopen those trials or files for any design choice. The two design changes below are motivated by (i) the train-only delay bug and train identification of the kernel, and (ii) the STATE-1 lesson that absolute gain did not transfer across flies — not by a new look at flies 5 and 6.

## delay_s

STATE-1 lagged the already-masked turning frames, which destroyed time and made train delay_s identically 0. The estimator now lags the continuous series and applies the turning mask at the lagged times (the locked v1/v8 rule).

On train cued trials, delay is identifiable (per-fly 0.10, 0.20, 0.10 s on all cued frames; 0.10, 0.20, 0.30 s on the first cued trial). On zero-contrast trials the estimate still collapses to 0, because dark tracking is weak (corr 0.21–0.35). The measurement kernel is therefore fit on **cued** train frames, not on dark ones.

## Per-fly scale α, and why not a 60 s dark/early slice

A single 60 s window at the start of the first trial fails on train fly 3: that fly’s first trial is zero-contrast, the first 60 s have gs 0.304, and the remaining zero-contrast evaluation has gs 0.804, so an early-dark α does not generalize. The first 60 s of fly 3’s first *cued* trial is also unrepresentative (gs 0.272).

The locked rule, chosen on train only: **α_fly is fit on the entire first cued trial (contrast ≥ 2), after trim and alignment exclusion.** α = clip(gs_data / gs_oracle, 0.25, 2.0). The same α is then applied as a drive scale (ω_drive = α ω_fly) to the oracle and to every model arm. Gain_slope is still a regression of ω_bump on the *unscaled* ω_fly, so α is a fly-level nuisance, not a change in the metric’s x-axis. The first cued trial is excluded from P2; it is never a zero-contrast trial, so it does not overlap P1.

## Stage A kernel (train, all cued frames)

Same v8 grid and loss. Best: **pure delay d = 0.12 s, no filter**, loss 0.543. Train cued data mean gs 0.742, delay 0.133 s; oracle gs 0.774, delay 0.100 s; |Δgs| = 0.031 ≤ 0.15.

## α on the first cued trial, then S1–S4 on all train zero-contrast

| fly | first cued | data gs | oracle gs | α |
|---|---|---:|---:|---:|
| 1 | trial 0, contrast 2 | 0.661 | 0.784 | 0.843 |
| 2 | trial 0, contrast 3 | 0.760 | 0.775 | 0.981 |
| 3 | trial 1, contrast 2 | 0.560 | 0.747 | 0.749 |

Zero-contrast after that α (not refit):

| fly | data gs | oracle gs | Δ | corr_oracle | per-fly S1 |
|---|---:|---:|---:|---:|---|
| 1 | 0.655 | 0.699 | +0.045 | 0.876 | pass |
| 2 | 0.771 | 0.773 | +0.002 | 0.845 | pass |
| 3 | 0.677 | 0.577 | −0.100 | 0.848 | pass |

- **S1** (mean |Δ| = 0.018 ≤ 0.15, corr 0.857 > 0, and every train fly within 0.15): **PASS**
- **S2** shuffled (8 seeds, mean gs 0.010, all ≪ 0.5 · oracle): **PASS**
- **S3** stationary (gs 0): **PASS**
- **S4** negated (gs −0.683): **PASS**

Feasibility **passes**. Official Stage A in the frozen run refits the same grid on the same train cued frames and records the choice; α for held-out flies is computed only after the freeze, from each fly’s first cued trial, with no other held-out peek for design.

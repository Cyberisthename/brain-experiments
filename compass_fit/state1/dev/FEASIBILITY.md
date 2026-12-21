# Pre-freeze feasibility (TRAIN flies 1, 2, 3 only)

Run 17 November 2026, America/New_York, before any held-out fly was used for a metric or a modelling choice. Outputs: `feasibility_train_trials.csv`, `feasibility_train_oracle.csv`, `feasibility_train_kernels.csv`.

## What is in the NPZ files
The DANDI:000289 contrast sessions contain EPG ΔF/F along the PB midline and one behaviour channel, `Position/SpatialSeries`, whose reference frame is “0 means the visual cue is right in front of the fly.” There is no separate FicTrac / ball heading. NWB inspection of these five sessions found no other behaviour keys.

## Sign of the cue (train only)
On all three train flies, the bump tracks **minus** the stored cue, not plus. At high contrast, offset-invariant R_off vs −cue has median 0.903; vs +cue it is 0.423. Velocity gain_slope vs −ω_cue is positive on every train trial (median 0.76 at high contrast, 0.68 at zero contrast). Polarity is therefore frozen as ω_fly := −d(cue)/dt, and tethering is scored against −cue.

This sign is what closed-loop world-fixed-bar geometry predicts: fly-centric cue ≈ const − heading.

## Cue tethering vs contrast (train)
Median R_off(bump, −cue): contrast 1 (zero) 0.221; contrast 2 (low) 0.787; contrast 3 (high) 0.903. The reliability effect is large on the data. PB half-alignment resultants were 0.854, 0.983, 0.975.

## Early vs late zero-contrast (train)
Each train fly has two ~200 s zero-contrast trials. Changes in R, |ω_bump| and gain_slope are small and not consistent across flies. This split is still preregistered, but it may have little signal.

## Perfect-integrator feasibility
Drive = ω_fly as above. Data mean gain_slope on the six train zero-contrast trials: 0.702, corr 0.334. Pure-delay kernels, no filter, |oracle − data| gain_slope:

| delay s | oracle gs | |Δ| |
|---|---|---|
| 0.00 | 1.000 | 0.298 |
| 0.08 | 0.865 | 0.163 |
| **0.16** | **0.729** | **0.027** |
| 0.20 | 0.660 | 0.041 |

The 0.16 s pure delay is within the 0.15 tolerance (and corr > 0). The official Stage A refits the full v8 kernel family on train zero-contrast and may pick this or a neighbour. Feasibility **passes**.

## Runtime
CHEMFLY, this CPU: ~20 s for one 20-min session (one config); ~10–30 min wall expected for the official run with 5 workers. Under the 1 h cap, so it will be run on the box, not packaged for Kaggle.

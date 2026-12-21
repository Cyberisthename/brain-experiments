# RESULTS: CHEMFLY-STATE-2

Official run of the frozen prereg. One shot, no post-hoc tuning, no second run.

- **Prereg sha256:** `207d2e73f44f5cc456d5b1f7657a7584a67cd9bee1db9d68e98d97789fcbf1e1`
- **Frozen at:** 2026-11-17 10:17:19 EST (America/New_York)
- **Code hashes** (from `PREREG.freeze`; re-checked after the run, unchanged):
  - `run_state2.py` `99609e6aa8e7c0ef89b1b6e79466ce2dd4b04c6c34c2b098c0525688463e11ab`
  - `chemfly_model.py` `f403af5b1f63efe26c031e5e39304feddc9a532e779611ee461f5b3f9684e819`
  - `build_network.py` `6d9df1cf41567514fa01b4079a3ae7ffb88810d5bba4a41427baca1bb367b641`
  - `data/chemfly_net_v783.npz` `cb5056bbed5fe32664773b405c5f6c5e5756c25f88322d207d155cb641406cd2`
- **Run:** 2026-11-17 10:17:23–10:32:21 EST (America/New_York). Wall time 898.5 s (~15.0 min) on this box, nice 19, 5 workers. Not packaged for Kaggle.
- **Pre-freeze:** train-only feasibility in `dev/FEASIBILITY.md` passed (S1 on every train fly, S2–S4). A train-only smoke test of load, α, calibration and one session eval completed without a crash and without opening flies 5/6. No code change after the freeze.

## Verdict

**P1 FAIL. P2 FAIL. Metric-valid FAIL (S1 fails the every-fly clause; S1 mean and S2–S4 pass).**

CHEMFLY does not succeed on either preregistered endpoint.

## Stage A and α

Kernel, fit on all train cued frames: **pure delay d = 0.12 s, no filter**, loss 0.543 (same as the pre-freeze feasibility fit). Train cued data mean gs 0.742, delay 0.133 s; unscaled oracle gs 0.774, delay 0.100 s.

Per-fly drive scale, fit on the first cued trial only:

| fly | split | first cued | data gs | oracle gs | α |
|---|---|---|---:|---:|---:|
| 1 | train | trial 0, contrast 2, 805 turns | 0.661 | 0.784 | 0.843 |
| 2 | train | trial 0, contrast 3, 468 turns | 0.760 | 0.775 | 0.981 |
| 3 | train | trial 1, contrast 2, 856 turns | 0.560 | 0.747 | 0.749 |
| 5 | held-out | trial 0, contrast 3, **92 turns** | **−0.299** | 0.609 | **0.250 (clipped)** |
| 6 | held-out | trial 0, contrast 2, 451 turns | 0.550 | 0.777 | 0.708 |

Fly 5’s calibration trial has negative gain, almost no tracking (corr −0.02) and only 92 turning frames. Raw α would be negative; the preregistered clip [0.25, 2.0] sent it to the floor. That scale is then applied to the whole session. This is a real limitation of the locked “first cued trial” rule, not a reason to change it after the fact.

Train selection (after α, on all zero-contrast frames): CHEMFLY c = 0.5, pol = +1, syn_ok, train gs 0.686 vs data 0.701 and oracle 0.683.

## Sanity on held-out zero-contrast (after each fly’s α)

| fly | data gs | oracle gs | Δ | corr_oracle | per-fly S1 |
|---|---:|---:|---:|---:|---|
| 5 | 0.547 | 0.179 | −0.368 | 0.818 | **FAIL** |
| 6 | 0.481 | 0.565 | +0.083 | 0.855 | PASS |
| mean | 0.514 | 0.372 | −0.142 | 0.837 | mean |Δ| ≤ 0.15: PASS |

| check | result |
|---|---|
| S1 mean | **PASS** (|Δ| = 0.142, corr 0.837) |
| S1 every fly | **FAIL** (fly 5) |
| S1 | **FAIL** |
| S2 shuffled (mean gs 0.004, all seeds small) | **PASS** |
| S3 stationary (gs 0) | **PASS** |
| S4 negated (gs −0.372) | **PASS** |
| metric valid | **FAIL** |

Fly 6 is inside the 0.15 window. Fly 5 is not: the clipped α = 0.25 makes the integrator too slow relative to the later zero-contrast data (gs 0.547, pulled up by a late trial at 0.856). S2–S4 still behave as required. Train S1 remains a pass on every fly, as in the pre-freeze check.

## P1 — zero-contrast integrator (primary)

CHEMFLY held-out mean gs 0.346, corr 0.810. The window is [0.85, 1.15] × oracle mean = [0.316, 0.428]. CHEMFLY is inside it, so **P1 window PASS**. **P1 gate = FAIL** because the metric is not valid.

Per-fly pooled zero-contrast gain_slope:

| | fly 5 gs | fly 6 gs | \|err\| 5 | \|err\| 6 | mean \|err\| |
|---|---:|---:|---:|---:|---:|
| data | 0.547 | 0.481 | — | — | — |
| CHEMFLY | 0.162 | 0.529 | 0.385 | 0.048 | 0.217 |
| OLD_LABELS | 0.147 | 0.505 | 0.400 | 0.023 | 0.212 |
| PARAM_NUISANCE | 0.161 | 0.502 | 0.386 | 0.021 | 0.203 |
| SCRAMBLED_RECEPTORS | 0.302 | 0.532 | 0.245 | 0.051 | 0.148 |

Required both-flies beats (Δerr = |err_ctrl| − |err_CHEMFLY|):

| control | Δerr fly 5 | Δerr fly 6 | mean Δerr | beats? |
|---|---:|---:|---:|---|
| OLD_LABELS | +0.015 | −0.025 | −0.005 | **FAIL** |
| PARAM_NUISANCE | +0.001 | −0.027 | −0.013 | **FAIL** |
| SCRAMBLED_RECEPTORS | −0.140 | +0.002 | −0.069 | **FAIL** |

On fly 6, after a well-behaved α, CHEMFLY is close to the data (err 0.048) but the two chemistry-off controls are slightly closer. On fly 5 every rate model is far below the data because they share the clipped α. **P1 SUCCESS: FAIL** (gate already failed; the required beats also fail).

Descriptive, not used for success: among ablations, only KO_mAChRB and KO_GLIA have Δerr ≥ 0 on both flies (CHEMFLY closer than those two knockouts). No required control is beaten.

### Early vs late zero-contrast (descriptive)

| | fly 5 early | fly 5 late | Δ | fly 6 early | fly 6 late | Δ |
|---|---:|---:|---:|---:|---:|---:|
| data | 0.137 | 0.856 | +0.719 | 0.477 | 0.488 | +0.011 |
| CHEMFLY | 0.161 | 0.162 | +0.001 | 0.518 | 0.547 | +0.029 |

Fly 6 is flat in the data and nearly flat in the model. Fly 5’s late jump is not reproduced; under α = 0.25 the model barely moves.

## P2 — high-contrast tethering (calibration trial excluded)

Both held-out flies remain eligible (fly 5 keeps its second high-contrast trial; fly 6 keeps both). Data mean trial R_off on those trials: fly 5 0.783, fly 6 0.853, mean 0.818 (zero-contrast trial-mean R_off 0.163). The contrast effect is still present in the data.

| | fly 5 R_off,high | fly 6 R_off,high | \|err\| 5 | \|err\| 6 | mean \|err\| |
|---|---:|---:|---:|---:|---:|
| data | 0.783 | 0.853 | — | — | — |
| CHEMFLY | 0.463 | 0.247 | 0.320 | 0.605 | 0.463 |
| NO_VISUAL | 0.454 | 0.249 | 0.329 | 0.604 | 0.467 |
| OLD_LABELS | 0.365 | 0.416 | 0.418 | 0.437 | 0.427 |
| PARAM_NUISANCE | 0.134 | 0.416 | 0.650 | 0.437 | 0.543 |

| control | Δerr fly 5 | Δerr fly 6 | mean Δerr | beats? |
|---|---:|---:|---:|---|
| NO_VISUAL | +0.009 | −0.001 | +0.004 | **FAIL** (not ≥ 0 on both) |
| OLD_LABELS | +0.098 | −0.169 | −0.035 | **FAIL** |
| PARAM_NUISANCE | +0.330 | −0.169 | +0.081 | **FAIL** |

CHEMFLY’s high-contrast tethering is essentially the same as NO_VISUAL on both flies, and far below the data, especially on fly 6. **P2 SUCCESS: FAIL.**

## What this does and does not show

The delay estimator and the train-side procedure work: the 0.12 s kernel matches train cued delay and gain, first-cued α generalizes to every train fly’s dark trials, and S2–S4 stay clean on held-out data.

The per-fly scale does not rescue the official test, because fly 5’s first cued trial is not a usable gain calibrator (negative gs, 92 turns). The locked clip then under-drives that whole session, S1 fails the every-fly rule, and the P1 gate never opens. Fly 6, where the same rule produces a sensible α, is close to the data on dark gain, but CHEMFLY still does not beat the three required controls on both flies, and it does not out-tether a no-visual model. Those are the official results. No threshold, window, α rule, or arm was changed after seeing them.

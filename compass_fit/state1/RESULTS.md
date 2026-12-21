# RESULTS: CHEMFLY-STATE-1

Official run of the frozen prereg. One shot, no post-hoc tuning, no second run.

- **Prereg sha256:** `cbffde320eec303685cc5548e8d8c53310bffd6eafe1a560fd01de87e5dc926a`
- **Frozen at:** 2026-11-17 09:55:50 EST (America/New_York)
- **Code hashes** (from `PREREG.freeze`; re-checked after the run, unchanged):
  - `run_state1.py` `a12c73ab525365232baf072d3076ead6108720a38b14c5b68144bc1410be0ca3`
  - `chemfly_model.py` `f403af5b1f63efe26c031e5e39304feddc9a532e779611ee461f5b3f9684e819`
  - `build_network.py` `6d9df1cf41567514fa01b4079a3ae7ffb88810d5bba4a41427baca1bb367b641`
  - `data/chemfly_net_v783.npz` `cb5056bbed5fe32664773b405c5f6c5e5756c25f88322d207d155cb641406cd2`
- **Run:** 2026-11-17 09:56:00–10:09:33 EST (America/New_York). Wall time 812.8 s (~13.5 min) on this box, nice 19, 5 workers. Under the wall-time budget; not packaged for Kaggle. CPU time is roughly 1–1.5 h.
- **Pre-freeze:** train-only perfect-integrator feasibility in `dev/FEASIBILITY.md` (passed at 0.16 s pure delay). A train-only crash test (`COMPASS_STATE1_FAKE=1`, flies 1/2 train and fly 3 as a dummy test; flies 5/6 never opened) completed without a crash. No code change after that test or after this official run.
- **Note on `out/summary.json`:** the `prereg_sha` field was overwritten by a later variable named `h` (`high_roff`). The freeze file and the hash printed above are the source of truth. This is a logging defect only.

## Verdict

**P1 FAIL. P2 FAIL. Metric-valid FAIL (S1 fails; S2–S4 pass).**

CHEMFLY does not succeed on either preregistered endpoint.

## Stage A (train flies 1, 2, 3 only)

Data, zero-contrast, mean of per-fly trial means:

| | gain_slope | corr_w | delay_s | R_off |
|---|---:|---:|---:|---:|
| train | 0.702 | 0.334 | 0.000 | 0.251 |
| held-out (reported here only after the freeze) | 0.489 | 0.301 | 0.050 | 0.163 |

Fitted kernel: **pure delay d = 0.08 s, no rise/decay filter** (loss 3.11). Train oracle gain_slope 0.865, corr_w 0.913, |gs − data| = 0.163.

The pre-freeze feasibility check, which scored gain_slope only, had already shown that a 0.16 s pure delay reaches train data (oracle gs 0.729, |Δ| = 0.027, corr 0.813) and that 0.08 s misses the 0.15 window (|Δ| = 0.163). Official Stage A still picked 0.08 s because the delay term in the v8 loss is large and the data `delay_s` here was estimated as 0.

**Implementation defect (disclosed, not fixed, not re-run).** `delay_s` was computed by first restricting to turning frames and then lagging that irregular subset, which destroys time. Locked v1/v8 lag the continuous series and then apply the turning mask at the lagged times. Under the broken estimator, almost every train zero-contrast trial has delay_s = 0, so the loss prefers short delays. This is a methodological error in the frozen code. The official result is the 0.08 s kernel above. No corrected kernel was applied to held-out flies.

Train speed_ref = da_const = 0.649 rad/s (mean |ω_fly| on train frames).

Chosen (c, pol) on train, after synthetic screen then error to the train oracle:

| arm | c | pol | syn_ok | train gs | train corr |
|---|---:|---:|---|---:|---:|
| CHEMFLY | 0.5 | +1 | yes | 0.836 | 0.900 |
| OLD_LABELS | 1.0 | +1 | yes | 0.768 | 0.909 |
| PARAM_NUISANCE | 1.0 | +1 | yes (4 seeds) | 0.761 | 0.909 |
| SCRAMBLED_RECEPTORS | 0.25 | +1 | no (4 seeds) | 0.820 | 0.883 |

c = 1 and c = 2 often failed the ω = 4 rad/s synthetic check; the preregistered rule prefers syn_ok configs, so CHEMFLY selected c = 0.5. SCRAMBLED_RECEPTORS had no syn_ok cell and fell back to the next keys.

## Sanity on held-out zero-contrast

| check | rule | value | result |
|---|---|---|---|
| S1 | \|oracle gs − data gs\| ≤ 0.15 and corr_w > 0 | oracle 0.828 vs data 0.489 (Δ = 0.339); corr 0.893 | **FAIL** |
| S2 | 8 shuffled ω: \|mean gs\| < 0.2 and every seed < 0.5 · oracle gs | mean ≈ 0.009; all seeds in about −0.013 to 0.023 | **PASS** |
| S3 | stationary ω = 0, \|gs\| < 0.2 | gs = 0 | **PASS** |
| S4 | negated ω, gs < 0 | gs = −0.828 | **PASS** |
| metric valid | S1 ∧ S2 ∧ S3 ∧ S4 | | **FAIL** |

Held-out data gain is lower on both flies (fly 5: 0.497, fly 6: 0.482) than on the train flies (0.702). The train-fitted 0.08 s integrator sits at 0.828 and cannot reach the held-out values, so S1 fails. Shuffled / zero / negated controls still behave as required.

## P1 — zero-contrast integrator (primary)

CHEMFLY held-out mean gs 0.736, corr 0.871. The preregistered window is [0.85, 1.15] × oracle held-out gs = [0.704, 0.952]. CHEMFLY is inside the window and corr_w > 0, so **P1 window PASS**. **P1 gate = metric-valid ∧ window = FAIL.**

Per-fly zero-contrast gain_slope and |error| vs data:

| | fly 5 gs | fly 6 gs | \|err\| 5 | \|err\| 6 | mean \|err\| |
|---|---:|---:|---:|---:|---:|
| data | 0.497 | 0.482 | — | — | — |
| CHEMFLY | 0.752 | 0.719 | 0.256 | 0.237 | 0.246 |
| OLD_LABELS | 0.714 | 0.735 | 0.217 | 0.253 | 0.235 |
| PARAM_NUISANCE | 0.711 | 0.725 | 0.214 | 0.242 | 0.228 |
| SCRAMBLED_RECEPTORS | 0.786 | 0.644 | 0.289 | 0.162 | 0.225 |

Required both-flies beats (mean Δerr > 0 and Δerr ≥ 0 on both flies), Δerr = |err_ctrl| − |err_CHEMFLY|:

| control | Δerr fly 5 | Δerr fly 6 | mean Δerr | beats? |
|---|---:|---:|---:|---|
| OLD_LABELS | −0.038 | +0.016 | −0.011 | **FAIL** |
| PARAM_NUISANCE | −0.041 | +0.006 | −0.018 | **FAIL** |
| SCRAMBLED_RECEPTORS | +0.034 | −0.075 | −0.021 | **FAIL** |

CHEMFLY does not beat any of the three required controls. **P1 SUCCESS: FAIL** (gate already failed; the required beats also fail).

Descriptive, not used for success: KO_mAChRB held-out gs 0.514 (fly 5: 0.522, fly 6: 0.507) is much closer to the data (~0.49) than CHEMFLY or the other arms (mean |err| 0.025 vs 0.246). KO_DA 0.692, KO_OA 0.756, KO_GLIA 0.733, NO_VISUAL 0.738, CONSTANT_MOD 0.744, TIME_SHUFFLED_MOD 0.716. Among listed ablations, only NO_VISUAL and KO_OA have mean Δerr > 0 and Δerr ≥ 0 on both flies, and those margins are small; they are not required for P1 and do not change the fail.

### Early vs late zero-contrast (planned descriptive split, not in the success rule)

| | fly 5 early | fly 5 late | Δ | fly 6 early | fly 6 late | Δ |
|---|---:|---:|---:|---:|---:|---:|
| data | 0.137 | 0.856 | +0.719 | 0.477 | 0.488 | +0.011 |
| CHEMFLY | 0.732 | 0.772 | +0.040 | 0.699 | 0.740 | +0.041 |

Fly 6 is flat, similar to the mixed/small train split. Fly 5’s data jumps from a weak early trial (gs 0.137, corr 0.009, very large |ω_bump|) to a late trial at 0.856. CHEMFLY’s slow states produce only a ~0.04 rise on both flies and do not reproduce fly 5’s late jump. Fly 5 is also an awkward recording in other trials (first high-contrast trial: 92 turning frames, gs −0.299, |ω_bump| ≫ |ω_fly|). That is reported, not cleaned after the fact.

## P2 — high-contrast tethering

Held-out mean R_off(bump, −cue): zero-contrast 0.163, high-contrast 0.732 (fly 5: 0.611, fly 6: 0.852). The contrast effect is present in the data, more clearly on fly 6.

| | fly 5 R_off,high | fly 6 R_off,high | \|err\| 5 | \|err\| 6 | mean \|err\| |
|---|---:|---:|---:|---:|---:|
| data | 0.611 | 0.852 | — | — | — |
| CHEMFLY | 0.505 | 0.584 | 0.106 | 0.269 | 0.188 |
| NO_VISUAL | 0.514 | 0.552 | 0.098 | 0.300 | 0.199 |
| OLD_LABELS | 0.951 | 0.832 | 0.340 | 0.020 | 0.180 |
| PARAM_NUISANCE | 0.945 | 0.817 | 0.334 | 0.035 | 0.185 |

Required both-flies beats:

| control | Δerr fly 5 | Δerr fly 6 | mean Δerr | beats? |
|---|---:|---:|---:|---|
| NO_VISUAL | −0.009 | +0.031 | +0.011 | **FAIL** (not ≥ 0 on both) |
| OLD_LABELS | +0.234 | −0.248 | −0.007 | **FAIL** |
| PARAM_NUISANCE | +0.228 | −0.233 | −0.003 | **FAIL** |

CHEMFLY’s high-contrast R_off (0.544 mean) is only slightly above NO_VISUAL (0.533) and well below the data (0.732). OLD_LABELS / PARAM_NUISANCE over-tether on fly 5 and land closer on fly 6. **P2 SUCCESS: FAIL.**

## What this does and does not show

The metric is directional (S2–S4 pass): shuffling or zeroing or negating ω does the expected thing on held-out zero-contrast trials. It is not quantitatively transferable from train to these two held-out flies at the preregistered 0.15 gain tolerance (S1). Combined with the broken delay estimator that selected a 0.08 s kernel already known, before the freeze, to miss train gain, the P1 gate never opens.

On the held-out numbers themselves, CHEMFLY tracks ω too well (gs ~0.74 vs data ~0.49) and does not beat the three required controls on either endpoint. Cue tethering in the data rises with contrast, but CHEMFLY’s visual drive at the frozen vis_scale values barely beats a no-visual model and loses the both-flies comparison. Those are the official results. No threshold, kernel, polarity, or arm was changed after seeing them.

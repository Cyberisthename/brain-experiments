# PREREGISTRATION: CHEMFLY-STATE-2

Locked follow-up to CHEMFLY-STATE-1 on the same Basnak DANDI:000289 20-minute EPG contrast sessions. v1–v8 and STATE-1 files are not modified. The model is the same v8 CHEMFLY wrapper used in STATE-1 (`chemfly_model.py`, `build_network.py`, `data/chemfly_net_v783.npz`, including the disclosed `vis_scale(t)` multiplier).

This file, plus sha256 hashes of `run_state2.py`, `chemfly_model.py`, `build_network.py` and `data/chemfly_net_v783.npz`, is recorded with an America/New_York timestamp in `PREREG.freeze` **after** the train-only feasibility check and **before** any STATE-2 model is run on held-out flies 5 and 6.

Run rules:
- One shot, no post-hoc tuning. One crash-only fix is allowed and must be logged.
- CPU only, nice 19, 5 workers.
- Live JARVIS, ngrok and the watchdog are not touched.

## 0. Disclosures (everything seen or decided before this freeze)

- STATE-1 already ran on this dataset. Its official writeup exposed held-out summary numbers: zero-contrast mean gain_slope 0.489 (fly 5: 0.497, fly 6: 0.482), S1 failure (|oracle − data| = 0.339), P1/P2 failure, and descriptive comments on fly 5’s early trials. **Those held-out values are not used here to choose a kernel, a window, an α, an arm, or a threshold.** STATE-2 does not reopen flies 5 and 6 until after this freeze.
- Two design changes are motivated by train-only checks and by the *existence* of the STATE-1 failure modes (broken delay_s; absolute gain not transferable), not by a new peek:
  1. `delay_s` is computed on the continuous series, with the turning mask applied at lagged times (the locked v1/v8 rule).
  2. A single per-fly drive scale α_fly is fit on that fly’s first cued trial and then applied identically to the oracle and to every model arm, so flies are not judged on a shared absolute gain.
- Train-only feasibility (`dev/FEASIBILITY.md`) passed: after the 0.12 s train-cued kernel and first-cued α, the perfect integrator reaches every train fly’s zero-contrast gain_slope within 0.15, and S2–S4 pass. Official Stage A refits the same kernel family on the same train cued frames.
- `vis_scale` remains 0 / 0.5 / 1.0 at contrast 1 / 2 / 3 and is not fit.
- Polarity remains ω_fly := −d(cue)/dt, tethering vs −cue (frozen in STATE-1 on train; not revisited).
- Runtime is expected well under 1 hour wall, so the run stays on this box (not Kaggle).

## 1. Data

- Source, decoder, trim, and train/held-out split are unchanged: train flies 1, 2, 3; held-out 5, 6; `decode_d289`; `TRIM_S = 3`; alignment window excluded from metrics.
- **Calibration trial:** for each fly, the first trial with contrast ≥ 2 (the first cued trial), after trim and alignment exclusion. If that trial has fewer than 30 turning frames, subsequent cued trials are added until that count is reached or cued trials run out. If no usable cued trial exists, α_fly = 1.
- That calibration trial is **excluded from P2** (and would be excluded from P1 if it were zero-contrast; it is not). S1–S4 and P1 use all zero-contrast trials (no overlap with the calibration trial). P2 uses high-contrast trials other than the calibration trial. A fly with no remaining high-contrast trial is dropped from P2. If fewer than two held-out flies remain for P2, P2 success cannot be claimed.

## 2. Model drive and the per-fly scale

- ω_fly(t) = −d(cue)/dt, same helper as v8/STATE-1.
- Stage A kernel is fit on **all train cued (contrast 2 and 3) frames**, same v8 grid and loss (gain_slope scale 0.10, delay_s scale 0.05). Ties go to smaller (d, τ_on, τ_off). Dark zero-contrast delay is not identifiable on train (estimates collapse to 0 because tracking is weak); the kernel is a measurement map and is therefore fit where tracking is reliable.
- **α_fly = clip(gs_data / gs_oracle, 0.25, 2.0)** on the calibration trial, with the frozen kernel, unscaled drive. Fallback α = 1 if oracle gain_slope is non-finite or |gs_oracle| < 0.2. Held-out α is computed only after the freeze, from that fly’s calibration trial, never from its zero-contrast or remaining high-contrast trials.
- Oracle and every model arm are driven with ω_drive = α_fly · ω_fly. The glia speed proxy is |ω_drive| / speed_ref, with speed_ref = mean unscaled |ω_fly| on train frames (train only, after the freeze). Stripe and vis_scale are unchanged. Gain_slope still regresses ω_bump on unscaled ω_fly (turning gate |ω_fly| > 30 deg/s).
- Sessions are one continuous 20-minute simulation. Initial heading is the data PVA at frame 0. Chemistry, wiring, arms, and the v8 tanh velocity gate are unchanged.
- Arms, grids, calibration, and train selection key are as in STATE-1:
  - Selection: CHEMFLY, OLD_LABELS, PARAM_NUISANCE, SCRAMBLED_RECEPTORS (4 seeds, mean); c ∈ {0.25, 0.5, 1, 2}, pol ∈ {+1, −1}.
  - Ablations at the CHEMFLY-chosen (c, pol, k): NO_VISUAL, CONSTANT_MOD, TIME_SHUFFLED_MOD, KO_DA, KO_OA, KO_mAChRB, KO_GLIA.

## 3. Measurement, sanity, and endpoints

Per-fly P1 and S1 metrics pool all evaluation zero-contrast frames (after trim/align). P2 pools high-contrast evaluation frames per fly for R_off, and also reports the mean of per-trial R_off. Early vs late zero-contrast (first vs last ZC trial) is descriptive and is not part of the success rule.

**Sanity on held-out zero-contrast, after that fly’s α (not refit on shuffled/zero/negated):**
- **S1:** |mean oracle gs − mean data gs| ≤ 0.15, mean corr_w > 0, **and** |oracle gs − data gs| ≤ 0.15 on **every** held-out fly.
- **S2:** shuffled ω (8 seeds): |mean gs| < 0.2 and every seed < 0.5 · oracle gs.
- **S3:** stationary (ω = 0) |gs| < 0.2.
- **S4:** negated ω, gs < 0.
- Metric valid = S1 ∧ S2 ∧ S3 ∧ S4.

**P1 (primary, zero-contrast integrator).**
- **P1 gate:** metric valid ∧ CHEMFLY held-out mean gs ∈ [0.85, 1.15] × oracle held-out gs ∧ corr_w > 0.
- **Beating a control:** mean over the two held-out flies of Δerr = |gs_ctrl − gs_data| − |gs_CHEM − gs_data| is > 0, and Δerr ≥ 0 on **both** flies. Bootstrap p is reported only.
- **P1 CHEMFLY SUCCESS:** P1 gate ∧ CHEMFLY beats OLD_LABELS, PARAM_NUISANCE and SCRAMBLED_RECEPTORS.

**P2 (cue tethering vs contrast).** Per fly, R_off(bump, −cue) on high-contrast *evaluation* trials (calibration trial excluded). Error is |R_off_high,model − R_off_high,data| using the per-fly mean of trial R_off.
- **P2 SUCCESS:** CHEMFLY beats NO_VISUAL, OLD_LABELS and PARAM_NUISANCE on that error, same both-flies rule, provided two held-out flies are eligible.

No other endpoint is used for a success claim. No post-hoc arm or threshold is added after seeing held-out numbers.

## 4. Files

| path | contents |
|---|---|
| `state2/PREREG.md`, `PREREG.freeze`, `PREREG.frozen.md` | the plan, the hashes, the freeze time |
| `state2/run_state2.py`, `chemfly_model.py`, `build_network.py`, `data/chemfly_net_v783.npz` | frozen code and network |
| `state2/dev/FEASIBILITY.md` and csvs/json | pre-freeze train-only checks |
| `state2/out/` | run outputs |
| `state2/RESULTS.md` | written after the run |

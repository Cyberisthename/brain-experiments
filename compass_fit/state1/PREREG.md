# PREREGISTRATION: CHEMFLY-STATE-1

Locked experiment on Basnak DANDI:000289 20-minute EPG contrast sessions. v1–v8 files are not modified. The model is the v8 CHEMFLY wrapper (`chemfly_model.py`, `build_network.py`, `data/chemfly_net_v783.npz`), with one disclosed addition: an optional `vis_scale(t)` multiplier on the visual drive so contrast 1/2/3 can turn vision off, half on, or fully on without changing any other constant.

This file, plus sha256 hashes of `run_state1.py`, `chemfly_model.py`, `build_network.py` and `data/chemfly_net_v783.npz`, is recorded with an America/New_York timestamp in `PREREG.freeze` **after** the train-only feasibility check and **before** any model is run on held-out flies 5 and 6.

Run rules:
- One shot, no post-hoc tuning. One crash-only fix is allowed and must be logged.
- CPU only, nice 19, 5 workers.
- Live JARVIS, ngrok and the watchdog are not touched.

## 0. Disclosures (everything seen or decided before this freeze)

- All v8 results have been seen, including held-out TE flies. STATE-1 is a new dataset and a new question, not a retuning of v8.
- **Held-out STATE-1 flies 5 and 6 have not been used** for any metric, decoder choice, polarity, kernel, or arm setting in this experiment. Feasibility (`dev/FEASIBILITY.md` and the csvs beside it) used flies 1, 2 and 3 only.
- The NPZ files contain no separate walking / FicTrac heading. The only behaviour channel is cue azimuth (`SpatialSeries`, “0 means the visual cue is right in front of the fly”). That limitation is accepted, not worked around by downloading raw movies.
- **Polarity (train only):** on all three train flies the bump tracks minus the stored cue (high-contrast R_off vs −cue median 0.903, vs +cue 0.423; gain_slope vs −ω_cue is positive on every train trial). Frozen rule: ω_fly := −d(cue)/dt, and tethering is scored against −cue. This matches closed-loop world-fixed-bar geometry (fly-centric cue ≈ const − heading).
- **Pre-freeze perfect-integrator feasibility (train zero-contrast only).** Data mean gs 0.702, corr 0.334. A pure 0.16 s delay with no filter gives oracle gs 0.729 (|Δ| = 0.027 ≤ 0.15) and corr 0.813. A 0.08 s delay misses the 0.15 window (|Δ| = 0.163). The official Stage A refits the v8 kernel family on the same train zero-contrast trials and records the choice.
- Early vs late zero-contrast changes on the three train flies are small and mixed. The split is still tested as planned; it may have little signal.
- `vis_scale` is frozen a priori: 0 at contrast 1, 0.5 at contrast 2, 1.0 at contrast 3. It is not fit to tethering data.
- Runtime on this box is expected to be well under 1 hour, so the run stays here (not Kaggle).

## 1. Data

- Source: DANDI:000289, traces already on disk at `../data/d289/` (subjects 1, 2, 3, 5, 6). License CC BY 4.0.
- Imaging: GCaMP7f in EPG, PB midline ROIs, dt = 0.1 s, ~20 min (11,020 frames). Contrast codes: 1 = zero, 2 = low, 3 = high. Trials are ~200 s blocks (fly 2 has five trials; the others have six).
- **Train flies:** 1, 2, 3. **Held-out flies:** 5, 6.
- Decoder: the existing locked `decode_d289` (order ROIs by the first principal centroid axis, split into PB halves at the median, align the right half to the left on the first 30 s of the first high-contrast trial, combine half PVAs). Alignment uses that window only; metrics drop it and the first 3 s of each trial (`TRIM_S = 3`).
- Secondary traces (sub-18, sub-30, short open-loop flies) are not in this experiment.

## 2. Model drive

- ω(t) = −d(cue)/dt (unwrapped finite differences, same helper as v8).
- Walking-speed proxy for the glia state: |ω(t)| / speed_ref, with speed_ref = mean |ω| on train frames (computed after the freeze, from train flies only).
- Visual: `stripe(t)` = stored cue angle; `vis_scale(t)` = 0, 0.5, 1.0 for contrast 1, 2, 3. When vis_scale is 0 the visual drive is off (zero-contrast = dark to the model).
- Sessions are simulated as one continuous 20-minute run so slow OA plasticity and glia can carry across trials. Metrics are then sliced per trial.
- Initial heading is the data PVA at the first frame (train or held-out session, used only as a starting state, not as a fitted parameter).
- Chemistry constants, wiring, arms and the v8 bounded velocity gate are unchanged except for `vis_scale`.
- Arm list:
  - Selection arms (c ∈ {0.25, 0.5, 1, 2}, pol ∈ {+1, −1}, synthetic check then train error, same key as v8): **CHEMFLY**, **OLD_LABELS**, **PARAM_NUISANCE**, **SCRAMBLED_RECEPTORS** (4 seeds, mean).
  - Fixed at the CHEMFLY-chosen (c, pol, k) and evaluated on held-out: **NO_VISUAL**, **CONSTANT_MOD**, **TIME_SHUFFLED_MOD**, **KO_DA**, **KO_OA**, **KO_mAChRB**, **KO_GLIA**.
- Calibration: as in v8, per arm and c, so that synthetic rate-PVA velocity at ω = 1 is 1 rad/s.

## 3. Measurement, sanity, and endpoints

Stage A kernel family is the v8 grid: d ∈ {0, 0.04, …, 0.32} s × {none} ∪ {τ_on × τ_off}. Fit on **train zero-contrast trials only**, same loss as v8 (gain_slope scale 0.10, delay_s scale 0.05). Ties go to smaller (d, τ_on, τ_off).

Gain_slope and corr_w use frames with |ω_fly| > 30 deg/s (same turning gate as v1/v8). R_off(θ, ψ) = |mean exp(i(θ − ψ))| (offset-invariant resultant).

**Sanity on held-out zero-contrast (metric valid = S1 ∧ S2 ∧ S3 ∧ S4):**
- **S1:** perfect integrator |gs − gs_data| ≤ 0.15 and corr_w > 0.
- **S2:** shuffled ω (8 seeds): |mean gs| < 0.2 and every seed < 0.5 · oracle gs.
- **S3:** stationary (ω = 0) |gs| < 0.2.
- **S4:** negated ω, gs < 0.

**P1 (primary, zero-contrast integrator).** Per held-out fly, pool zero-contrast trial frames (after trim/align exclusions) and compute gs and corr_w. Also report the first vs last zero-contrast trial as a planned early/late split (secondary; not part of the success rule).
- **P1 gate:** metric valid ∧ CHEMFLY held-out mean gs ∈ [0.85, 1.15] × oracle held-out gs ∧ corr_w > 0.
- **Beating a control:** mean over the two held-out flies of Δerr = |gs_ctrl − gs_data| − |gs_CHEM − gs_data| is > 0, and Δerr ≥ 0 on **both** flies. (n = 2 is too small for a trustworthy bootstrap p-value; those numbers are reported only.)
- **P1 CHEMFLY SUCCESS:** P1 gate ∧ CHEMFLY beats **OLD_LABELS**, **PARAM_NUISANCE** and **SCRAMBLED_RECEPTORS**.

**P2 (cue tethering vs contrast).** Per fly, mean R_off(bump, −cue) in high-contrast trials and in zero-contrast trials. The contrast effect is high minus zero. Model vs data: per-fly |R_off_high,model − R_off_high,data|.
- **P2 SUCCESS:** CHEMFLY beats **NO_VISUAL**, **OLD_LABELS** and **PARAM_NUISANCE** on that high-contrast |R_off error|, with the same both-flies rule as P1.

No other endpoint is used for a success claim. No post-hoc arm or threshold is added after seeing held-out numbers.

## 4. Files

| path | contents |
|---|---|
| `state1/PREREG.md`, `PREREG.freeze`, `PREREG.frozen.md` | the plan, the hashes, the freeze time |
| `state1/run_state1.py`, `chemfly_model.py`, `build_network.py`, `data/chemfly_net_v783.npz` | frozen code and network |
| `state1/dev/FEASIBILITY.md` and csvs | pre-freeze train-only checks |
| `state1/out/` | run outputs |
| `state1/RESULTS.md` | written after the run |

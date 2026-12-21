# PREREGISTRATION: Compass v6 (fix the measurement step, then re-score)

New locked experiment. v1–v5 files are untouched (v5 `model_v5.py` and
`run_experiment_v5.py` are imported read-only; their v5 freeze hashes are checked
at run time). Frozen (SHA-256 of this file + SHA-256 of `run_experiment_v6.py` +
America/New_York timestamp in `PREREG.freeze`; copy in `PREREG.frozen.md`) **before**
any v6 metric is computed on Turner-Evans (TE) traces, train split included.

## 0. Why (decided before any v6 run on TE)

v5 (frozen 2026-11-13 10:49:48 EST, sha a6b86547…) failed: CHEM held-out
gain_slope 0.251 (gate ≥ 0.5). Its preregistered descriptive oracle showed the
scoring path itself caps the gate: a parameter-free perfect integrator passed
through the indicator kernel (first-order, τ = t½/ln2 ≈ 0.58–0.72 s) scores only
0.315, with a 0.19 s lag vs the real bump's 0.09 s. With both signals low-passed
(σ 0.46 s) data 0.81, oracle 0.78, UNIFORM 0.79, CHEM 0.68.

**Disclosure:** those v5 held-out numbers (oracle, low-pass metric, held-out
real delay 0.09 s) were already seen. Therefore the low-pass metric is
**secondary/descriptive only** in v6 and cannot create a pass. The primary fix
is a kernel fitted on **training flies only**, by a rule fixed here. No v6
metric (kernel fit, oracle, arms) has been computed on any TE trial before the
freeze. The pipeline was crash-tested on fake random trials only
(`dev/dryrun_fake.py`).

Hypothesis H1: once the measurement kernel is calibrated on training flies, a
perfect integrator scores near real held-out flies, null integrators fail, and
the CHEM ring (target-specific Delta7: −1 onto EPG, +s onto PEN) tracks
held-out dark walking with gain_slope in [0.5, 2], corr_w > 0, and beats the
wrong-sign SWAPPED and SCRAMBLED controls.

## 1. Data, split, decode, metrics (unchanged from v5)

TE 2017 PEN1-EB Dark, same cleaning, trims, alignment, PVA, turning rule
(|ω_fly| > 30°/s, ≥ 20 turning frames). Same split: train flies 8, 9, 10, 11, 12,
7, 4, 5, 6, 13, 14, 15; held-out 16, 17, 18, 19, 3, 1, 2. Metrics gain_slope
(regression of ω_bump on ω_fly over turning frames), corr_w, delay_s (best-lag
0–1 s), drift_dark, R_mean; fly means. Real-data metrics do not depend on the
kernel.

## 2. Measurement fix (primary): kernel fitted on TRAIN flies only

Kernel family: first-order exponential low-pass of rectified activity with time
constant τ_eff, applied identically to every model (and the oracle) before PVA;
τ_eff = 0 means no filter. Grid τ_eff ∈ {0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.20,
0.25, 0.30, 0.40, 0.50, 0.58, 0.72} s.

Fit (train flies only): for each τ_eff, score the perfect integrator (θ = θ0 + Σ
ω_fly Δt, cosine bump A = 0.8) on train; loss =
((gs_oracle − gs_data)/0.10)² + ((delay_oracle − delay_data)/0.05)², train fly
means. Pick argmin (ties → smaller τ_eff). One τ_eff for all trials. Note: gain
is part of the fit, so the held-out oracle check below is a generalization check
(train → held-out flies), not fully independent; delay keeps the fit physical.

## 3. Metric sanity checks (preregistered, held-out, must ALL pass)

- S1: perfect integrator held-out gain_slope ∈ [0.5, 2], |gs_oracle − gs_data| ≤ 0.15, corr_w > 0.
- S2: shuffled-ω integrator (ω_fly circularly shifted by U[0.2, 0.8]·T per trial,
  8 seeds, `default_rng(20261116 + 7919·seed)`, scored against real ω_fly):
  |mean gs| < 0.20 and every seed's gs < 0.5.
- S3: stationary bump (ω = 0): |gs| < 0.20 (undefined slope counted as 0).
- S4: sign-flipped integrator (−ω): gs < 0.

If any fails → **METRIC INVALID**: Stage 1 gate is FAIL by definition, no Stage 2,
model numbers reported descriptively.

## 4. Stage 1 models and selection (models unchanged from v5)

`model_v5.py` ring (EPG, PEN_L, PEN_R, Delta7), v5 arms CHEM, UNIFORM, SWAPPED,
SCRAMBLED (8 seeds, v5 seeding), v5 k-calibration (gain ≈ 1 by construction),
v5 data-free synthetic screen, v5 grids τ_n ∈ {0.02, 0.05, 0.10, 0.15}, p ∈ {±1},
s ∈ {0.5, 1.0}, and v5 selection rule on **train** fly means — but every model
is scored through the fitted τ_eff kernel. Raw ω input only (v5's smoothed-ω
variant did nothing and is dropped). Plus the perfect integrator scored on the
same 7 held-out flies.

## 5. Official Stage 1 gate

PASS iff all of:
1. metric sanity valid (S1–S4);
2. CHEM held-out fly-mean gain_slope ∈ [0.5, 2] and corr_w > 0;
3. CHEM synthetic ω-range check passes (v5 rule);
4. CHEM beats SWAPPED **and** SCRAMBLED: per held-out fly err = |gs_model − gs_data|
   (SCRAMBLED: seed-mean per fly); paired bootstrap of mean(err_ctrl − err_chem),
   1000 resamples over 7 flies, seed 20261116, interval at level 1 − 0.05/3 entirely > 0.

CHEM vs UNIFORM and CHEM vs perfect integrator: same bootstrap, reported, not
required.

Secondary/descriptive (cannot create or overturn a pass): low-pass metric
(both ω signals Gaussian σ 0.46 s) for data, oracle, every arm; train-split
oracle; per-seed SCRAMBLED gains.

## 6. Stage 2 (only if Stage 1 passes): real female FlyWire v783 wiring

Core: `data/female_compass_prob.npz` (FlyWire v783, 155 neurons: EPG, EPGt, PEG,
PEN_a, PEN_b, Delta7; 6522 edges). Signed weights: ACh +conf, GABA −conf, Glu
−0.5·conf, modulators 0, except presynaptic Delta7 edges: → EPG/EPGt −1·conf,
→ PEN_a/PEN_b +0.75·conf, → other −0.5·conf. Spectral radius 0.95. Dynamics,
arms and endpoint as v4 Stage 2 (imposed ωΔt EPG rotation + real recurrent
cleanup, so tracking is **descriptive only**): arms REAL_SIGNED, REAL_UNSIGNED,
DEG (degree-preserving rewire of signed edges), RANDSIGN; τ_n and p frozen to
CHEM's Stage 1 pick; j_scale ∈ {0.5, 1, 1.5, 2} selected on train (seed 0) by
the v4 Stage 2 rule; held-out seeds 0–7; scored through the fitted τ_eff kernel.
Primary endpoint Q = drift_dark / max(R_mean, 0.05) (lower better). WIN iff
REAL_SIGNED beats all three controls (paired bootstrap over 7 flies of
Q_ctrl − Q_signed, level 1 − 0.05/3, interval > 0) **and** pathology ok
(REAL_SIGNED held-out R_mean > 0.15 and noise-probe R at ω=0 > 0.15). Male core
not run (user asked for FlyWire v783).

## 7. Rules and compute

One locked shot; no post-hoc grid/split/metric/code change. One crash-only fix
allowed, logged with diff hash. CPU only, nice 19, single-threaded BLAS. Live
JARVIS (8099/8107), ngrok and watchdog untouched. Expected ≈ 15–40 min.

| path | what |
|---|---|
| `v6/PREREG.md`, `PREREG.freeze`, `PREREG.frozen.md` | plan + hashes + time |
| `v6/run_experiment_v6.py` | frozen code |
| `v6/out/` | kernel fit, sanity, grids, fly means, summary.json, run.log |
| `v6/RESULTS.md` | written after the run |

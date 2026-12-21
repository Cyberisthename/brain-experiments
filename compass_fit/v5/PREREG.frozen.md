# PREREGISTRATION: Compass v5 (target-specific Delta7 chemistry, mechanistic PEN rotation)

New locked experiment. v1–v4 files are untouched. Frozen (SHA-256 of this file,
SHA-256 of `model_v5.py` and `run_experiment_v5.py`, and an America/New_York
timestamp in `PREREG.freeze`; copy in `PREREG.frozen.md`) **before** any v5
model is fit or scored on Turner-Evans (TE) traces, train split included.
Date stamps use America/New_York (EST).

## 0. Why (decided before any v5 run on TE)

v4 (frozen 2026-11-13 08:17:17 EST, sha 16a9ebc4…) failed Stage 1: held-out
Dark EB gain_slope 0.3211, corr_w 0.6543 (gate: gain_slope in [0.5, 2] and
corr_w > 0; real TE held-out data regression gain ≈ 0.53). v4 used one ring
and an *imposed* ωΔt rotation, so it had no Delta7 at all. The neurochemistry
pass (`data_sources/neurochem/CHEMISTRY.md` §3, §5, §7) found the earlier
uniform "Glu = −0.5" Delta7 prior is wrong: Delta7 is glutamatergic and its
sign is **target-specific** — inhibitory onto EPG (GluClα; Franconville 2018;
bioRxiv 10.64898/2026.01.18.700161) and mildly **excitatory** onto PEN_a/PEN_b.
It also recommended a rate τ_n in [0.02, 0.15] s (v4 picked 0.6 s, outside).

Hypothesis H1: with the correct target-specific Delta7 signs and a
physiological τ_n, a mechanistic EPG/PEN/Delta7 ring tracks real dark walking
with held-out gain_slope in [0.5, 2] (fixing the v4 under-tracking), and it
does so better than wrong-sign controls.

Competing explanation H0-metric (stated in advance): an exploratory note in
`data_sources/STUDY.md` found a parameter-free perfect integrator pushed
through the same calcium kernel gives fly-mean gain_slope ≈ 0.28. If that
holds on this held-out split, then no gain≈1 circuit can pass this gate
regardless of chemistry, and the bottleneck is the calcium/ω-noise scoring
path, not Delta7. v5 measures this directly (§4 oracle), descriptively.

### Design-stage work done before freeze (disclosed)
Structural constants and the model form were chosen using **synthetic
constant-ω inputs only** (scripts in `v5/dev/`). The pipeline was crash-tested
on **fake** random trials (`dev/dryrun_fake.py`; random headings and random
fluorescence; no real TE values used). No TE metric for any v5 model was
computed before freezing. During synthetic design it was already visible that
SWAPPED and SCRAMBLED sign sets destroy the bump (any excitatory Delta7→EPG
removes the ring's global inhibition) and that CHEM and UNIFORM give similar
synthetic speed curves; this is disclosed, not hidden.

## 1. Data, split, decode, metrics (unchanged from v4)

TE 2017 `PEN1data.pkl` (CC BY 4.0), same channel map, cleaning, 3 s trim,
alignment window, turning rule (|ω_fly| > 30°/s, ≥ 20 turning frames), PVA,
indicator half-lives and calcium filter as `compass_fit/scripts/run_experiment.py`.
Official subset: Dark, PEN1-EB. Same v1 `TE_SPLIT`: train flies 8, 9, 10, 11,
12, 7, 4, 5, 6, 13, 14, 15; held-out flies 16, 17, 18, 19, 3, 1, 2. Selection
uses train only; held-out touched once. Metrics: `gain_slope`, `corr_w`,
delay, ratio gain, RMS_ω, drift_dark, R_mean — as v4, fly means.

## 2. Stage 1 model (code: `model_v5.py`, frozen by hash)

Four 16-unit populations on a ring φ_k = 2πk/16: EPG (E), PEN_L, PEN_R, Delta7 (D).
Rate dynamics τ_n dr/dt = −r + f(u), exponential Euler with substep
h = Δt / ceil(Δt / (τ_n/4)). f(u) = max(0, tanh u) for E and D; PEN uses
threshold-linear clip(u, 0, 2). Kernels: K_loc ∝ exp((cos Δφ − 1)/0.5),
K_anti ∝ (1 − cos Δφ)/2 (rows normalized to 1).

- u_E = 0.5·K_loc r_E + 1.0·(S₊ r_PL + S₋ r_PR) + 4.0·K_anti (s_DE ⊙ r_D)
  (S₊/S₋: PEN_L→EPG shifted +1 column, PEN_R→EPG −1 column)
- u_PL = 1.0·r_E·max(0, 1 + k·p·ω) + 0.5·K_anti (s_DP ⊙ r_D)
- u_PR = 1.0·r_E·max(0, 1 − k·p·ω) + 0.5·K_anti (s_DP ⊙ r_D)
- u_D = 2.0·K_loc r_E
- Initial: r_E = 0.8·max(0, cos(φ − θ0)), PEN = 0.5·r_E, D = 0. ω from the
  ball (NaN → 0). Rotation is **not imposed**: it comes from the
  velocity-gated PEN shift.

**Delta7 sign arms (s_DE, s_DP are per-Delta7-unit signed magnitudes):**

| arm | Delta7→EPG | Delta7→PEN | role |
|---|---|---|---|
| CHEM (primary) | −1 | +s, s ∈ {0.5, 1.0} | CHEMISTRY.md §3/§7 |
| UNIFORM | −0.5 | −0.5 | old v3 "Glu = −0.5" prior |
| SWAPPED | +1 | −s | signs swapped across targets |
| SCRAMBLED | the 32 CHEM signs (16 × −, 16 × +) randomly permuted over the 2×16 Delta7 output slots, magnitudes 1 (EPG) and s (PEN); 8 seeds, `default_rng(20261113 + 7919·seed)` | | scrambled-sign control |

No Delta7→Delta7 synapse in this model (TE 2020 inconclusive; not hardened).
No neuromodulator terms (CHEMISTRY.md §7.3: DA/OA/5HT act on visual anchoring
/ state, default off for dark walking).

**Velocity gain is calibrated, not fit to data.** For every (arm, s, seed,
τ_n), k is set by 14-step log-space bisection in [0.005, 4] so the rate-PVA
bump speed under constant ω = +1 rad/s, p = +1 (10 s, burn-in 3 s, no Ca) is
1 rad/s (cal_ok if within 5% and R > 0.3). So every arm is an honest
gain≈1 integrator by construction where it can form a bump; arms that cannot
form a bump fail calibration and are kept as-is (k at the bound).

**Free parameters (train Dark EB only):** τ_n ∈ {0.02, 0.05, 0.10, 0.15} s,
p ∈ {+1, −1}, s ∈ {0.5, 1.0} (not for UNIFORM).

**Selection (per arm, train fly means):** (0) prefer candidates that pass the
data-free synthetic ω-range screen (below, rate-PVA, p=+1); then v4's rule:
(1) prefer gain_slope ∈ [0.5, 2] and corr_w > 0; (2) maximize corr_w; ties:
smaller |gain_slope − train data mean|, smaller τ_n, p = +1, s closer to 0.75;
(3) if none in window, minimize distance to [0.5, 2], then maximize corr_w.
SCRAMBLED selects (s, τ_n, p) on seed-mean train metrics, screen = all seeds pass.

**Synthetic ω-range check (required):** selected params, 20 s, dt 0.092 s,
burn-in 3 s, no Ca, ω ∈ {0.2, 0.5, 1, 2, 4} rad/s: each needs rate-PVA
gain_slope (vs commanded p·ω) ∈ [0.5, 2] and mean R > 0.3. GCaMP6f version
reported descriptively.

## 3. Official gate and variants

**Primary (official) Stage 1 gate:** CHEM arm, raw ω input, held-out Dark EB
fly-mean gain_slope ∈ [0.5, 2] **and** corr_w > 0, **and** synthetic check passes.
Same split and gate as v4.

**Preregistered ω-noise variant (secondary, `smooth_in`):** identical pipeline
except the model's input ω is denoised with a centered Gaussian (σ = 0.184 s =
2 frames, ±4σ, NaN-aware). Selection, calibration and gate are rerun
identically. Scoring still regresses the bump on the **raw** measured ω_fly
(gate unchanged). A secondary pass alone does **not** unlock Stage 2 and is
reported as secondary.

**Control comparison (preregistered, secondary):** per held-out fly,
err = |gain_slope_model − gain_slope_data|. CHEM "beats" a control if the
paired bootstrap (1000 resamples over the 7 flies, seed 20261113) interval at
level 1 − 0.05/3 for mean(err_ctrl − err_chem) lies entirely above 0.
SCRAMBLED uses the seed-mean per fly. corr_w reported for all arms.
H1 is supported only if CHEM passes the primary gate **and** beats all three
controls.

## 4. Descriptive analyses (cannot create or overturn a pass)

- **Oracle:** parameter-free perfect integrator (θ = θ0 + Σ ω Δt, cosine bump,
  A=0.8) scored on held-out with the same calcium kernel, and without calcium.
- **No-Ca scoring** of each arm's selected model (seed 0) on held-out.
- **Low-pass metric:** gain_slope / corr_w with both ω_bump and ω_fly
  Gaussian-smoothed (σ = 0.46 s) on the same turning frames, for data, oracle
  and every arm.
These test H0-metric. Interpretation locked: if oracle(Ca) held-out
gain_slope < 0.5, a primary FAIL is attributed to the scoring path, not to
"Delta7 chemistry fixes nothing" alone; if CHEM ≈ UNIFORM, the Delta7→PEN
sign has no measurable effect on dark tracking in this model.

## 5. Stage 2 (only if the primary Stage 1 gate passes)

v4 Stage 2 design unchanged (male MaleCNS compass core, female FlyWire v783
robustness, arms REAL_SIGNED / REAL_UNSIGNED / DEG / RANDSIGN, seeds 0–7,
primary endpoint Q = drift_dark / max(R_mean, 0.05), Bonferroni bootstrap,
pathology clause), with one change: the signed prior uses target-specific
Delta7 — Delta7→EPG/EPGt −1·conf, Delta7→PEN(a/b) +0.75·conf, Delta7→other
−0.5·conf; ACh +conf; GABA −conf; modulators 0. The CHEM Stage 1 selected
τ_n is frozen. If Stage 1 fails: stop, report MODEL/SCORING BUG, no Stage 2.

## 6. Rules and compute

One locked shot. No post-hoc grid, split, prior, metric or code change after
seeing TE numbers. A crash-only fix (no parameter/metric change) is allowed
once and must be logged in RESULTS.md with the diff hash. CPU only, `nice 19`,
single-threaded BLAS. Live JARVIS (8099/8107), ngrok and watchdog untouched.
Expected wall time ≈ 15–30 min (timed on synthetic). If it would exceed ~1 h,
stop and package for Kaggle.

| path | what |
|---|---|
| `v5/PREREG.md`, `PREREG.freeze`, `PREREG.frozen.md` | this plan + hashes + time |
| `v5/model_v5.py`, `v5/run_experiment_v5.py` | frozen code |
| `v5/out/` | grids, fly means, summary.json, run.log |
| `v5/RESULTS.md` | written after the run |

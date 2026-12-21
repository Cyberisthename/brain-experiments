# PREREGISTRATION AMENDMENT v2: Hand-built P-EN→EPG one-column offset

Amendment to `/workspace/flybrain/compass_fit/PREREG.md`
(freeze `sha256 692892d81f4222730a3af96b0a8cf722fb1f6fe6f5a7abe786ffe87e6aa0d761`,
`frozen: 2026-11-12 13:37:07 EST`).

This file is frozen before any v2 model-vs-data metric is computed and
before any v2 parameter is fit on Turner-Evans or DANDI:000289 traces.
Date (America/New_York) is stamped in `PREREG_AMENDMENT_v2.freeze`.

v1 RESULTS.md is left unchanged. v1 did not retune after test; this is a
new locked run with a rebuilt angular-velocity pathway, not a peek-and-tweak
of v1 grid choices.

Diagnosis (written before this freeze, no test-set refitting):
`diagnosis/DIAGNOSIS.md`. Short version: v1 injected a uniform current
into all left or right PEN cells and trusted anatomy to implement the
shift. PEN→EPG current was 95% DC, left and right pushed the same way,
Laplacian φ showed no ±1-column offset, radius scaling shrank that
pathway ~660×, trials started at `x=0` in darkness so no bump was
sustained, and the GCaMP kernel was not the cause (synthetic moving-bump
gain 0.995). Raising `g_ω` saturated PEN and still did not move the bump.
All five arms therefore tied at a frozen bump (gain ~0.008).

## 0. Question (unchanged scientific contrast, new drive)

When the fly turns in darkness, and the model is given a working P-EN→EPG
one-column offset plus an initial bump, does probability-weighted REAL
wiring move and sustain the EPG bump more like the data than unsigned,
shuffled, random-sign, or random-wiring controls?

## 1. What is kept from v1 (locked, not reopened)

- Data, licenses, train/test split by fly (`PREREG.md` §1–2, `TE_SPLIT`,
  `D289_TRAIN` / `D289_TEST`). Held-out flies are touched once after
  train selection.
- Data metrics and model readout metrics: `RMS_ω`, bump `gain`,
  Pearson `corr_w`, turn-to-bump delay, bump-amplitude `τ_amp`
  (`PREREG.md` §3). Same trim, alignment window, turning rule, PVA, and
  calcium kernels (GCaMP6f / jRGECO1a / GCaMP7f half-lives unchanged).
- Compass-core graphs already exported in `data/*_compass_prob.npz`
  (not rebuilt). Probability-weighted signs, the five arms, seeds
  `0..7`, `rng = default_rng(20261112 + s)`, bias `b ~ Unif(−0.1, 0.1)`,
  `RHO = 0.95` on arm matrices, male primary / female robustness,
  000289 used only as a `τ_amp` transfer test, `g_ω` never fit on 000289.
- Train loss `L` and tie-break (`PREREG.md` §5), official verdict rule
  (`PREREG.md` §6), including the “still an order of magnitude off”
  caveat. Primary endpoint remains male held-out fly-level
  `E = mean |RMS_ω,model − RMS_ω,data|`.
- Compute policy: do not touch JARVIS (8099/8107), ngrok, or the
  watchdog; do not write into `malecns/` or alter frozen v1 / 
  activity_validation results. Prefer local `nice 19`. If a timed
  smoke implies wall time above ~20 minutes, package
  `/workspace/flybrain/kaggle_upload/compass_fit_v2/` instead of
  starting the official local run.

## 2. What changes

### 2.1 Initial bump (every trial, every model including the sanity gate)

v1 started at `x=0` with no Dark cue, so there was no bump to shift.

At the first frame of each trial set

`x_i = A0 · max(0, cos(φ_i − θ0))`

for every unit with a finite anatomy-derived `φ_i` in `{EPG, EPGt, PEG,
PEN_a(PEN1), PEN_b(PEN2)}`, and `x_i = 0` otherwise (Delta7, NaN φ).
`A0 = 0.8` (frozen). `θ0` is the trial’s ball angle at the first frame
with a finite angle (Turner-Evans), or the first finite cue angle
(000289). No later heading clamp. Visual cue input remains zero in Dark.

### 2.2 Rebuilt angular-velocity drive: P-EN→EPG one-column offset

v1’s uniform `Win_pen` onto all left / right PEN cells is **removed**.

Locked geometry: `N_GLOM = 8` EB columns, `Δ = 2π/8`. This is one
standard EB tile / “glomerulus-column” offset (Green et al. 2017,
Turner-Evans et al. 2017). Column index of unit `i` is
`k_i = int(round(φ_i / Δ)) mod 8`, using the same anatomy-derived `φ`
as v1 (identities stay glued under DEG / ER / random-sign).

At each time step, let `a_j = max(x_j, 0)` for EPG units (`EPG` or
`EPGt`, finite φ). Column activity `ā_k` is the mean of those `a_j`
with `k_j = k` (0 if a column is empty). Left / right gates, with
polarity `p ∈ {+1, −1}` and `ω` in rad/s (`NaN → 0`):

`L(t) = max(p · ω_fly(t), 0)`, `R(t) = max(−p · ω_fly(t), 0)`.

Shift current, EPG units in column `k` only (0 elsewhere):

`I_shift,i(t) = g_ω · ( L(t) · ā_{k−1} + R(t) · ā_{k+1} )`

with column indices mod 8. This is a reduced P-EN pathway: the current
EPG bump is treated as the P-EN population activity (idealized copy),
the left population is gated by `L` and projects one column forward,
the right population is gated by `R` and projects one column backward.
Anatomical `W` is **not** asked to implement the offset.

State update (trial Δt, `α = 1 − exp(−Δt / τ_n)`):

`x ← (1−α) x + α tanh(W x + I_shift + u_cue + b)`.

`u_cue` is unchanged from v1 (zero in Dark; 000289 contrast map and
`g_cue = 0.5` unchanged). 000289 still has `ω_fly := 0`, so `I_shift`
is identically zero there; 000289 remains a `τ_amp` transfer test.

The same `I_shift` formula is used for all five official arms and for
the sanity-gate ring. `g_ω` and `p` and `τ_n` are fit per official arm
on train only. They are not taken from v1’s chosen grid points.

### 2.3 Sanity-gate model (hand-built ring attractor)

A 16-unit ring, **not** one of the five official arms, tests whether
the integrator, initialization, offset, calcium kernel, and metrics
can track heading at all. If this gate fails, arm rankings are
reported but declared a **model bug**, not a wiring result, and
REAL-signed cannot “win” under §6.

Frozen ring (chosen on synthetic constant / sine / piecewise `ω` only,
before this freeze, never on Turner-Evans or 000289):

- 16 units at `φ_k = 2π k / 16`.
- Recurrent weights (same `W[post, pre]` convention as the official
  simulator), not radius-scaled:

  `W_{ij} = J_ee · exp((cos(φ_i−φ_j) − 1)/w_e) − J_ie`

  with `J_ee = 2.5`, `w_e = 0.5`, `J_ie = 0.8`.
- No random bias (`b = 0`).
- `τ_n = 0.15` s, `g_ring = 6.0`, `p = +1`.
- Offset uses the same formula as §2.2, with 16 ring bins and a shift
  of **2** bins (`2 · 2π/16 = 2π/8`, one EB column). Equivalently,
  `ā` is per-unit activity and `I_shift = g_ring · (L · roll(a, +2) +
  R · roll(a, −2))`.
- Initial bump as in §2.1 on the 16 units. Calcium kernel is the trial
  EPG indicator, same as official arms. Decode PVA from all 16 units.

Gate rule (locked): on Turner-Evans **train** Dark flies only (both
regions, fly-level means, same inclusion rules as §3), the
seed-free ring’s fly-mean bump `gain` must lie in `[0.5, 2]`. Also
require that, on a synthetic 20 s trial with constant `ω = +1` rad/s,
`dt = 0.092` s, no calcium, burn-in 3 s, the ring’s rate-PVA gain is
in `[0.5, 2]` and mean bump amplitude `R` after burn-in is `> 0.3`.
If either check fails, the run is a model bug. Test-set ring gain is
reported descriptively and is not the gate.

### 2.4 Train grid (official arms only)

Each arm, seed 0, training Dark trials plus the 000289 train `τ_amp`
term, same `L` as v1. Grid (40 points, all combinations):

- `τ_n ∈ {0.05, 0.15, 0.30, 0.60}` seconds
- `|g_ω| ∈ {1.0, 2.0, 4.0, 6.0, 8.0}` (shifted up relative to v1
  because the new current is `g_ω · ω · ā`; a descriptive `g_ω = 0`
  reference is still run once per arm with that arm’s winning `τ_n`,
  not as an official competitor)
- `p ∈ {+1, −1}`

Tie-break unchanged: lower `L`, then smaller `|g_ω|`, then smaller
`τ_n`, then `p = +1`. Then freeze those parameters and evaluate seeds
`0..7` on the held-out set once. No continuous optimizer. No peeking
at test. No post-hoc change of the grid, split, offset, kernels, or
metrics after looking at model-vs-data numbers.

### 2.5 Added descriptive metric: drift in the dark

In addition to v1’s official metrics, report fly-level
`drift_dark = mean |ω_bump|` on Dark frames that pass the usual trim
/ alignment exclusion and have finite `ω_bump` and `ω_fly` but are
**not** turning frames (`|ω_fly| ≤ 30 deg/s`). Same definition on
data and model. This metric is descriptive. It cannot make a primary
win, and it is not in `L`.

## 3. Official verdict

Unchanged from `PREREG.md` §6, with one extra necessary condition:
the §2.3 sanity gate must pass. If the gate fails, do not conclude a
wiring result, even if REAL signed has a lower `E`.

## 4. Files

| path | what |
|------|------|
| `PREREG.md` / `PREREG.freeze` | v1 plan (unchanged) |
| `PREREG_AMENDMENT_v2.md` / `PREREG_AMENDMENT_v2.freeze` / `PREREG_AMENDMENT_v2.frozen.md` | this amendment, hash, timestamp |
| `diagnosis/DIAGNOSIS.md` | v1 pathway diagnosis |
| `scripts/run_experiment_v2.py` | train grid, sanity gate, one-shot held-out eval |
| `out_v2/` | v2 metrics, chosen grid, logs |
| `RESULTS_v2.md` | written after the run |

Does not overwrite `RESULTS.md` or `out/`.

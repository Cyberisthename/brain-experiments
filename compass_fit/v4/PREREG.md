# PREREGISTRATION: Compass v4 (amplitude-preserving ωΔt rotator + cleanup)

New locked experiment, not an amendment of v3 parameters. v1–v3 result
files are left unchanged. This file lives in
`/workspace/flybrain/compass_fit/v4/` and is frozen (SHA-256 + timestamp
in `PREREG.freeze`, copy in `PREREG.frozen.md`) **before** any v4 model
is fit or scored on Turner-Evans traces, including the train split of
the official run.

Date stamps use America/New_York.

## 0. Why this mechanism (decided before any v4 run)

v3 Stage 1 failed the official held-out gate (`compass_fit/v3/RESULTS.md`):
selected ψ=15°, τ_n=0.05 s, g_ω=8, p=+1 gave held-out `gain_slope=0.151`
(need [0.5, 2] and `corr_w>0`). A constant-ω=+1 synthetic check passed,
but an exploratory diagnosis after that locked run (`data_sources/STUDY.md`,
`data_sources/v3_undertrack_exploratory/`) showed the additive
`g_ω|ω|`-shifted current into `tanh` only tracks a narrow band near
1 rad/s: too stiff at low ω, and the bump collapses at ≥2 rad/s, which
is common in TE Dark walking. Raising g_ω made gain worse. Those
exploratory numbers are not official and are not held-out v4 scores.

v4 therefore **removes the additive velocity current**. The bump is
rotated by the measured `ω Δt` with amplitude preserved, then a recurrent
cleanup step stabilizes the profile. Official split, decode, and Stage 1
**gate** are unchanged from v3 (held-out TE Dark EB fly-mean
`gain_slope ∈ [0.5, 2]` and `corr_w > 0`).

### Honesty note (locked)

Imposing a rotation by `ω Δt` **partly hard-codes angular integration**.
A passing Stage 1 gate would show that this kinematic rotator plus
cleanup and the calcium kernel can match the official tracking window; it
would **not** show that the network has *learned* or *wired* an integrator.
Therefore:

- Stage 2, if run, **must not take credit for tracking**. Held-out
  `gain_slope` and `corr_w` are descriptive only in Stage 2 and cannot
  declare a wiring win or overturn a loss.
- Stage 2’s official question is whether **real** confidence-weighted
  MaleCNS / FlyWire v783 recurrence does the **cleanup / stability** job
  better than unsigned, degree-preserving rewired, or random-sign
  controls (bump amplitude, dark drift, and a locked noise-robustness
  probe), not whether it tracks ω better.

If Stage 1 fails, stop. Report a **MODEL BUG**, not a wiring result.
Do not run Stage 2.

## 1. Question

Stage 1. Can a 16-unit ring whose bump is rotated by `p · ω · Δt` with
amplitude preserved, then passed through recurrent cleanup and the
locked calcium kernel, track walking angular velocity in darkness on
held-out PEN1-EB flies with `gain_slope ∈ [0.5, 2]` and mean
`corr_w > 0`, and also pass synthetic constant-ω checks on
`{0.2, 0.5, 1.0, 2.0, 4.0}` rad/s?

Stage 2 (only if Stage 1’s official held-out gate **and** the synthetic
ω-range check both pass). Given that imposed rotator, does
confidence-weighted **real** recurrence keep a more stable bump (less
dark drift per unit amplitude, higher resultant, better noise
robustness) than unsigned / rewired / random-sign controls?

## 2. Data, split, kernels, decode (same as v3)

- Turner-Evans 2017 `PEN1data.pkl`, CC BY 4.0, same channel map,
  trial cleaning, trim (3 s), alignment (first 10 s of the first Dark
  trial of that fly; excluded from metrics), turning rule
  (`|ω_fly| > 30 deg/s`, ≥20 turning frames), PVA, and indicator
  half-lives as in `compass_fit/scripts/run_experiment.py`. Calcium
  filter unchanged. Model rates are filtered before PVA. No extra
  fitted delay.
- **Official subset:** Dark, **PEN1-EB** only. Same v1 `TE_SPLIT`:

  Train (12): Fly 8, 9, 10, 11, 12, 7, 4, 5, 6, 13, 14, 15.

  Held-out test (7): Fly 16, 17, 18, 19, 3, 1, 2.

  Fitting and model selection use **train Dark EB** only. Held-out
  Dark EB is touched once after selection.

- Official trial metrics (fly means): `gain_slope`
  (`(ω_bump · ω_fly) / (ω_fly · ω_fly)` on turning frames), `corr_w`
  (Pearson on the same frames), delay (v1 lag search, 0–1 s),
  `τ_amp`, `RMS_ω`, descriptive ratio `gain`, `drift_dark`
  (`mean |ω_bump|` on included non-turning frames), and `R_mean`
  (mean PVA resultant on included frames).

## 3. Stage 1 — rotator ring

16 units at `φ_k = 2π k / 16`. Recurrence *shape*, frozen (same as
the v2/v3 ring; overall scale is a free parameter below):

`W0_ij = 2.5 · exp((cos(φ_i−φ_j) − 1)/0.5) − 0.8`,   `W = j_scale · W0`.

No random bias. Initial state: `x_i = 0.8 · max(0, cos(φ_i − θ0))`
with `θ0` the first finite ball angle of the trial. Visual input is
zero in Dark. `ω` in rad/s (NaN → 0).

**Free parameters** (discrete grid, seed-free, train only):

- `τ_n ∈ {0.05, 0.15, 0.30, 0.60}` s  (cleanup time constant)
- `j_scale ∈ {0.5, 1.0, 1.5, 2.0}`     (cleanup strength)
- `p ∈ {+1, −1}`                      (rotation polarity)

Rotation gain is **not** free: the bump is rotated by exactly
`Δθ = p · ω · Δt` radians each step. No additive shift current, no
`g_ω`, no fitted ψ.

State update at the trial Δt, `α = 1 − exp(−Δt / τ_n)`:

1. Let `m = sum(max(x, 0))`.
2. Rotate the profile: `x ← interp_circle(φ, x, φ − Δθ)`
   (periodic linear interpolation; a +Δθ rotation moves the bump
   toward +φ).
3. Amplitude preserve: if `m' = sum(max(x, 0)) > 10^{-12}`,
   `x ← x · (m / m')`.
4. Cleanup: `x ← (1−α) x + α tanh(W x)`.

Decode PVA from the calcium-filtered 16-unit state, using that
trial’s EPG indicator kernel.

Selection on **train** Dark EB fly-level means:

1. Prefer grid points with `gain_slope ∈ [0.5, 2]` and `corr_w > 0`.
2. Among those, maximize `corr_w`; ties: smaller
   `|gain_slope − gain_slope_data|` (train data fly-mean), then
   smaller `τ_n`, then `j_scale` closer to 1, then `p = +1`.
3. If no point meets (1), pick the point minimizing the distance of
   `gain_slope` to [0.5, 2], then maximizing `corr_w`, with the same
   remaining ties. That choice may fail the official gate; it is not
   retuned after seeing test.

### Synthetic ω-range check (required, before held-out scores)

With the **selected** parameters, still before looking at held-out
model numbers, run constant-ω trials: 20 s, `dt = 0.092` s, burn-in
3 s, **no calcium**, `ω ∈ {0.2, 0.5, 1.0, 2.0, 4.0}` rad/s, initial
θ=0, `p` as selected (so the commanded rotation matches +ω when
p=+1). For **each** of those five speeds, require rate-PVA
`gain_slope ∈ [0.5, 2]` and mean bump `R > 0.3` on post-burn-in
frames. If any speed fails, Stage 1 is a **MODEL BUG** even if train
or held-out TE looks acceptable. Also report (descriptive only) the
same five speeds after a GCaMP6f kernel.

**Official Stage 1 gate (held-out Dark EB, fly-level means, selected
parameters, once):** `gain_slope ∈ [0.5, 2]` **and** `corr_w > 0`.
Both must pass, **and** the synthetic ω-range check must pass. Train
numbers are reported but are not the official gate.

## 4. Stage 2 — cleanup / stability contrast (only if Stage 1 passes)

Keep the imposed `Δθ = p · ω · Δt` rotation on the EPG bump
(amplitude preserved on those units) and the Stage 1 calcium kernel.
Recurrent `W` is replaced by a connectome arm. `p` is **frozen at the
Stage 1 winner** (rotation polarity is a tracking convention, not a
wiring claim). `τ_n` and `j_scale` are re-selected per arm on train
Dark EB, seed 0 only, from the same `τ_n` / `j_scale` grids, by the
Stage 2 selection rule below. Then evaluate seeds `0..7` once on
held-out Dark EB.

Graphs and sign prior: same as v3. Compass core in
`compass_fit/data/{male,female}_compass_prob.npz`. Rebuild signed
weights with:

- acetylcholine: `+confidence`
- GABA: `−confidence`
- glutamate: `−0.5 · confidence`
- dopamine, serotonin, octopamine, other: `0`

Edge weight `w = count · sign[pre]`, `W[post, pre] = w`, then
spectral-radius scale to `ρ = 0.95`, then multiply by the arm’s
selected `j_scale`. Unsigned arm uses `count` only, then the same
radius scale and `j_scale`. RNG: `default_rng(20261113 + seed)`.
Bias `b ~ Unif(−0.1, 0.1)` per unit, drawn per seed, all arms.

Official arms (no ER arm):

- `REAL_SIGNED` — confidence-weighted prior above
- `REAL_UNSIGNED` — unsigned counts
- `DEG` — degree-preserving rewire of signed edges (v1 `deg`), then
  radius scale
- `RANDSIGN` — keep counts and endpoints; assign each neuron an
  independent sign, `P(inhibitory) =` the fraction of neurons with
  prior sign `< 0`, then `w = count · sign[pre]`, then radius scale

Rotation on the connectome: interpolate the current EPG (and EPGt
with finite `φ`) profile by `−Δθ` as in Stage 1, write it back only
onto those units, preserve the sum of their nonnegative amplitudes,
then apply cleanup `x ← (1−α) x + α tanh(W x + b)` to the full
state. Initial bump: same INIT_TYPES as v3, `0.8 · max(0, cos(φ−θ0))`
on units with finite `φ`.

Primary circuit: **male** (MaleCNS). Female FlyWire v783 is a locked
robustness check and cannot alone declare a win or overturn a male
loss.

### Stage 2 train selection (per arm, seed 0, not by tracking)

Among grid points with `corr_w > 0` and `R_mean > 0.15`, minimize
train fly-mean `Q = drift_dark / max(R_mean, 0.05)`. Ties: smaller
`τ_n`, then `j_scale` closer to 1. If no point meets the thresholds,
minimize `Q` anyway (that arm may later fail the pathology clause).
Do **not** select on `gain_slope`.

### Official Stage 2 primary endpoint

Male, held-out flies, seed-mean:

`Q = drift_dark / max(R_mean, 0.05)`  (lower is better: less dark
drift per unit bump amplitude).

Win (all required):

1. Stage 1 official gate and synthetic ω-range check passed.
2. `Q(REAL_SIGNED)` is smaller than `Q` of each of the three
   controls with a paired bootstrap over the 7 held-out flies
   (`n=1000`, seed 20261113), two-sided interval at
   `1 − 0.05/3` for `Q_control − Q_signed` lying entirely above 0
   (Bonferroni `α = 0.05/3`).
3. Pathology clause: seed-mean held-out `R_mean` for `REAL_SIGNED`
   is `> 0.15`, and the locked noise probe (below) for
   `REAL_SIGNED` at `ω = 0` has mean `R > 0.15`. If either fails,
   `REAL_SIGNED` cannot win.

`gain_slope` and `corr_w` are descriptive in Stage 2 and cannot
overturn a primary loss or create a win.

### Locked noise-robustness probe (reported; pathology as above)

For the Stage 1 selected ring (descriptive) and for each Stage 2
arm × seed: 20 s, `dt = 0.092` s, burn-in 3 s, initial θ=0.
Each step, after rotation and amplitude preserve, add
`σ · N(0, 1)` to every unit, `σ = 0.25` locked, then cleanup.
RNG `default_rng(20261113 + 1009 · seed + c)` with `c=0` for
`ω=0` and `c=1` for `ω=1` rad/s (Stage 1 ring uses seed 0).
Report post-burn-in mean `R` and RMS of ω_bump. This probe is
not a second primary endpoint except for the `R > 0.15` clause
on `REAL_SIGNED` at `ω=0`.

One locked shot. No post-hoc grid, split, prior, or metric change
after seeing held-out model numbers.

## 5. Compute and files

Do not touch live JARVIS (ports 8099/8107), ngrok, or the watchdog.
Do not write into `malecns/` or alter frozen v1/v2/v3 results. Run
at `nice 19`. If a timed smoke implies official wall time above
~1 hour CPU, stop and package for Kaggle instead of starting the
official local run.

| path | what |
|------|------|
| `v4/PREREG.md` / `PREREG.freeze` / `PREREG.frozen.md` | this plan, hash, timestamp |
| `v4/run_experiment_v4.py` | train selection, Stage 1 gate, optional Stage 2 |
| `v4/out/` | metrics, chosen parameters, logs |
| `v4/RESULTS.md` | written after the official run |

Source data stay in `compass_fit/data/` and are not copied.

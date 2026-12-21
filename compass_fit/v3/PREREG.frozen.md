# PREREGISTRATION: Compass v3 (EB-only hand-built ring, then signed wiring)

New locked experiment, not an amendment of v2 parameters. v1 `RESULTS.md`
and v2 `RESULTS_v2.md` are left unchanged. This file lives in
`/workspace/flybrain/compass_fit/v3/` and is frozen (SHA-256 + timestamp
in `PREREG.freeze`, copy in `PREREG.frozen.md`) **before** any v3 model
is fit or scored on Turner-Evans traces, including the train split of
the official run. Exploratory descriptors used to *choose this plan*
are in `/workspace/flybrain/data_sources/STUDY.md` and were computed
before this freeze; they are not official results.

Date stamps use America/New_York.

## 0. Why the gate metric changes (decided before any v3 run)

v2’s sanity gate used `gain = mean(|ω_bump|) / mean(|ω_fly|)` on Dark
turning frames (`|ω_fly| > 30 deg/s`). The v2 hand-built ring failed
that gate (train Dark fly-mean gain 0.29 vs required [0.5, 2]; see
`compass_fit/RESULTS_v2.md`).

The exploratory study (`data_sources/STUDY.md`, `turner_evans_2017/extracts/`)
recomputed descriptors on the existing `PEN1data.pkl` traces **before
this v3 plan was frozen**. That study mixed train and test flies and
did not fit a v3 model or choose parameters on the held-out split. It
is used only to justify the metric and geometry below, not to set
held-out scores. Official v3 evaluation uses the pre-registered v1
fly split and does not retune the gate after looking at model numbers.

Findings that change the gate, locked now:

1. **Estimator.** The absolute-ratio gain is inflated by imaging
   jitter (exploratory EB Dark mean ratio ~2.56, higher still for
   GCaMP6f than jRGECO1a). The no-intercept regression
   `gain_slope = (ω_bump · ω_fly) / (ω_fly · ω_fly)` on the same
   turning frames is ~0.53 in EB Dark and does not blow up with
   high-frequency bump noise. v3 therefore replaces the official
   gate estimator with `gain_slope`, and also requires mean
   `corr_w > 0`. The allowed **window** stays `[0.5, 2]` (same
   bounds as v2). The window is not moved to hug the exploratory
   0.53 figure.
2. **Compartment.** PEN1-PB population-vector slopes are often
   negative in the exploratory tables, consistent with leftover
   left/right ROI-order error (also visible in official v2 PB
   `corr_w`). v3 official data, fit, and gate are **PEN1-EB only**.
   PB is not used.
3. **Shift size.** Exploratory EB Dark PEN−EPG offsets are about
   ±7°, not one 45° EB column. v3’s hand-built shift is a continuous
   angle ψ on a grid around 7°, not v2’s 2-bin (45°) roll.
4. **Delay / kernel.** Observed raw delays are 0–90 ms, shorter than
   the indicator τ (GCaMP6f ≈ 0.577 s, jRGECO1a ≈ 0.721 s). v3 uses
   the same calcium kernels as v1/v2 and does **not** add an extra
   fitted delay. Model rates are filtered before PVA.

## 1. Question

Stage 1. Can a hand-built EPG ring, with an initial bump, a fitted
near-7° P-EN-like shift, and the locked calcium kernel, track walking
angular velocity in darkness on held-out PEN1-EB flies with
`gain_slope ∈ [0.5, 2]` and mean `corr_w > 0`?

Stage 2 (run only if Stage 1’s official held-out gate passes). Given
that working drive, do confidence-weighted **real** MaleCNS / FlyWire
v783 recurrent weights track held-out Dark EB bumps more like the
data than unsigned, degree-preserving rewired, or random-sign
controls?

If Stage 1 fails, stop. Report a **MODEL BUG**, not a wiring result.
Do not run Stage 2.

## 2. Data, split, kernels, decode (kept from v1 except as stated)

- Turner-Evans 2017 `PEN1data.pkl`, CC BY 4.0, same channel map,
  trial cleaning, trim (3 s), alignment (first 10 s of the first
  Dark trial of that fly; excluded from metrics), turning rule
  (`|ω_fly| > 30 deg/s`, ≥20 turning frames), PVA, and indicator
  half-lives as in `compass_fit/scripts/run_experiment.py` and
  `PREREG.md` §1–3. Calcium filter unchanged.
- **Official subset:** condition Dark, region **PEN1-EB** only.
  PEN1-PB and 1×/2× and DANDI:000289 are not in the v3 fit, gate,
  or Stage 2 primary/robustness scores (they may be mentioned
  only as already-published context).
- Fly split, unchanged from v1 `TE_SPLIT` for PEN1-EB:

  Train (12): Fly 8, 9, 10, 11, 12, 7, 4, 5, 6, 13, 14, 15.

  Held-out test (7): Fly 16, 17, 18, 19, 3, 1, 2.

  Fitting and model selection use **train Dark EB** only. Held-out
  Dark EB is touched once after selection.

- Official trial metrics (fly means after the usual inclusion):
  `gain_slope` (defined above), `corr_w` (Pearson of ω_bump and
  ω_fly on turning frames), delay (same lag search as v1, 0–1 s),
  `τ_amp`, `RMS_ω`, and the old ratio `gain` as a **descriptive**
  column only. Drift in the dark (`mean |ω_bump|` on non-turning
  included frames) is descriptive.

## 3. Stage 1 — hand-built ring

16 units at `φ_k = 2π k / 16`. Recurrence, frozen (same values as
the v2 ring, never refit on TE data):

`W_ij = 2.5 · exp((cos(φ_i−φ_j) − 1)/0.5) − 0.8`.

No random bias. Initial state at the first frame:
`x_i = 0.8 · max(0, cos(φ_i − θ0))` with `θ0` the first finite ball
angle of the trial. Visual cue input is zero in Dark.

State update at the trial Δt, `α = 1 − exp(−Δt / τ_n)`:

`x ← (1−α) x + α tanh(W x + I_shift)`.

Shift current, continuous angle ψ, polarity `p ∈ {+1, −1}`,
`ω` in rad/s (NaN → 0):

`L = max(p · ω, 0)`, `R = max(−p · ω, 0)`,

`I = g_ω · ( L · roll_frac(a, +ψ) + R · roll_frac(a, −ψ) )`,

where `a = max(x, 0)` and `roll_frac` is linear interpolation
between integer circular rolls, with a +1-bin roll equal to
`+2π/16`. Decode PVA from the calcium-filtered 16-unit state,
using that trial’s EPG indicator kernel.

Train grid (all combinations, seed-free ring; no continuous
optimizer):

- `ψ ∈ {4°, 7°, 10°, 15°}`
- `τ_n ∈ {0.05, 0.15, 0.30, 0.60}` s
- `g_ω ∈ {1, 2, 4, 8, 16, 32}`
- `p ∈ {+1, −1}`

Selection on **train** Dark EB fly-level means:

1. Prefer grid points with `gain_slope ∈ [0.5, 2]` and `corr_w > 0`.
2. Among those, maximize `corr_w`; ties: smaller
   `|gain_slope − gain_slope_data|` (train data fly-mean), then
   smaller `|g_ω|`, then smaller `τ_n`, then `|ψ − 7°|`, then `p = +1`.
3. If no point meets (1), pick the point minimizing the distance of
   `gain_slope` to the interval [0.5, 2], then maximizing `corr_w`,
   with the same remaining ties. That choice may fail the official
   gate; it is not retuned after seeing test.

After selection, and still before looking at held-out model numbers,
run a synthetic check with the **selected** parameters: 20 s,
`ω = +1` rad/s, `dt = 0.092` s, no calcium, burn-in 3 s. Require
rate-PVA `gain_slope ∈ [0.5, 2]` and mean bump `R > 0.3`. If this
fails, Stage 1 is a model bug even if train TE looks acceptable.

**Official Stage 1 gate (held-out Dark EB, fly-level means, selected
parameters, once):** `gain_slope ∈ [0.5, 2]` **and** `corr_w > 0`.
Both must pass. Train and synthetic numbers are reported but are
not the official gate.

## 4. Stage 2 — wiring contrast (only if the official Stage 1 gate passes)

Keep the Stage 1 initial bump, calcium kernel, and shift formula,
with **ψ frozen at the Stage 1 winner**. Recurrent `W` is replaced
by a connectome arm. `τ_n`, `g_ω`, and `p` are re-selected per arm
on train Dark EB, seed 0 only, from the same `τ_n` / `g_ω` / `p`
grid as Stage 1, with the same selection rule (ψ fixed). Then
evaluate seeds `0..7` once on held-out Dark EB.

Graphs: compass core already exported in
`compass_fit/data/{male,female}_compass_prob.npz` (same neurons,
edges, counts, anatomy `φ`, and NT labels/confidences as v2).
v3 **rebuilds signed weights** with a locked prior, not the stored
`W_signed` / `w_signed` (those used a −1 glutamate prior):

- acetylcholine: `+confidence`
- GABA: `−confidence`
- glutamate: `−0.5 · confidence`
- dopamine, serotonin, octopamine, other: `0`

Edge weight `w = count · sign[pre]`, `W[post, pre] = w`, then
spectral-radius scale to `ρ = 0.95`. Unsigned arm uses `count`
only, then the same radius scale. RNG: `default_rng(20261113 + seed)`.
Bias `b ~ Unif(−0.1, 0.1)` per unit, drawn per seed, all arms.

Official arms (no ER arm in v3):

- `REAL_SIGNED` — confidence-weighted prior above
- `REAL_UNSIGNED` — unsigned counts
- `DEG` — degree-preserving rewire of signed edges (same algorithm
  as v1 `deg`), then radius scale
- `RANDSIGN` — keep counts and endpoints; assign each neuron an
  independent sign, `P(inhibitory) =` the fraction of neurons with
  prior sign `< 0`, then `w = count · sign[pre]`, then radius scale

Shift current on the connectome uses anatomy `φ` of EPG/EPGt units
with finite `φ`: interpolate the current EPG `a(φ)` profile to
`φ ± ψ` (periodic linear interpolation) and inject only into those
EPG units. Same `L, R, g_ω, p` as Stage 1’s formula.

Primary circuit: **male** (MaleCNS). Female FlyWire v783 is a
locked robustness check and cannot alone declare a win or overturn
a male loss.

Primary endpoint, male, held-out flies, seed-mean:
`E = mean |gain_slope_model − gain_slope_data|`.

Win (all required): Stage 1 official gate passed; `E(REAL_SIGNED)`
is smaller than `E` of each of the three controls with a paired
bootstrap over the 7 held-out flies (`n=1000`, seed 20261113),
two-sided 95% interval for `E_control − E_signed` excluding 0
after Bonferroni `α = 0.05/3` (equivalently, each comparison’s
interval at `1 − 0.05/3` must lie above 0); and the signed model
is not an order of magnitude off the data on held-out
`gain_slope` or `RMS_ω` (same spirit as v1 §6). Secondary
(`corr_w`, delay, `τ_amp`) cannot overturn a primary loss.

One locked shot. No post-hoc grid, split, prior, or metric change
after seeing held-out model numbers.

## 5. Compute and files

Do not touch live JARVIS (ports 8099/8107), ngrok, or the watchdog.
Do not write into `malecns/` or alter frozen v1/v2 / activity_validation
results. Run at `nice 19`. If a timed smoke implies official wall
time above ~1 hour CPU, stop and package for Kaggle instead of
starting the official local run.

| path | what |
|------|------|
| `v3/PREREG.md` / `PREREG.freeze` / `PREREG.frozen.md` | this plan, hash, timestamp |
| `v3/run_experiment_v3.py` | train selection, Stage 1 gate, optional Stage 2 |
| `v3/out/` | metrics, chosen parameters, logs |
| `v3/RESULTS.md` | written after the official run |

Source data stay in `compass_fit/data/` and are not copied.

# PREREGISTRATION: Compass bump update in darkness (P-EN ω drive + NT-probability signs)

Frozen before any model-vs-data metric is computed and before any parameter is fit.
Experiment folder: `/workspace/flybrain/compass_fit/`
Date (local, America/New_York): stamped in `PREREG.freeze` at freeze time.

This is a new experiment, not a retuning of
`/workspace/flybrain/activity_validation/` (freeze
`c2a719190748f17aa3ea7d2c013604cbdb136c5595a6a42af6bbd03bea5ab24b`).
That earlier comparison is left unchanged. Its official phase-memory metric
saturated, and the models almost froze after cue-off (drift 0.005–0.033 rad/s
vs 3.38 rad/s in DANDI:000289) while bump amplitude decayed ~6× too fast.
The present plan tests a specific fix: angular-velocity input onto P-EN
units, neuron time constants, indicator-specific GCaMP kernels, and
probability-weighted (not hard) synapse signs.

No post-hoc change of the grid, split, inclusion rules, sign rule, kernels,
or metrics after looking at model-vs-data numbers.

## 0. Question

When the fly turns in darkness, does a compass-core model driven by
P-EN-style angular-velocity input, with probability-weighted signs and a
fitted membrane time constant, move and sustain the EPG bump more like the
data than unsigned, shuffled, random-sign, or random-wiring controls?

Primary data: Turner-Evans et al. 2017 two-color EPG/P-EN imaging during
walking in darkness (usable traces with the fly’s own heading on the ball).
Secondary transfer: DANDI:000289 zero-contrast EPG imaging (explicit cue-off,
but no measured fly angular velocity).

## 1. Data used (and not used)

Licenses are recorded in `DATA_LICENSE.md`. Verified 2026-11-12.

### 1.1 Turner-Evans et al. 2017 — usable, downloaded (needed files only)

Paper: eLife 6:e23496, CC BY 4.0, DOI 10.7554/eLife.23496.

Traces: public GitHub repo `DanTurner-Evans/AngularVelocityData` (author-posted
Python pickle `data/PEN1data.pkl`, 96.1 MB). The 470 raw `.mat` files were
not downloaded; the pickle is the author’s conversion of those trials.
eLife supplements 1–2 (`.docx` walking/genotype tables) were downloaded;
they are not traces. No Figshare/DANDI raw-movie deposit for this 2017
paper was found. Simulation code
(`elifesciences-publications/ang_veloc_integr`) is not used as data.

Contents used: two-color ROI traces + `angle` (ball heading, radians in
[−π, π]) + timestamps, conditions Dark / 1x / 2x, regions PEN1-EB (16
wedges) and PEN1-PB (18 glomeruli). 19 EB flies, 14 PB flies, 470 trials.

Channel map, locked from the `colors` field (6f = green / GCaMP6f; jRGECO1a
or filename tag `jRGC1a` = red):

- Driver `37F06` or `8135` (VT8135) → P-EN.
- Driver `60D05` → E-PG.
- So `6fx37F06` + `jRGC1ax60D05` / `jRGECO1ax60D05` means green P-EN,
  red E-PG; `6fx60D05` + `jRGC1ax37F06` / `jRGC1ax8135` is the swap.

Cleaning, locked: drop the trailing `t == 0` padding row that appears in
every trial (angle/position are zero there; timestamps are otherwise
increasing); then require strictly increasing `t` and at least 100 frames
after the §3 trim. Do not drop trials for inconvenient metrics.

### 1.2 DANDI:000289 — usable for cue-off amplitude, not for fly ω

Same five locked contrast-variation sessions as the earlier experiment
(subjects 1, 2, 3, 5, 6; subject 4 excluded by the old completeness rule).
Processed traces already on disk; no movies. The NWB `Position/SpatialSeries`
is the *visual cue* angle, not ball heading. All inspected sessions have
only that behavior series, so fly angular velocity is **not available**.
000289 is therefore used only for bump-amplitude decay (and descriptive
cue-off phase jitter) as a transfer test. It is not used to fit `g_ω`.

### 1.3 DANDI:000727 (Brezovec et al. 2024) — manifest only, not used

Version `0.240106.0043`, CC BY 4.0, OpenAccess, 18 files, 609.568504598 GB,
9 subjects. Metadata and asset manifest saved at
`data/dandi000727_manifest.json`. No NWB or AVI payload is downloaded or
used in this run. Reserved for a later, separately preregistered study.

### 1.4 Neurotransmitter predictions — already local, no Zenodo download

- Male: MaleCNS `body-neurotransmitters-male-cns-v1.0.feather`, joined to
  the CX snapshot by `bodyId`. Fields used: `predicted_nt`,
  `predicted_nt_confidence`. (Per-transmitter full probability vectors are
  not in this table; see the sign rule in §4.2.)
- Female: FlyWire `ann.tsv` columns `top_nt`, `top_nt_conf`, and `side`,
  joined to `load_cx()` root IDs. The Eckstein/Zenodo and FlyWire v783
  releases were not re-downloaded because these probabilities are already
  present locally.

## 2. Train / test split (locked, by fly, not by trial)

Within each Turner-Evans region (PEN1-EB, PEN1-PB), sort flies by
`(date, fly number)` and assign the first `floor(2n/3)` flies to **train**
and the rest to **held-out test**.

PEN1-EB (19 flies; 12 train, 7 test):

- Train: Fly 8, 9, 10, 11, 12, 7, 4, 5, 6, 13, 14, 15
  (dates 20160423–20160504).
- Test: Fly 16, 17, 18, 19, 3, 1, 2
  (dates 20160504–20170114).

PEN1-PB (14 flies; 9 train, 5 test):

- Train: Fly 6, 7, 8, 1, 2, 3, 4, 5, 13
  (dates 20160621–20160907).
- Test: Fly 14, 9, 10, 11, 12
  (dates 20160907–20160908).

DANDI:000289: subjects 1, 2, 3 are available as a secondary train check for
amplitude decay only; subjects 5, 6 are held out. Parameters that involve
ω (`g_ω`, polarity) are **never** fit on 000289. Membrane τ_n is chosen
from the joint training loss in §6, which includes 000289 train τ_amp but
does not include a 000289 ω term.

Fitting and model selection use **Dark** trials of train flies (plus 000289
train τ_amp). Held-out Dark trials (and 000289 subjects 5, 6) are touched
once, after the grid choice is frozen. 1x / 2x trials are descriptive
only and are not in the official loss or the official verdict.

## 3. Data metrics (applied identically to model EPG readouts)

### 3.1 Timing, trim, heading, and calcium channels

ω_fly(t) = `angle(exp(i Δθ)) / Δt` from the trial’s `angle` column, after
the t=0 drop. Use each trial’s own median Δt (bimodal in this set: ≈0.092 s
or ≈0.167 s). Do not resample onto a shared grid for the *data* metrics;
when the model is compared, it is stepped at that same trial Δt.

Trim, every trial: drop the first 3.0 s. Per fly, the first 10.0 s of the
first Dark trial is an alignment window only (circular PVA offset, and for
PB a left/right half flip). That window is excluded from every reported
metric. If the first Dark trial is shorter than 13 s, use the next Dark
trial for alignment and still exclude its first 10 s from metrics.

EPG / P-EN traces: the mapped color channel, no further baseline
correction (values in the pickle are already the author’s ΔF/F-like ratios).

### 3.2 Bump decoder

- **EB (16 ROIs):** preferred angles `φ_k = 2π k / 16` in the given ROI
  index order. PVA phase `θ = angle(Σ max(f_k,0) exp(i φ_k))`, amplitude
  `R = |Σ max(f_k,0) exp(i φ_k)| / (Σ max(f_k,0) + ε)`.
- **PB (18 ROIs):** split into halves at the midpoint (ROIs 0–8 and 9–17).
  Each half is one cycle with equally spaced angles. Choose whether to
  reverse the second half, and one circular offset, so the two halves agree
  in the alignment window (same rule as the earlier activity_validation
  prereg). Combined `θ` and `R` as in that prereg. Freeze the flip+offset
  for the fly.

A single circular offset `ψ` per fly aligns `θ` to ball angle in the
alignment window (`ψ = angle(E exp(i(θ_ball − θ_pva)))`). Metrics that
compare ω use derivatives, so a constant ψ cancels; ψ is still applied
before reporting phase traces.

### 3.3 Official metrics

Turning frames: `|ω_fly| > 30 deg/s = π/6 rad/s`. A turn onset is a rising
threshold crossing that stays above threshold for at least 0.2 s.

1. **Bump update during turns in darkness (primary).** On Dark turning
   frames, `RMS_ω = sqrt(mean((ω_bump − ω_fly)^2))` in rad/s, where
   `ω_bump` is the circular derivative of PVA phase. Also report, as
   secondary companions, Pearson correlation of `(ω_bump, ω_fly)` on those
   frames and `gain = mean(|ω_bump|) / mean(|ω_fly|)`. A trial with fewer
   than 20 turning frames is excluded from this metric (and from delay).
   This is *not* the earlier all-frame phase-jitter “drift” number.

2. **Turn-onset-to-bump-movement delay.** On Dark trials, the lag
   `λ ∈ {0, Δt, …, 1.0 s}` that maximizes Pearson corr(`ω_bump(t)`,
   `ω_fly(t−λ)`) computed on turning frames of that trial (require ≥20
   overlapping samples). Positive λ means the bump trails the fly.
   Session/fly-level delay is the median over included trials.

3. **Bump amplitude decay.** ACF time constant of `R(t)` as in the earlier
   prereg (Pearson ACF, first 1/e crossing, cap 5.0 s, flag if censored),
   computed on Dark trials after trims (Turner-Evans) and on zero-contrast
   segments after trims (000289). 000289 decoding stays exactly as in
   `activity_validation/PREREG.md` §3.1–3.2 (PB midline, GCaMP7f traces).

## 4. Models

### 4.1 Circuit (compass core, not the full CX reservoir)

Units with type in
`{EPG, EPGt, PEG, Delta7, PEN_a(PEN1), PEN_b(PEN2)}` (exact strings),
induced subgraph of the sex-matched CX connectome.

- Male: snapshot of MaleCNS v1.0 CX (`activity_validation/connectome_snapshots/`
  or an export built from the same read-only tables). N ≈ 152.
- Female: FlyWire CX via `flybrain_reservoir.load_cx` + `fly_cx_types.npz`.
  N ≈ 155.

The full CX reservoir (N ≈ 2900) is **not** run in this experiment (too
heavy for a grid fit; the P-EN shift mechanism is defined on this core).
Existing `LEAK` / `RHO` defaults are not reused: leak is set from the
fitted τ_n (see §4.4), and `RHO = 0.95` spectral-radius scaling is kept.

Preferred angles of EPG and PEN units: unsigned symmetrized Laplacian of
this compass subgraph, `φ = atan2(v3, v2)`, same rule as
`activity_validation/PREREG.md` §4.2. Angles stay glued to neuron identity
under DEG / ER / random-sign (those arms shuffle wiring or signs, not
identities).

PEN side: male `somaSide` (`L`/`R`); female `ann.tsv` `side`
(`left`/`right`). `L`/`left` get ω-channel 0; `R`/`right` get channel 1.

### 4.2 Probability-weighted signs (not hard labels)

For a presynaptic neuron with top predicted transmitter `ℓ` and confidence
`c ∈ [0,1]`:

- If `ℓ` is `gaba` or `glutamate` (case-insensitive): `p_inh = c`,
  `p_exc = 0`, `p_other = 1−c`.
- If `ℓ` is `acetylcholine`, `dopamine`, `serotonin`, or `octopamine`:
  `p_exc = c`, `p_inh = 0`, `p_other = 1−c`.
- If `ℓ` is missing, `unclear`, or anything else: `p_exc = p_inh = 0`,
  `p_other = 1`.

Expected sign `s = p_exc · (+1) + p_inh · (−1) + p_other · 0`.
Edge weight = synapse count (male) or raw `Connectivity` (female) times
the *presynaptic* `s`. This shrinks low-confidence or unknown neurons
toward zero instead of forcing ±1. Glutamate is treated as inhibitory
here, following the previous MaleCNS Dale rule, but the confidence
weight keeps the uncertainty (male Delta7 `c ≈ 0.64`, not 1).

Female signed weights therefore do **not** use the hard
`Excitatory x Connectivity` column for the REAL-signed arm.
Unsigned arms use absolute synapse counts.

After building each arm’s matrix, scale to spectral radius `RHO = 0.95`
(`to_matrix` / equivalent).

### 4.3 Arms (all five are official)

1. **REAL signed** — anatomy + probability-weighted signs (§4.2).
2. **REAL unsigned** — same edges and counts, all signs set to +1 before
   radius scaling.
3. **DEG shuffle** — `flybrain_reservoir.deg` applied to the REAL-signed
   edge list (rewire targets, keep signed weights), then radius scaling.
4. **ER** — `flybrain_reservoir.er` with the same N, edge count, and signed
   weight multiset, then radius scaling.
5. **Random-sign control** — REAL unsigned magnitudes; independent random
   Dale sign per presynaptic neuron, `P(s = −1)` equal to the REAL-signed
   fraction of neurons with `s < 0`. Signs are ±1 (not shrunk), so this
   arm tests random polarity rather than confidence shrinkage.

Seeds `s = 0..7`. `rng = numpy.random.default_rng(20261112 + s)` builds
DEG, ER, random signs, and the bias vector. REAL signed and unsigned
`W` are deterministic; they still get a per-seed bias.
`b ~ Unif(−0.1, 0.1)` as in the reservoir code.

Male and female cores are both run. The **primary confirmatory contrast**
is male REAL signed vs the other four male arms (MaleCNS NT is body-level
and native to that graph). Female is a locked robustness check with the
same metrics and the same grid rule, not a second official “discovery”
claim.

### 4.4 Dynamics, P-EN ω input, and calcium kernels

State update at the trial’s Δt:

`x ← (1−α) x + α tanh(W x + Win_pen u_ω + Win_epg u_cue + b)`,
`α = 1 − exp(−Δt / τ_n)`.

Angular-velocity input (Dark and all TE conditions):

`u_ω = g_ω · ( max(p · ω_fly, 0), max(−p · ω_fly, 0) )`

with polarity `p ∈ {+1, −1}` selected on train. `Win_pen` is 1 on channel 0
for left PEN, 1 on channel 1 for right PEN, 0 elsewhere. No extra
hand-built angular shift is added on top of REAL anatomy; the connectome
is what implements the P-EN ↔ EPG offset. DEG/ER inherit PEN identities
but not the anatomical shift — that is part of the contrast.

Visual cue input is zero in Dark. For 000289 (transfer, ω_fly := 0):
`u_cue = A(c) (cos θ_cue, sin θ_cue)` onto EPG units only, with the same
unfitted contrast map as the earlier prereg, `A(3)=1`, `A(2)=1/3`,
`A(1)=0`, and `g_cue` fixed at 0.5 (not fit). 1x/2x descriptive runs use
the ball angle as a stand-in cue with amplitude 1 (1x) or 1 (2x; the
2x gain is already in the displayed stripe, not in our u), but those
runs are not official.

Calcium observation, **frozen, not fit**, causal exponential on
`max(x,0)` with `α_Ca = 1 − exp(−Δt / τ_Ca)` and
`τ_Ca = t_{1/2} / ln 2`. Indicator is the channel being compared
(EPG channel for the official bump):

- GCaMP6f: `t_{1/2} = 400 ms` (10-AP-scale proxy; Chen et al. 2013,
  Nature 499:295–300). Frozen even if a table lookup would prefer 380–550 ms.
- jRGECO1a: `t_{1/2} = 500 ms` (10-AP-scale proxy; Dana et al. 2016,
  eLife 5:e12727).
- GCaMP7f (000289 only): `t_{1/2} = 520 ms`, `τ_Ca = 0.750 s`, same
  number as the earlier prereg (Dana et al. 2019, Supp. Table 1).

Decode model bump from filtered EPG units with anatomy-derived `φ_i`
(single ring). These kernels are filters of model rate, not a claim that
culture 10-AP kinetics equal in-vivo neuropil fluorescence.

## 5. Fitting (train only) and locked grid

Fit each arm independently, **seed 0 only**, on the training Dark trials
(and the 000289 train τ_amp term). Then freeze those parameters and
evaluate seeds 0–7 on the held-out set once.

Grid (all combinations, 32 points):

- `τ_n ∈ {0.05, 0.15, 0.30, 0.60}` seconds
- `|g_ω| ∈ {0.5, 1.0, 2.0, 4.0}` (the official signed arm and controls
  always include a nonzero |g_ω|; a frozen `g_ω = 0` reference is also
  run once per arm with `τ_n` taken from that arm’s winning grid point,
  as a descriptive “no ω drive” check, not as a 5th official competitor)
- `p ∈ {+1, −1}`

Train loss, computed on fly-level means of included train Dark trials:

`L = |RMS_ω,model − RMS_ω,data| / sd_data(RMS_ω)
   + |τamp,model − τamp,data| / sd_data(τamp)
   + |λ_model − λ_data| / sd_data(λ)`

Standard deviations are over **train data flies only** (TE Dark), fixed
before any model loss is ranked. If a data sd is 0, that term is dropped
and the event is logged. Add the 000289 train term
`|τamp,model − τamp,data| / sd_data,000289(τamp)` to `L` with weight 1
(same units of data-sd). If 000289 train sd is undefined (n=3, still
compute the sample sd; if 0, drop).

The grid point with the lowest `L` wins for that arm. Ties: smaller
`|g_ω|`, then smaller `τ_n`, then `p = +1`.

No other parameters are fit. No continuous optimizer. No peeking at test.

## 6. Official verdict (held-out, after the freeze and the train selection)

Primary endpoint: fly-level `E = mean |RMS_ω,model − RMS_ω,data|` on
held-out TE Dark flies, seed-mean per arm, **male** circuit.
REAL signed “wins” only if `E_signed` is smaller than `E` of each of
unsigned, DEG, ER, and random-sign, and the bootstrap 95% CI (1000
resamples of held-out flies, seed 20261112) on
`E_control − E_signed` lies above 0 for every control.

Secondary (cannot overturn a primary loss; can fail a win): held-out
delay closeness and τ_amp closeness, same `E` recipe; 000289 subjects
5–6 τ_amp transfer; female robustness (same primary recipe, reported
separately).

Pre-registered “do not conclude a fix” cases: metric saturation or
exclusion of most test flies (<20 turning frames); a win that still
leaves `RMS_ω` or `gain` an order of magnitude off the data (a
numerically closer but still frozen bump is not a successful fix);
failed alignment (EPG halves disagree, resultant length < 0.2 in the
alignment window) on a majority of test flies.

Calcium is a filtered proxy. Absolute delays include indicator kinetics.
Verdicts about *relative* arm order are still allowed if the kernel is
the same across arms.

## 7. Compute policy

Prefer a local `nice 19` run if the compass-core grid is small enough
(expected: minutes to a few tens of minutes on one CPU). If a timed
smoke of one grid point implies a wall time above ~45 minutes, do not
start the official run here; package
`/workspace/flybrain/kaggle_upload/compass_fit/` instead (SHA256SUMS +
UPLOAD_README). Do not touch JARVIS (ports 8099/8107), ngrok, or the
ngrok watchdog. Do not write into `/workspace/flybrain/malecns/` or
alter frozen activity_validation results.

## 8. Files

| path | what |
|------|------|
| `PREREG.md` / `PREREG.freeze` / `PREREG.frozen.md` | this plan, hash, timestamp |
| `DATA_LICENSE.md` | licenses and what was downloaded |
| `scripts/prepare_data.py` | compact graphs, sign tables (no model-vs-data metrics) |
| `scripts/run_experiment.py` | train grid, then one-shot held-out eval |
| `data/` | TE pickle, 000727 manifest, exported compass graphs |
| `out/` | metrics, chosen grid, logs, RESULTS.md (after the run) |

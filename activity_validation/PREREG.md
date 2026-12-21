# PREREGISTRATION: EPG bump persistence, fly CX reservoir vs Basnak et al. calcium data

Frozen before any model-vs-data metric was computed.
Experiment folder: `/workspace/flybrain/activity_validation/`
Date (local, America/New_York): to be stamped in `PREREG.freeze` at freeze time.

## 0. Question

Does the temporal “echo” (persistence of the heading bump) of the existing fly central-complex (CX) reservoir, when driven by a heading-like ring input to EPG-type units and then deprived of that cue, resemble real EPG compass-neuron calcium activity more closely under **REAL** wiring than under degree-preserving shuffled (**DEG**) or Erdős–Rényi (**ER**) controls?

Primary contrast: female FlyWire CX REAL vs DEG vs ER, compared to the data.
Secondary: the same comparison using MaleCNS CX wiring. All analyzed imaging sessions are from female flies (see §2), so a male-wiring match would be about circuit motif, not sex-matched recordings.

This is a one-shot, locked comparison. No post-hoc retuning of model parameters, ROI-angle rules, time mapping, or inclusion criteria after looking at model-vs-data numbers.

## 1. Licenses and access (verified 2026-11-12)

- **Primary data:** DANDI:000289, version `0.240801.1040`.
  - Title: Two-photon calcium imaging of EPG cells in Drosophila melanogaster presented with cues of varying reliability.
  - DOI: https://doi.org/10.48324/dandi.000289/0.240801.1040
  - Access: `dandi:OpenAccess`. License: SPDX CC-BY-4.0.
  - Citation: Basnak, Melanie Ailin; Wilson, Rachel (2024) ... DANDI archive.
  - Associated study listed as “Uncertainty and learning in a biological ring attractor” (Basnak et al., in preparation).
  - All 221 assets are female flies, genotype `60D05/GCaMP7f`.
- **Secondary (not used in this run):** DANDI:000727 v0.240106.0043, also OpenAccess, CC-BY-4.0 (Brezovec et al. 2024). Whole-brain locomotion, not EPG-specific; reserved unless 000289 is unusable.

No logins or data-use agreements were required. Only openly licensed files are used.

## 2. Sessions (locked)

We do **not** download raw two-photon movies. Processed ΔF/F traces, timestamps, heading/cue series, trial tables, and ROI masks are streamed with `remfile` (HTTP range reads of the NWB/HDF5 datasets).

Inclusion rule, fixed before metric computation:

1. Restrict to sessions whose `session_description` is exactly (modulo typo-level whitespace): “fly presented with visual cues of varying contrast”.
   These sessions contain an `intervals/trials` table with `cue_contrast` coded as **1 = zero contrast, 2 = low contrast, 3 = high contrast** (NWB trial-column description). Zero contrast is the operational “cue removed” condition.
2. Require a complete ~1200 s recording (fluorescence shape `n_frames >= 11000`). This pre-excludes sub-4 and sub-10 (9446 frames).
3. Take the **five lowest subject IDs** that pass (1)–(2).

Locked sessions:

| subject | path | NWB size on archive | frames | duration | n ROIs (from manifest inspect) |
|--------:|------|--------------------:|-------:|---------:|-------------------------------:|
| 1 | `sub-1/sub-1_ses-20201019T000000_behavior+ophys.nwb` | 8.675 GB | 11020 | 1200 s | 37 |
| 2 | `sub-2/sub-2_ses-20201020T000000_behavior+ophys.nwb` | 8.675 GB | 11020 | 1200 s | 38 |
| 3 | `sub-3/sub-3_ses-20201020T000000_behavior+ophys.nwb` | 8.676 GB | 11020 | 1200 s | 39 |
| 5 | `sub-5/sub-5_ses-20201110T000000_behavior+ophys.nwb` | 8.676 GB | 11020 | 1200 s | 42 |
| 6 | `sub-6/sub-6_ses-20201111T000000_behavior+ophys.nwb` | 8.676 GB | 11020 | 1200 s | 43 |

Subject 4 is skipped by rule (2), not by quality peeking. All five are **evaluation** sessions; none is used to fit a timescale or a model gain.

If a locked session is unreadable or violates the quality rule in §5, replace it with the next-lowest passing subject ID (7, then 8, …) and record the reason. Do not replace a session because its metrics look inconvenient.

Imaging: EPG ΔF/F along the protocerebral-bridge (PB) midline; indicator GCaMP7f; `SpatialSeries` reference frame: “0 means the visual cue is right in front of the fly” (cue azimuth, radians, unwrapped onto [0, 2π)). Timestamps have median Δt = 0.1 s (nominal `imaging_rate` attribute 9.18 Hz is not used).

## 3. Data metrics (applied identically to model readouts)

### 3.1 ROI angles and bump decoder

ROIs are already sampled along the PB midline (`RoiResponseSeries` description: “DF/F associated with each of the coordinates of the PB midline”). Confirm order by sorting on the first principal coordinate of ROI-mask centroids; if the given ROI index order already matches that sort (or its reverse), keep it; otherwise reorder.

Split the ordered ROI chain into **left and right PB halves** at the median of that principal coordinate (the anatomical midpoint). Each half is treated as one full heading cycle:

- Assign equally spaced preferred angles `2π k / n_half`, `k = 0..n_half-1`, in anatomical order from the PB tip toward the midline for the first half.
- The second half may be anatomically reversed relative to the first. **Alignment window (only use):** the first 30 s of the first high-contrast (`cue_contrast == 3`) trial in that session. Choose whether to reverse the second half’s angle order, and a single circular offset, so that the circular mean of `exp(i(φ_right − φ_left))` in the alignment window is closest to 1 (i.e., the two hemispheres agree). Freeze that flip+offset for the rest of the session. **Exclude the alignment window from every reported metric.**

Population-vector bump:

- Let `a_j(t) = max(f_j(t), 0)` be rectified ΔF/F (or rectified model fluorescence-equivalent).
- For each half, `Z_half(t) = Σ_j a_j(t) exp(i φ_j)`, `R_half = |Z_half| / (Σ_j a_j + ε)`, `θ_half = angle(Z_half)`.
- Combined bump phase `θ(t) = angle( exp(i θ_left) + exp(i θ_right) )`.
- Combined amplitude `R(t) = (R_left + R_right) / 2`.

### 3.2 Persistence (autocorrelation time constants)

Computed separately inside each contrast condition, after dropping (a) the alignment window and (b) the first 3 s of every trial (contrast-switch transient). Concatenate the remaining samples of a given contrast *within a session* only for the purpose of estimating that session’s condition-specific time constants (do not concatenate across sessions).

- Amplitude ACF: Pearson autocorrelation of `R(t)` at lags 0, 1, …, L, where L = 5.0 s.
- Phase ACF: real part of the circular autocorrelation `E[ exp(i(θ(t+lag)−θ(t))) ]`.
- **Time constant:** the first lag at which the ACF is ≤ 1/e, linearly interpolated between samples. Report in **seconds** (primary) and in **frames** (lag / 0.1 s). If the ACF never crosses 1/e by 5 s, censor τ at 5 s and flag the estimate as censored.

Primary persistence numbers: `τ_phase` and `τ_amp` during **zero contrast** and, as a control, during **high contrast**.

### 3.3 Drift rate when the cue is removed or unreliable

On the same per-trial trimmed segments:

- Drift rate = RMS of circular phase increments divided by Δt, in rad/s: `sqrt(mean(angle(exp(i(θ_{t+1}−θ_t)))^2)) / Δt`.
- Report for zero, low, and high contrast. The **zero-contrast** drift rate is the “cue removed” measure. High-contrast drift is not a memory measure (the cue is still driving the bump); it is reported only as a check.

### 3.4 Response lag to the cue

On high-contrast segments only (same trims): the lag `λ` in {−2.0, −1.9, …, +2.0} s that maximizes the circular correlation `Re E[ exp(i(θ(t) − θ_cue(t−λ))) ]`. Positive λ means the bump trails the cue. Report λ in seconds and the peak correlation.

(The locked contrast sessions are not the “cue shifted every 5 min” protocol. Lag is therefore defined via cross-correlation, not marked jump trials.)

## 4. Models

### 4.1 Wiring (read-only; copies, no edits to source experiment folders)

- **Female REAL:** `flybrain_reservoir.load_cx()` (FlyWire CX, N = 2875). Used by `malecns/run_compare.py`.
- **Male REAL:** snapshot of `malecns/male_cx_graph.npz` taken before this run into `connectome_snapshots/` (MaleCNS v1.0 CX, N = 2950, signed synapse counts). Do not write into `/workspace/flybrain/malecns/`.
- **DEG and ER:** exactly `flybrain_reservoir.deg` and `flybrain_reservoir.er`, then `to_matrix` spectral-radius scaling with the existing `RHO = 0.95`.
- Dynamics: existing leaky tanh reservoir, `LEAK = 0.5`, `x ← (1−LEAK) x + LEAK tanh(W x + Win u + b)`, sparse `W`. No change to LEAK, RHO, or the sign rule.

EPG-type units:

- Female: `cell_type ∈ {EPG, EPGt}` (51 units; matches `regions/compass/data/fly_cx_types.npz` `epg_mask`, verified aligned to `load_cx` root_id order).
- Male: `types ∈ {EPG, EPGt}` in the snapshot (46 + 4 = 50 units).

### 4.2 Preferred angles (anatomy only, not fit to calcium)

On the REAL unsigned, symmetrized weight graph of the compass subgraph
`{EPG, EPGt, PEG, Delta7, PEN_a(PEN1), PEN_b(PEN2)}` (type strings matched exactly, female `cell_type` / male `types`):

- Build the undirected Laplacian from raw absolute synapse counts (before radius scaling).
- Take the 2nd and 3rd eigenvectors (smallest nonzero Laplacian eigenvalues; if a zero-eigenvalue multiplicity > 1 because of disconnected components, use the largest connected component and drop any EPG units outside it, reporting the count).
- Preferred angle of EPG unit i: `φ_i = atan2(v3_i, v2_i)`.

These angles stay glued to the same neuron indices for DEG and ER (controls shuffle wiring, not EPG identity).

### 4.3 Input and cue removal

Two-dimensional input `u(t) = A(c(t)) · (cos θ_cue(t), sin θ_cue(t))`.
Input weights are a fixed ring onto EPG units only: `Win[i,0] = g cos φ_i`, `Win[i,1] = g sin φ_i`, `g = 0.5`. All other rows of Win are 0.
Bias `b ~ Unif(−0.1, 0.1)` independently per unit, redrawn per seed (same scale as `flybrain_reservoir`).

Contrast-to-amplitude map, **unfitted**: `A(3) = 1`, `A(2) = 1/3`, `A(1) = 0`.
Zero contrast is therefore literal cue removal at the model input. The low-contrast scale is a stated convention, not a fit; the primary contrast (zero vs high, and REAL vs DEG/ER) does not depend on choosing a clever A(2).

Cue angle and contrast are taken from the session’s own timestamps (linear interpolation of cos/sin of cue angle onto the model time grid; contrast held stepwise from the trial table).

### 4.4 Time mapping and calcium observation model (frozen, not fit to these sessions)

- One model step = 0.1 s, the median imaging interval of this dandiset.
- After the reservoir run, pass each EPG unit’s activity through a causal exponential calcium filter
  `c[t] = α x_pos[t] + (1−α) c[t−1]`, with `x_pos = max(x, 0)` and
  `α = 1 − exp(−Δt / τ_Ca)`, `Δt = 0.1 s`,
  `τ_Ca = 0.520 / ln(2) = 0.750 s`.
  Source: jGCaMP7f half-decay after 10 APs in culture, 520 ± 15 ms, Dana et al., Nature Methods 2019, Supplementary Table 1 (https://doi.org/10.1038/s41592-019-0435-6). The NWB indicator field is GCaMP7f. Using the 10-AP (not 1-AP) half-decay is a conservative choice for a sustained population signal; it is still only a proxy.
- Decode bump phase and amplitude from the filtered EPG traces with the same PVA math as §3.1, using the anatomy-derived `φ_i` (single ring, no hemisphere split).

**Explicit caveat, pre-registered:** calcium fluorescence is a temporally filtered proxy for spiking. Any absolute τ in the data includes indicator kinetics, neuropil, and imaging. The model filter accounts for one published number; it does not make the two signals equivalent. If the mapping is too crude for a claim about absolute seconds, we will say so and restrict the verdict to *relative* ordering (REAL vs DEG vs ER vs data).

### 4.5 Seeds

Seeds `s = 0..7`. For each seed, `rng = numpy.random.default_rng(1000 + s)` builds DEG, ER, and the bias vector. REAL `W` is deterministic; it still gets a per-seed bias. Female and male use the same seed integers independently.

## 5. Quality rules and exclusions (pre-data-peek for metrics)

- Session dropped if fluorescence has >10% NaNs, or either PB half has <8 ROIs after the split.
- Trial segment shorter than 10 s after trimming is skipped for that condition.
- No other exclusion. In particular, do not drop a fly because the bump looks weak, except via the formal amplitude report.

## 6. Confirmatory analysis and uncertainty

For each session, condition (zero/low/high), sex, wiring (REAL/DEG/ER), and seed, compute the §3 metrics on data (once per session/condition) and on the model.

**Primary endpoint:** session-level `τ_phase` during **zero contrast**.

Let `τ_data,s` be that value for session s, and `τ_model,s,k` the same for seed k. Seed-mean `τ_model,s = mean_k τ_model,s,k`.

Closeness: `E_wiring = mean_s |τ_model,s − τ_data,s|`.

**Primary question (yes/no plus CIs):** is `E_REAL < E_DEG` and `E_REAL < E_ER` for the female net?

Uncertainty:

- Seed-level: for each wiring, the mean and the 2.5th–97.5th percentiles of seed-wise `mean_s τ_s,k` (and of seed-wise E).
- Session-level bootstrap: 1000 resamples of the 5 sessions with replacement, using seed-mean τ per session; 95% percentile intervals on data means, on E_wiring, and on `E_DEG − E_REAL` and `E_ER − E_REAL`.

Secondary endpoints (same error and CI recipe, not used to change the verdict rule): zero-contrast `τ_amp`, zero-contrast drift rate, high-contrast response lag. Also report high-contrast `τ_phase` as a check (both data and a cue-driven model should be relatively short and cue-locked if the decoder works).

Male wiring is secondary and uses the same tests; a mismatch is not a failed female test.

## 7. What would count as “too arbitrary to conclude”

We will not claim that the REAL circuit “explains” the fly’s memory if any of the following hold:

- High-contrast bump–cue circular correlation in the data is weak (< 0.3 session-mean), suggesting the decoder or cue variable is not tracking a heading bump.
- Absolute zero-contrast τ of even the best wiring differs from the data by more than a factor of two *and* the relative ordering of REAL/DEG/ER is unstable across the two persistence measures (`τ_phase`, `τ_amp`).
- REAL is closer on one measure and farther on the other, with bootstrap CIs on `E_control − E_REAL` that include 0 for the primary endpoint.

In those cases RESULTS.md will say so plainly.

## 8. Software and reproducibility

- Code lives only in this folder. Foreign experiment folders are read-only.
- Analysis is run once after this file is frozen (`PREREG.freeze` contains sha256 and a timestamp).
- Python environment: `activity_validation/.venv` (pynwb/h5py/remfile/numpy/scipy/pandas).
- Randomness: numpy generators as specified; no other seeds.

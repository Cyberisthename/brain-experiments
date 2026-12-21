# PREREGISTRATION: Compass v7 (measurement fix) + CHEMFLY (chemical fly on real FlyWire v783 wiring)

New locked experiment. v1–v6 files untouched. Frozen (SHA-256 of this file, of `run_v7.py`,
`chemfly_model.py`, `build_network.py` and `data/chemfly_net_v783.npz`, plus an America/New_York
timestamp in `PREREG.freeze`; copy in `PREREG.frozen.md`) **before** any v7 or CHEMFLY number is computed
on Turner-Evans (TE) traces, train split included. One shot. No post-hoc tuning. One crash-only fix allowed,
logged with a diff hash. CPU only, nice 19, single-threaded BLAS, 5 worker processes. Live JARVIS
(8099/8107), ngrok and the watchdog are not touched.

## 0. Disclosures (what was seen / decided before the freeze)

- Already seen from v5/v6: TE PEN1-EB Dark fly-mean summaries (train gain_slope 0.517, delay 0.163 s;
  held-out gain_slope 0.560, corr 0.342, delay 0.092 s), v6 kernel-fit table and oracle numbers.
  Exploratory TE extracts (gain/corr per condition incl. 1x/2x) exist on disk. The visual-anchoring
  metric R_off (below) has **not** been computed on TE data before the freeze.
- All CHEMFLY structure was set on wiring + **synthetic constant-ω inputs only** (`dev/*.py`, logs in
  `dev/grid*.txt`), and the full pipeline was crash-tested on fake random trials only
  (`COMPASS_V7_FAKE=1`, output `dev/out_fake/`). Block gains/biases were tuned on the OLD_LABELS arm
  (so they do not favour CHEMFLY) until a bump forms and rotates linearly with ω.
- Pre-freeze synthetic finding (data-free): at spec defaults CHEMFLY's rotation gain collapses at
  ω = 4 rad/s for every c (0.04–0.31) while OLD_LABELS stays ≈ 0.87. The model was **not** changed to
  fix this. Because the user's requested gate is relative to the perfect integrator / real flies, the
  v5/v6 synthetic range check is **reported and used as the first selection key, but is not part of the
  gate** (changed after seeing this synthetic result; disclosed here).
- Not run (decided now): MaleCNS v1 replication (its flat connectome has no per-neuropil split, so the
  PB/EB compartment rule in §3 cannot be applied); 2x closed-loop trials (`angle` may be stripe or ball
  heading in 2x — ambiguous, so not analysed); Dh31 peptide (spec default off); 5-HT (spec default off).

## 1. Data and split (unchanged from v5/v6)

TE 2017 PEN1-EB; same cleaning, trims, alignment, PVA, turning rule (|ω| > 30°/s, ≥ 20 turning frames).
Train flies 8, 9, 10, 11, 12, 7, 4, 5, 6, 13, 14, 15; held-out 16, 17, 18, 19, 3, 1, 2. Dark trials for
P1; held-out **1x closed-loop** trials for P2. Walking speed (glia drive) = |Δ(forward, lateral position)|/Δt,
normalised by the train-dark mean (input statistic only). Metrics: gain_slope (regression of ω_bump on ω_fly
over turning frames), corr_w, delay_s, drift_dark, R_mean; fly means.

## 2. Stage A — v7 measurement model (primary fix)

F(t) = (k_ind ∗ r)(t − d), k_ind(t) ∝ (1 − e^(−t/τ_on)) e^(−t/τ_off) (normalised, steady-state start,
linear-interpolated pure delay d). Applied identically to the perfect integrator and to every model.
Grid: d ∈ {0, 0.04, 0.08, 0.12, 0.16, 0.20} s × τ_on ∈ {0.02, 0.05, 0.10, 0.15} s × τ_off ∈ {0.15, 0.25,
0.40, 0.60, 0.80} s (120 kernels). Fit on **train flies only**: perfect integrator (θ0 + Σ ω_fly Δt,
16-ROI cosine bump A = 0.8); loss = ((gs_o − gs_data)/0.10)² + ((delay_o − delay_data)/0.05)², train fly
means; argmin, ties → smaller (d, τ_on, τ_off). One kernel for all trials and models.

Metric sanity (held-out, all must pass, else METRIC INVALID → P1 gate FAIL, models descriptive):
- S1 perfect integrator: |gs_o − gs_data| ≤ 0.15 and corr_w > 0 (no absolute window).
- S2 shuffled-ω integrator (ω circularly shifted by U[0.2, 0.8]·T, 8 seeds, `default_rng(20261116 + 7919·seed)`,
  scored vs real ω): |mean gs| < 0.20 and every seed gs < 0.5 · gs_o.
- S3 stationary bump: |gs| < 0.20 (undefined slope = 0).
- S4 sign-flipped integrator: gs < 0.

## 3. Stage B — CHEMFLY model (spec `CHEM_MODEL_SPEC.md`, `CHEMISTRY.md` §10)

Wiring: FlyWire v783 proofread connections (female, frozen), families EPG(+EPGt), PEN_a, PEN_b, Delta7,
PEG, EL, all ER types (278 ER cells); edges ≥ 5 synapses after the compartment rule. Structural rules
(wiring-only, decided on synthetic inputs, `build_network.py` / `chemfly_model.py`):
1. Compartment rule: synapses onto PEN_a/PEN_b/PEG inside the EB are excluded (output arbours; TE 2020 SI:
   PB and EB compartments electrically isolated). Without it EPG→PEN is EB-dominated and the PEN shift vanishes.
2. EPG angles: Laplacian embedding of the EPG–EPG subgraph (order around the ring), uniform angles by rank;
   PEN/PEG/Δ7/EL angle = mean angle of their presynaptic EPGs (gives PEN L/R shifts ≈ +50°/−50°).
3. Coarse-graining: cells binned into 16 wedges per family (PEN/PEG split by side); every ring→ring block is
   replaced by its circulant projection, then mirror-symmetrised (block averaged with its L/R mirror,
   reflected in angle). ER cells stay single units; their ring inputs/outputs are spread evenly over wedges.
   Each (post family, pre family) block is row-normalised per receiving unit to a fixed block gain.
4. Rate model, τ_n = 0.05 s, exponential Euler h ≤ τ_n/4; PEN threshold-linear capped at 2, others max(0, tanh);
   velocity enters as PEN input × max(0, 1 ± k·pol·ω) by side (v5 rule).

Chemistry (CHEMFLY defaults = spec §7): fast receptor-specific synapses (ρ = TE 2020 CPM normalised per
gene to the max over EPG/Δ7/PEN2/PEG; ER use R4d low-cell values capped at 2; EL = mean of the four;
PEN_a uses PEN2): ACh→nAChRβ1 (+); Glu→(iGluR − GluClα) so Δ7→EPG ≈ −0.97 and Δ7→PEN ≈ −0.57 (default weak
inhibition); GABA (ER)→Rdl (−); Cl⁻ shunting k_sh = 0.3. **EL = octopamine: no fast synapse**. Slow per-presynaptic
double-exponential gates (θ = 0.2): mAChR-B (Gi, −; EPG brake; 0.2/1.0 s, α 0.5), mAChR-A (+; 0.2/1.0 s, α 0.3),
mGluR (−; Δ7→PEN/PEG; 0.1/1.0 s, α 0.5), GABA-B (−; 0.05/0.6 s, α 0.3). DA field τ_DA = 1 s driven by |ω|,
gain = 1 + α_DA(ρ_Dop1R1 − ρ_Dop1R2)·DA/(DA+1), α_DA 0.5 (PEN Dop1R1 gain; Dop2R excluded by spec choice).
OA field per EL unit τ_OA = 0.5 s, spread to EPG wedges (von Mises, κ = 2); it gates ER→EPG plasticity
dP/dt = −η·OA·r_ER·P + (P0 − P)/τ_W, η = (1/60 s)(1 + DA/(DA+1)), τ_W = 30 min. Glia/adenosine A(t),
τ_A = 120 s driven by walking speed, scales ER→EPG inhibition and EPG output by (1 − 0.2·A·c).
Visual drive (1x only): ER cells (except ER5/ER6) get exp(2(cos(stripe − ψ_j) − 1)), ψ_j ~ U(0, 2π) seeded.
Free parameters fitted on train: pol ∈ {+1, −1} × chemistry scale c ∈ {0.5, 1, 2} (c multiplies all
slow-synapse, plasticity and glia strengths); k is calibrated per (arm, seed, c) on synthetic ω = 1 rad/s so
rate-PVA gain = 1 (v5 rule, bisection). Synthetic range check ω ∈ {0.2, 0.5, 1, 2, 4}: gain ∈ [0.5, 2] and R > 0.3.

Arms (same grid, seeds and budget; seeded arms select (pol, c) on seed-mean train metrics):
| arm | what changes |
|---|---|
| CHEMFLY | full model above |
| OLD_LABELS | EM labels with uniform signs (ACh +1, GABA −1, Glu −0.5 everywhere, EL = GABA), no receptor masks, no slow synapses, no modulators, no plasticity |
| EM_LABELS | EL = GABA fast (Rdl + GABA-B) and no OA (so no gated plasticity); everything else as CHEMFLY |
| SCRAMBLED_RECEPTORS | each gene's ρ permuted across EPG/Δ7/PEN/PEG (4 seeds) |
| SIGN_FLIP | Δ7→EPG and Δ7→PEN signs flipped (harness positive control) |
| D7PEN_PLUS | Δ7→PEN = +0.5·ρ_GluCl excitation (v5 test arm) |
| RANDOM_WIRING | degree-preserving rewiring within each family block at neuron level, before coarse-graining (4 seeds) |
| PARAM_NUISANCE | OLD_LABELS + 6 static gains on random family blocks, scaled by the same c grid (4 seeds) |
| KO_DA, KO_OA, KO_mAChRB, KO_GABAB, KO_mGluR, KO_GLIA | one chemical removed; CHEMFLY's selected (k, pol, c), no refit |
| TIME_SHUFFLED_MOD | DA and glia drives circularly shifted by U[10 s, T − 10 s] per trial; CHEMFLY config |
| CONSTANT_MOD | DA = train-mean |ω|, A = 1, OA spatially uniform; CHEMFLY config |
| NO_VISUAL | (P2 only) ER visual drive off; CHEMFLY config |

Selection (train): key = (synthetic check fails, not in window, distance to window, −corr_w,
|gs − gs_data_train|, |log c|, pol ≠ +1); window = gs ∈ [0.85, 1.15]·gs_oracle_train and corr_w > 0.

## 4. Outcomes

**P1 (primary)**, held-out dark flies, v7 kernel: CHEMFLY fly-mean gain_slope and corr_w; per-fly error
e = |gs_model − gs_data| (seeded arms: seed-mean per fly). For each of the 15 controls (OLD_LABELS,
EM_LABELS, SCRAMBLED_RECEPTORS, SIGN_FLIP, D7PEN_PLUS, RANDOM_WIRING, PARAM_NUISANCE, 6 KOs,
TIME_SHUFFLED_MOD, CONSTANT_MOD): paired bootstrap over the 7 held-out flies of mean(e_ctrl − e_CHEMFLY),
10,000 resamples, seed 20261116, one-sided p = (1 + #{mean ≤ 0})/(1 + 10,000); **Holm–Bonferroni** across
the 15 at α = 0.05. Report mean, 95% CI, raw and Holm p. Perfect-integrator comparison descriptive.

**P2 (secondary)**, held-out 1x closed-loop trials: visual anchoring R_off = |mean exp(i(θ_bump − stripe))|
over non-excluded frames, fly means. Models get a 2×30 s palindromic warm-up of the trial's own stripe
input (plasticity on; scored pass afterwards), EPG noise σ = 0.05 per frame (same seeds for all arms).
Arms CHEMFLY, NO_VISUAL, KO_OA, EM_LABELS, OLD_LABELS; per-fly |R_off_model − R_off_data|, same bootstrap,
Holm across the 4 comparisons. Data dark R_off reported descriptively.

## 5. Success criteria (locked)

- **P1 gate**: metric valid (S1–S4) AND CHEMFLY held-out gs ∈ [0.85, 1.15] × perfect-integrator held-out gs
  AND corr_w > 0.
- **CHEMFLY SUCCESS** iff P1 gate AND CHEMFLY beats (Holm p < 0.05) **OLD_LABELS**, **SCRAMBLED_RECEPTORS**
  and **PARAM_NUISANCE** (not explained by extra parameters alone).
- Other controls are reported with Holm p; SIGN_FLIP is expected to fail (harness check).
- **P2 success** (secondary) iff CHEMFLY beats NO_VISUAL and KO_OA (Holm). Cannot create or overturn P1.

## 6. Files
| path | what |
|---|---|
| `v7/PREREG.md`, `PREREG.freeze`, `PREREG.frozen.md` | plan + hashes + time |
| `v7/build_network.py`, `data/chemfly_net_v783.npz` | frozen wiring extract |
| `v7/chemfly_model.py`, `v7/run_v7.py` | frozen code |
| `v7/out/` | kernel fit, grids, fly means, summary.json, run.log |
| `v7/RESULTS.md` | written after the run |

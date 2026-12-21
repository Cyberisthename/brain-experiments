# Brain-map source pack: what we downloaded and what it means

Exploratory study, 13 November 2026 (America/New_York). **No number here is an official result.** Official locked numbers stay in `compass_fit/RESULTS_v2.md`, `compass_fit/diagnosis/DIAGNOSIS.md`, and `malecns/INSPECTION.md`. Sources are the two user PDFs (identical compass pack `c02a7604…` / `93024f5a…`, plus the activity-review pack `7696fe2c…`).

Disk: started with 60 GB free; used ~2 GB of new data; 58 GB still free (limit was ≤40 GB new and ≥30 GB free). Live JARVIS (ports 8099/8107, ngrok) was not touched. Jobs ran at nice 19.

---

## What was downloaded

| Source | New on disk | License | Notes |
|---|---|---|---|
| FlyWire v783 Zenodo connection tables | **1.10 GB** | CC BY 4.0 | `proofread_connections_783.feather` (16.8 M edges + NT probabilities), root IDs, pre/post neuropil counts. **Not** the 9.5 GB synapse table. |
| Eckstein & Bates 2024 Zenodo | **461 MB** | CC BY 4.0 | Neuron-level NT (`supplemental_data_4.csv`, 29 MB, v783 IDs + confidence) + compressed hemibrain T-bar NT (443 MB) + small GT tables + Synister code. Skipped 7.7 GB / 3.9 GB synapse dumps. |
| Turner-Evans 2017 | **8.6 MB** paper + extracts | CC BY 4.0 | `PEN1data.pkl` (92 MB) was already here and is complete (470 trials). Added the eLife PDF. Extracts in `turner_evans_2017/extracts/`. |
| DANDI:000289 extra traces | **~5.9 MB** traces | CC BY 4.0 | Streamed fluorescence only from 6 open-loop, 1 varying-gain, and 1 closed-loop session. Existing 5 contrast sessions already on box. No 8.7 GB movies. |
| DANDI:000727 (3 flies) | **~46 MB** | CC BY 4.0 | Remote inspect of 67 GB NWBs; kept FicTrac heading/ω (50 Hz, 30 min) + metadata for fly-087, 089, 105. **No volumes.** |
| Dryad hr38 / P1 (99 MB) | **0** (blocked) | CC0 | Landing page read; API 401 / file_stream 403. Not a compass time series anyway. |

Total new payload ≈ **1.6 GB**.

---

## Open problems this was meant to inform

(a) Compass v3 — get a simple ring to pass the Turner-Evans **dark gate** (gain 0.5–2) by fitting PEN gain, time constants, and bump init, then put real wiring back in.

(b) Whether real CX wiring beats random wiring at anything.

(c) The “slow negative modes from inhibition” pattern (signed weights + inhibition → a few slow real-negative spectral modes, ~2× linear memory, worse mixing).

---

## Exploratory findings (5)

### 1. The bump *does* update in the dark in the EB — but the official gain metric is the wrong gate

From all 33 TE flies / 470 trials, using the same channel map, PVA, 30°/s turn threshold, and 3 s trim as `compass_fit`:

- **PEN1-EB, Dark (19 flies):** correlation of bump ω with walking ω is **+0.24**. Regression slope (`gain_slope`) mean **0.53**, median **0.50**, 53% of flies inside [0.5, 2]. Delay ≈ **39 ms**.
- The official v2 metric `mean|ω_bump| / mean|ω_fly|` is much higher (EB Dark mean 2.56; GCaMP6f flies 4.55 vs jRGECO 2.25). That ratio is inflated by imaging noise / bump jitter, not by true integration gain. The v2 hand-built ring failed the gate at 0.29 on that noisy ratio; the data’s **regression** gain is already at the bottom of the allowed window.
- **PEN1-PB** slopes are often *negative* and correlations flip sign. That is almost certainly leftover PB left/right ROI-order error, also visible in official v2 `corr_w` for several PB test flies. **Do not use PB as the primary v3 dark gate until glomeruli are remapped.**
- Travel-ratio “bump travels 18× the fly” is the same jitter artifact. Ignore it.

So: darkness tracking is real in EB, modest (gain_slope ≈ 0.5, not 1), and the v3 sanity gate should be **EB `gain_slope` (or both signals low-passed) in [0.5, 2] plus positive `corr_w`**, not the raw absolute-ratio.

### 2. PEN is a sign-flipping shift, but the offset is smaller than one EB column

CW vs CCW, circular mean of (θ_PEN − θ_EPG), 70.7% of fly×condition means flip sign:

- **EB, Dark:** about **+6.6° vs −6.4°**
- **PB, Dark:** about **+27.6° vs −29.3°** (closer to one PB glomerulus, ~20–22.5°)

Diagnosis of the frozen v1 bump looked for a ±45° (one EB column) anatomical PEN→EPG offset and didn’t find it in the Laplacian embedding. The **activity** also does not show a 45° EB shift. v3 should **fit** this measured offset (and PEN gain / τ) instead of imposing 45°. PEN delay vs walking is ~0 s — PEN does not lag the fly more than EPG does.

### 3. Indicator filtering already explains the observed lag — don’t add a big extra delay

Raw bump-vs-walk delay is **0–90 ms** (EB Dark 39 ms; 1× 71 ms; 2× 88 ms). GCaMP6f τ ≈ 0.577 s and jRGECO1a τ ≈ 0.721 s are much longer, so `delay − τ_Ca` is negative (~ −0.6 s). After accounting for the calcium kernel, neural lag is consistent with **near zero**. Amplitude persistence `τ_amp` is 1.4–2.0 s (includes the indicator). v3 must push model rates through the same GCaMP/jRGECO kernel used in `compass_fit` (`HALF_LIFE` in `run_experiment.py`); do not treat fluorescence decay as neural memory, and do not fit a large extra delay to match the traces.

Bump width (circular std) is broad (~136° in the dark; R_mean ~0.07–0.08). Some of that is the metric; still, do not assume a razor-sharp cosine bump when initializing or scoring.

### 4. Connection-level NT probabilities are now on disk; Delta7 is predicted glutamate, not GABA, and should stay probabilistic

`proofread_connections_783.feather` has per-edge `ach_avg`, `gaba_avg`, `glut_avg`, … This is what the source pack asked for. Stop using the hard `Excitatory` column in `Connectivity_783.parquet`.

Eckstein `supplemental_data_4.csv` (neuron-level, v783 IDs):

| Type | Predicted NT | Mean confidence (`conf_nt_p`) |
|---|---|---|
| EPG (n=50) | acetylcholine, all of them | 0.78 |
| PEG (n=21) | acetylcholine, all of them | 0.79 |
| PEN (n=41+1) | acetylcholine | 0.75 |
| Delta7 (n=40) | **glutamate** (39/40) | **0.52** |
| EL (n=17) | GABA | 0.51 |

On the 155-neuron EPG/PEN/PEG/Delta7 graph built from the new tables (7,214 edges; unsigned radius 362.35, same as the existing female export):

- Probability-weighted signs (ACh +1, GABA −1, **Glu −0.5**, monoamines 0) shrink the raw radius to 213 and, after scaling to 0.95, put two slow **positive** modes at 0.80 and 0.76 (unsigned #2 is only 0.61) plus five real-negative modes around −0.30 to −0.50.
- Delta7→EPG mean expected sign is only **−0.25**, not −1, because Delta7 is glutamatergic at modest confidence. EPG→PEN and PEN→EPG are clearly excitatory (mean sign +0.79 and +0.69). EL→EPG is inhibitory (GABA, mean sign −0.11 to −0.43 depending on the edge set).

This **reproduces the “signed weights + inhibition → slow modes” pattern** without hardening labels. The pattern’s inhibitory half is carried by Delta7 (uncertain Glu) plus EL (GABA). A v3 signed-wiring test should keep those signs as probabilities; a “Glu forced to −1” arm can be a robustness check, not the primary arm.

### 5. Extra activity datasets are ready for later checks, not for the v3 dark gate

- **000289:** open-loop rotation and varying-gain EPG traces are now local (plus the old contrast / zero-contrast sessions). They are GCaMP7f in the **PB**. Useful after PB alignment for visual-drive and gain-condition tests. Naive PVA vs cue without alignment is not trustworthy (several sessions even get a negative slope).
- **000727:** FicTrac heading and ω for three walking females (30 min, 50 Hz). fly-087 is the most turn-rich (56% of time \|ω\| > 30°/s). There are **no EPG ROIs** in the NWB; CX activity would need an atlas-masked stream from a 56 GB volume. Good as a later whole-brain / CX-neuropil check once the ring works, not as the v3 fit set.
- Dryad P1/hr38 is a FISH snapshot, not a bump time series.

---

## What this does *not* yet answer

- We still do not have a passing ring, so we still cannot claim that real CX wiring beats random at compass update (problem b). v2 rankings remain uninterpretable because the sanity gate failed.
- We did not run a new official spectral or reservoir experiment. The v783 signed-spectrum numbers above are a sign-structure check, not a replacement for `malecns/INSPECTION.md`.

---

## Recommended next experiment (now historical — v3 was run and failed Stage 1)

See the 13 November 2026 Dynome update below for the v3 under-track diagnosis and the suggested v4 fix. The locked v3 numbers live in `compass_fit/v3/RESULTS.md`.

### Original v3 plan

**Compass v3, EB-only dark gate, then (and only then) a wiring contrast.**

1. Prereg and freeze before fitting. Primary data: Turner-Evans **PEN1-EB Dark**, fly-level means, same train/test split as v2. PB is diagnostic only until ROI order is fixed.
2. Hand-built ring first (sanity gate), with: (i) a bump initialized and kept alive in the dark, (ii) PEN L/R shift **fit** to the measured ~±7° EB offset (do not force 45°), (iii) PEN gain and neural τ on the train flies, (iv) model rates passed through the existing GCaMP6f / jRGECO1a kernel, (v) scoring on **`gain_slope`** (and `corr_w`, delay) after optional matching low-pass, not `mean|ω_bump|/mean|ω_fly|`.
3. Gate: train Dark EB fly-mean `gain_slope` in **[0.5, 2]** and mean `corr_w` > 0. If the ring fails, stop — no wiring claim.
4. Only if the gate passes: swap in real female FlyWire (and male CNS) weights with **probability-weighted signs** from `proofread_connections_783.feather` / Eckstein supp4 (Glu prior −0.5). Controls: unsigned, degree-preserving rewire, ER, random signs. Same locked test flies, one shot. Secondary: does signed real wiring keep the slow-mode / memory edge from INSPECTION.md once the bump actually moves.

000289 varying-gain / zero-contrast and 000727 FicTrac are hold-out behavioral checks after that, not fit data.


---

## Dynome / source-map update (13 November 2026, America/New_York)

Exploratory only. New user packs: “THE DYNOME” PDF and the 13 Nov practical resource guide, plus Kopell 2014 (PMC4169213, concept paper, not data). No locked or confirmatory test was run. Live JARVIS (8099/8107) was not touched. New downloads stayed well under 10 GB; ~58 GB remained free.

### Availability, source by source

| Source | Time-series status | What we did |
|---|---|---|
| Kopell 2014 “Dynome” | Not a dataset | Concept only. |
| Seelig & Jayaraman 2015 | **Not located** (movies + 20 KB docx only) | Extracted the docx; did not keep movies. |
| Green et al. 2017 | **On request** | Recorded; no contact. |
| Westeinde et al. 2024 (PFL3) | **On request**; code public | Cloned analysis code only. |
| Fisher 2019 (pack unconfirmed; possible Wilson-lab Nature 2019) | **On request** if that paper is the one | Not guessed as confirmed; nothing downloaded. |
| Turner-Evans 2020 two-color / behavior (Figshare, CC BY-NC 4.0) | Open, **1.16 GB + 1.16 GB**, but this box got HTTP 403 | Not on disk. |
| Kim et al. 2019 heading (Figshare) | Open, but 10.75 GB preprocessed + ~1 TB raw; tethered **flight** | Skipped (size / not dark-walking). |
| VFB / FlyWire v783 / Male CNS / hemibrain | Structural, not activity | Already on disk from the earlier wave; FlyBrainLab/datasets cloned (loaders only). |
| Delta7 / ring NT | Predictions already on disk (Eckstein / FlyWire probs) | No new physiology traces located. Direct sign still needs receptor/physiology validation. |
| DANDI:000727 | Already streamed FicTrac only | Still no EPG ROIs. |
| DANDI:001075 (*C. elegans* atlas) | Open, 4.07 TB raw NWB | Downloaded processed summaries only (~11 MB): FunCoNN TSVs, Nature source data, two small OSF zips. Methods benchmark: WT vs unc-31 functional weights correlate only 0.09; 1,071 WT-nonzero pairs vanish in unc-31 — functional sign/strength is not anatomy. **Not fly evidence.** |
| CRCNS fly-1 | Open CC BY 4.0, account required, **1035.7 GB** | Docs moved to `crcns_fly1/`. Recommended first fetch is **31 files, 13.209 GB** (GSB7+GSB5+GSB4 walking GCaMP6F + TDGSB2 contrast; no raw volumes). See `crcns_fly1/RECOMMENDED_SUBSET.txt`. **Now on disk** (13 November 2026, America/New_York); all 31 MD5s matched. Exploratory IC–turning results are in `crcns_fly1/exploratory/` and the 08:36 EST update below. |
| sophie63/FlyLFM | Code only (~1.5 GB notebooks) | README saved; did not clone the notebook tree. |

### Why compass v3 under-tracks (exploratory)

Locked v3 Stage 1 (ψ=15°, τ_n=0.05 s, g_ω=8, p=+1) had held-out gain_slope **0.151** vs a needed [0.5, 2] (data fly-mean 0.53, range 0.27–0.94). The official synthetic check (constant ω=+1 rad/s, no Ca) passed because **that is almost the only speed the ring can track**:

- Constant ω=0.25 rad/s: gain ~0.05 (ring too stiff).
- Constant ω=1 rad/s (~57°/s): gain ~1.02, bump R~0.45.
- Constant ω≥2 rad/s (~115°/s): bump **collapses** (R ~0.02, gain ~0.02–0.07). Additive `g_ω|ω|` current into `tanh` saturates and smears the bump. The locked grid already showed gain *falling* as g_ω went 8→16→32.
- Real TE Dark walking: median turning \|ω\| is 1.24 rad/s (71°/s); **26% of turning frames have \|ω\|≥2**. Fly-mean gain_slope: data 0.533, kinematic rotator+GCaMP 0.283, v3 ring **0.155** (below every fly).

So this is not mainly “input gain capped too low,” “real gain varies across flies,” or Ca filtering alone. The most likely bug is a **narrow operating range**: the ring is stiff at modest ω and destroys the bump on the fast turns that make up a quarter of the walking data.

### Suggested v4 fix (was run officially; see below)

Replace additive current into `tanh` with a **bump-preserving rotation** (rotate the state by ωΔt, then recurrent cleanup / divisive normalization). Do not just raise g_ω. A prereg was frozen and v4 was run the same day; official numbers are in `compass_fit/v4/RESULTS.md` and the 08:36 EST update below. Independent dark-walking traces (CRCNS GSB, Green/Westeinde) stayed out of the v4 fit on TE.

---

## Official v4 + CRCNS subset + remaining user links (13 November 2026, 08:36 EST, America/New_York)

Live JARVIS (8099/8107) was not touched. Disk after this pass: ~45 GB free.

### Compass v4 (official one-shot)

Frozen prereg `compass_fit/v4/PREREG.md`, sha256 `16a9ebc47d0744fe9e50ed408c1217f6cc3ec1d16355471a41c1113744ef84f8`, frozen 2026-11-13 08:17:17 EST. Mechanism: rotate the bump by ωΔt with amplitude preserved, then recurrent cleanup (`j_scale` fit on train only). The imposed rotation partly hard-codes integration, so Stage 2 (if reached) was only allowed to test cleanup/stability, not tracking.

- Train-only pick: τ_n=0.6 s, j_scale=0.5, p=1.
- Synthetic constant-ω (0.2–4 rad/s, no Ca, rate-PVA): all **PASS** (gain_slope 0.95–1.00). That is the bug v3 had, and v4 fixed it on synthetics.
- Held-out Dark EB fly-mean: gain_slope **0.3211**, corr_w **0.6543** (n=7). Official Stage 1 gate (**gain in [0.5, 2] and corr>0**): **FAIL**. Stage 2 was not run. No retune.

So v4 tracks constant ω across the needed range, but still under-tracks real TE Dark walking (better than v3’s 0.151, still short of 0.5). Descriptive held-out R_mean=0.657, delay=0.19 s. Possible remaining issues (not tested officially): Ca filtering vs the gain metric, residual stiffness after cleanup, or a real gain <0.5 in this split — any v5 would need a new frozen prereg.

### CRCNS fly-1 exploratory (downloaded subset)

13.209 GB, 31 files, all MD5s OK, under `crcns_fly1/data/`. Turning-correlated ICs exist (GSB7 max r=0.57, GSB5 0.41, TDGSB2 0.61). No IC has ≥15% mass in the coarse EB disk and |r_turn|≥0.2. Top turning ICs are only ~2% EB / ~9–14% coarse-CX. GSB4’s many huge correlations are **not trusted** (Xk col scale). Light-field maps are not labeled EPG. **Not used for any official compass gate.**

### User-link pass (USER_LINKS.md)

Status tags for every collected link are in `USER_LINKS.md`. Highlights:

- **Open Drosophila Neural Activity Data for Testing** (7696fe2c…pdf): same sources already handled — DANDI:000289 traces on disk (used), DANDI:000727 FicTrac only (used, no EPG ROIs), Dryad P1/social (**request/blocked** 401/403, not downloaded, no contact), Turner-Evans 2017 eLife PEN1 traces already used for v3/v4.
- **Fly Cell Atlas:** downloaded small EBI GXA E-MTAB-10519 marker tables (`flycellatlas/`). 211 GXA-inferred types include Kenyon cells and many optic-lobe neurons, **not** EPG/PEN/Delta7. VFB `vfb_connect` confirmed those compass types (and ER/EL ring types) have **no mapped scRNAseq clusters**, while a Kenyon-cell control query succeeded (Li 2022, Lu 2023, Davie 2018). Cannot constrain EPG/PEN/Delta7 τ or Delta7 sign from FCA as currently annotated on VFB. Science Table S2 / official looms not fetched (Cloudflare / size).
- **NeuroMorpho:** 37,635 Drosophila SWCs; morphology only; API search 404; **not useful** for activity; nothing downloaded.
- **flybrain.app** / github.com/snedea/flybrain: Workday/Kainos demo, **not useful**.
- Nature 2024 FlyWire papers (s41586-024-07558-y, 07686-5) and Current Biology Brezovec (10.1016/j.cub.2023.12.063) are already represented by v783 tables and DANDI:000727. Mammalian portals in the synaptome pack (Allen, MICrONS, OpenNeuro, Human Protein Atlas, etc.) are **not useful** for this fly compass task.

---

## Afternoon chemical-connectome / useful-fly pass (13 November 2026, 10:55 AM EST, America/New_York)

The earlier status tags left 21 unique `useful-fly` links “consulted or worth using, not necessarily downloaded,” plus two fly receptor papers in the Synaptome pack that had only been inventoried. This pass actually opened them (small public pieces only). Details and model constraints: `neurochem/CHEMISTRY.md` §9. New tables: `neurochem/cx_type_nt_peptides.csv`, `neurochem/compass_family_syn_counts.csv`. Paper text under `neurochem/papers_explore/`. Live JARVIS was not touched.

**Newly used, with concrete numbers:** FlyWire v783 family-matrix synapse counts (already on disk, now interpreted with target-specific Delta7 signs); Eckstein `known_nt` vs EM `conf_nt` for ExR / LPsP / P1-9; Sanfilippo 2024 receptor-to-connectome mapping (bioRxiv / PMC10592863 full text); TE 2020 SI Dh31 on ER4d; Westeinde, Dorkenwald, Schlegel, Scheffer, Seelig, and Turner-Evans 2017 open XMLs or the Seelig reprint PDF; the 4 September 2026 flyconnecto.me ecosystem post (the user’s URL was missing a hyphen).

**Explored but blocked or not a dataset:** Kondo 2020 full text (publisher 403; LMU record has no file); Green 2017 journal PDF (reCAPTCHA) and Rockefeller thesis PDF (403) — abstract / thesis landing page used; flybrain.app and github.com/snedea/flybrain re-confirmed as a Kainos Workday demo, not fly data; DANDI external-services docs (methods only). Worm Neuro Atlas and Hansen human receptor-map READMEs were fetched as methods references (not fly measurements). MaleCNS and BANC were not downloaded.

**Headline findings** (exploratory; not official): Delta7 has more v783 synapses onto PEN (2,715) than EPG (1,610), and still more onto PFN/PFL; the stored `signed_weight` treats all of those as weakly inhibitory and should not be used. EM NT calls disagree with literature on ExR3 (5HT not DA), LPsP (DA not ACh), and P1-9 (OA not glutamate). Receptor subtype is input-specific even for one transmitter (Sanfilippo; optic lobe, not CX). ER4d expresses Dh31; EPG Dh31-receptor enrichment is n.s. Two 2026 whole-CNS connectomes now exist (MaleCNS 166,700 neurons; BANC 142k).

---

## Update 16 November 2026 (America/New_York): chemical datasets pass 2

New on disk (~1.2 GB; 40 GB free after): MaleCNS v1.0 flat tables (1.1 GB: annotations, NT predictions, 151.9 M-edge weights); Turner-Evans 2020 CX RNA-seq GSE155329 (72 MB xlsx); Davis 2020 INTACT RNA-seq GSE116969 (11 MB tables); Wolff 2025 eLife CX NT/neuropeptide EASI-FISH + GSE271123 counts (2 MB); C. elegans neuropeptide connectome Ripoll-Sánchez 2023 (2 MB, worm); Allen ABC mouse taxonomy NT table (2 MB, mouse); DANDI:001565 metadata only.

Derived tables: `te2020_rnaseq_gse155329/cx_receptor_panel_cpm.csv`, `davis2020_gse116969/cx_glia_panel_tpm.csv`, `wolff2025_cx_peptides/cx_type_NT_NP_easifish.csv`, `malecns_v1/cx_type_nt_malecns.csv`, `malecns_v1/cx_family_matrix_malecns.csv`. Model spec: `neurochem/CHEM_MODEL_SPEC.md`.

Compass measurement fix inputs: indicator priors GCaMP6f t½ rise/decay 42/142 ms and jRGECO1a 41/207 ms (mouse, 37 °C, Dana 2016) → use delay + rise/decay kernel with d, τ_on, τ_off fit on train flies only, relative gate vs oracle (spec §6). No new open fly HD time series could be fetched: Janelia Figshare (TE 2020 two-colour, 2024 32-wedge darkness set) returns 403; DANDI:001684 (Plitt & Turner-Evans) is empty; DANDI:001565 is raw GLNO movies without behaviour.

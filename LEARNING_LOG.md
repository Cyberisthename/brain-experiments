# LEARNING_LOG

Running list of dated, one-line things learned about the fly compass / dynome project.
Evidence: **strong** = locked official result or direct measurement on the data we used; **moderate** = consistent literature or exploratory analysis with clear caveats; **weak** = suggestive only.
Times are America/New_York. Official locked numbers stay in `compass_fit/RESULTS*.md` and `compass_fit/v3/RESULTS.md`; exploratory numbers in `data_sources/STUDY.md` and `data_sources/neurochem/`.

## 2026-11-12

- 2026-11-12 | strong | Official v1: probability-weighted REAL wiring plus P-EN ω input did not fix the frozen bump on held-out TE Dark flies (male REAL_SIGNED E=3.33 vs data RMS_ω=5.25; model gain ~0.008; all five arms tied). | compass_fit/RESULTS.md
- 2026-11-12 | strong | v1 diagnosis: ω reaches EPG as a nearly uniform current (95% DC); Laplacian anatomy is not a ±45° PEN→EPG offset; radius scaling shrinks PEN→EPG ~660×; a hand-initialized bump collapses in the dark. | compass_fit/diagnosis/DIAGNOSIS.md
- 2026-11-12 | strong | Official v2 hand-built one-column-offset ring failed the locked sanity gate (train Dark gain=0.29, need 0.5–2); this is a model bug, so arm rankings cannot support a connectome claim. | compass_fit/RESULTS_v2.md
- 2026-11-12 | strong | Calcium-indicator filtering already accounts for the observed bump lag; a synthetic 1 rad/s bump keeps gain ~1 after the GCaMP6f kernel and only adds ~0.48 s of lag, so τ_Ca is not the cause of the frozen/under-tracking bump. | compass_fit/diagnosis/DIAGNOSIS.md

## 2026-11-13

- 2026-11-13 | strong | In TE PEN1-EB Dark (33 flies / 470 trials), the bump does update with walking (corr_w=+0.24; regression gain_slope mean 0.53, median 0.50); darkness tracking is real in the EB. | data_sources/STUDY.md
- 2026-11-13 | strong | The official v2 metric mean|ω_bump|/mean|ω_fly| is inflated by imaging jitter (EB Dark mean 2.56) and is the wrong gate; use gain_slope (and corr_w) instead. | data_sources/STUDY.md
- 2026-11-13 | moderate | PEN1-PB slopes often flip sign; leftover left/right ROI-order error is likely, so PB should not be the primary dark gate until glomeruli are remapped. | data_sources/STUDY.md
- 2026-11-13 | strong | The PEN–EPG activity offset in the dark is only about ±7° in the EB (and ±28° in the PB), not a full EB column (45°); v3 was right to fit this rather than impose 45°. | data_sources/STUDY.md
- 2026-11-13 | strong | Raw bump-vs-walk delay is 0–90 ms (EB Dark 39 ms); after subtracting indicator τ, neural lag is consistent with near zero. Do not fit a large extra delay. | data_sources/STUDY.md
- 2026-11-13 | moderate | Observed amplitude persistence τ_amp is 1.4–2.0 s and includes the indicator; bump width in the dark is broad (circular std ~136°). Do not treat τ_amp as neural memory or assume a razor-sharp cosine bump. | data_sources/STUDY.md
- 2026-11-13 | strong | Official compass v3 failed Stage 1: held-out Dark EB gain_slope=0.151 (need 0.5–2) with corr_w=+0.54 (direction is right, gain is too small); Stage 2 wiring contrast was not run. MODEL BUG, not a wiring result. | compass_fit/v3/RESULTS.md
- 2026-11-13 | moderate | v3’s ring only tracks well near ω=1 rad/s; it is stiff at 0.25 rad/s and the bump collapses at ≥2 rad/s, and ~26% of TE Dark turning frames are that fast — a narrow operating range, not just low g_ω. | data_sources/STUDY.md
- 2026-11-13 | strong | Eckstein/FlyWire neuron-level calls: EPG, PEG, PEN, and PFL3 are acetylcholine at high confidence (mean conf ~0.71–0.79); Delta7 is glutamate at only 0.52; EL is GABA at 0.51. | eckstein_2024/supplemental_data_4.csv; data_sources/STUDY.md
- 2026-11-13 | strong | Turner-Evans 2020 RNA-seq + FISH independently show EPG/PEG/PEN1/PEN2 are cholinergic (ChAT/VAChT) and Delta7 is glutamatergic (VGlut), so Delta7 is not GABA. | Turner-Evans 2020 Neuron/bioRxiv
- 2026-11-13 | strong | Ring (ER) neurons are GABAergic (Omoto 2018; TE 2020 Gad1; Eckstein conf usually >0.85) and inhibit EPG (Franconville 2018); R4d rings also express Rdl and inhibit each other. | Omoto 2018; Turner-Evans 2020; Franconville 2018
- 2026-11-13 | strong | Franconville 2018: Delta7 is the PB bottleneck; D7 stimulation inhibits EPG but mildly activates PEN1/PEN2 (picrotoxin-sensitive, so GABA-A or GluCl). | Franconville 2018 eLife
- 2026-11-13 | strong | 2026 physiology: glutamate puffs inhibit EPG and excite PEN_a/PEN_b; GluClα protein is strong in EPG dendrites and minimal in PENb, so Delta7 sign is target-dependent, not uniformly inhibitory. | bioRxiv 10.64898/2026.01.18.700161
- 2026-11-13 | moderate | Therefore the v3 uniform “Glu = −0.5” prior on all Delta7 edges is the wrong sign model: use −1 onto EPG and a separate excitatory (or unsigned) arm onto PEN_a/PEN_b. | chemistry synthesis, data_sources/neurochem/CHEMISTRY.md
- 2026-11-13 | moderate | EPG RNA-seq includes nAChR subunits, GluClα (enrichment n.s.), significant mAChR-B (possible ACh autoreceptor), and voltage-gated channel genes (para, Shal/Shab/Shaw, KCNQ, eag, Ih, cac, …); no measured membrane τ for these types. | Turner-Evans 2020 Figs 3M, 4H
- 2026-11-13 | moderate | No CX patch-clamp τ_m is published; models often use 15 ms borrowed from antennal-lobe PNs. A defensible rate-model τ_n is 20–150 ms; v3’s 50 ms is in range. Do not fit τ_n to fluorescence. | Huang 2023; Gouwens & Wilson 2009; STUDY.md
- 2026-11-13 | strong | Fly Cell Atlas does not resolve EPG/PEN/Delta7/ER/PFL3 (central-brain head cells mostly unannotated; combined h5ad 9.9–11.7 GB, not downloaded). Use TE 2020 type-specific RNA-seq instead. | Li 2022 Science Fig S22; flycellatlas.org
- 2026-11-13 | moderate | 2025 T2-neuroblast snRNA-seq maps E-PG to clusters 75 and 95 (dac-validated) but does not report a usable EPG receptor/channel table in the main text. | Epiney, Chaya, Dillon et al. 2025 eLife
- 2026-11-13 | strong | Dopaminergic ExR2 (PPM3) innervates the whole EB; DA release is global and peaks on rapid turns; pairing DA with a visual cue strengthens that cue’s hold on the compass (visual-anchor plasticity, not dark ω gain). | Fisher 2022 Nature; Hulse 2021
- 2026-11-13 | moderate | Dop1R1 and Dop1R2 both act on EPG excitability but in opposite directions; Dop1R1 in EPG vs R2/R4m inversely controls turning. Do not implement a single “DA raises gain” scalar. | Federighi 2022 Front Physiol; Kong 2019 Curr Biol
- 2026-11-13 | strong | Octopamine in the EB is heading-locked and local; OA feedback onto ER terminals is required for anchoring the compass to visual cues (coincidence detection at an inhibitory ER→EPG synapse). | PMC12724720 (2026)
- 2026-11-13 | moderate | Serotonergic ExR3 plus ER5/ER3d (5HT7) form an EB sleep/arousal subnetwork (Hulse 2021; Liu 2019); this is not a demonstrated heading-update rule. PB also gets DA (LPsP) and OA (P1-9). | Hulse 2021 eLife
- 2026-11-13 | moderate | Exploratory CRCNS TDGSB2 (one TH+DDC fly): a subset of DA/5HT ROIs/ICs tracks locomotion strongly (AvROI median r vs loco=0.24; 82/220 with \|r\|≥0.4; top r=0.84) while global-mean r is only 0.13 and signed turning is weaker. Not CX-identified; do not lock a parameter to these rs. | data_sources/neurochem/exploratory/TDGSB2_EXPLORATORY.md; Aimon 2019
- 2026-11-13 | moderate | Proposed (untested) constraints: Delta7→EPG −1 and Delta7→PEN +0.5–+1; τ_n ∈ [0.02, 0.15] s; a global turn-triggered DA term and a heading-aligned OA term should act on ER→EPG visual anchoring, not on the dark PEN integrator. | data_sources/neurochem/CHEMISTRY.md

- 2026-11-13 | moderate | The new Chemo/Gliome/Spatial/Synaptome guide is mostly mouse, human, and glioma atlases (methods only). Fly-relevant items are FlyBase, Fly Cell Atlas, and Lago-Baldaia 2023; all USER_LINKS.md URLs now have status tags. | a5809440…pdf; data_sources/USER_LINKS.md
- 2026-11-13 | strong | Lago-Baldaia et al. 2023 (PLoS Biol, PMC10619882) atlases embryonic VNC and adult optic-lobe glia, not the CX; morphological glial types often lack distinct transcriptomes. Insects have no compact myelin. | Lago-Baldaia 2023
- 2026-11-13 | strong | Astrocyte-like and ensheathing glia infiltrate the adult EB; cortex glia stay with cell bodies and do not enter EB synaptic neuropil. | Wu et al. 2017 Front Neuroanat PMC5563736
- 2026-11-13 | moderate | Fly astrocyte-like glia express Eaat1 (glutamate) and Gat (GABA) transporters plus Gs2 (FlyBase + Freeman/Stork/Rival). If that holds in the EB, they would clear Delta7 glutamate and ER/EL GABA; this has not been measured specifically in the compass neuropil. | Freeman 2003; Stork 2014; Rival 2004; FlyBase reports
- 2026-11-13 | strong | Flores-Valle, Vishniakou & Seelig 2025 (Nat Neurosci): EG and AL calcium in the EB and FB of walking flies acts as a local rest/sleep homeostat (~2 min τ); local optogenetic activation of either glial class induces rest. This is a state/arousal finding, not evidence that glia compute heading. | Flores-Valle 2025 10.1038/s41593-025-01942-1
- 2026-11-13 | strong | FlyBase curated expression: Dop1R1 protein is in EB rings of R3 and R4d (also FB and noduli); Rdl, Gad1, and Cha are annotated in the EB / ring neurons. Oamb, GluClα, and Dop2R have no curated EB anatomy rows (other evidence still stands; a missing row is not a negative). | FlyBase gene reports, 13 Nov 2026
- 2026-11-13 | moderate | Proposed (untested) addition: an optional slow sleep/rest-state gain (τ ≈ 1–3 min) on ER→EPG / bump amplitude, default off for short TE dark trials; not a PEN ω-gain and not a heading computation. Optional weak Eaat1/Gat uptake only once those synapses are explicit. | data_sources/neurochem/CHEMISTRY.md §8

- 2026-11-13 | strong | Delta7 makes more FlyWire v783 synapses onto PEN (2,715) than onto EPG (1,610), and still more onto PFN (6,744) and PFL (6,239); the on-disk family-matrix signed_weight treats all of these as weakly inhibitory (~−0.17 to −0.25) and should not be used for a chemical-fly model. | flywire_v783/cx_extract/compass_family_matrix.csv; CHEMISTRY.md §9.1
- 2026-11-13 | strong | EM neurotransmitter predictions disagree with literature on the key neuromodulatory compass cells: ExR3 is serotonin (Hulse) not dopamine (EM conf 0.40); LPsP is dopamine (Wolff) not acetylcholine (0.46); P1-9 is octopamine (Wolff) not glutamate (0.46). Use known_nt for these, not conf_nt. | eckstein_2024/supplemental_data_4.csv
- 2026-11-13 | strong | Among GABAergic ring inputs to EPG, ER2 (8,566 synapses) and ER4m (6,758) are the largest v783 anatomical sources; ER5 (sleep) prefers EL (5,493) over EPG (841). PEN→EPG is 9,681 synapses. | compass_family_matrix.csv
- 2026-11-13 | moderate | TE 2020 SI: R4d/ER4d express the wake-promoting neuropeptide Dh31 (adj p=3.42e-21); E-PG Dh31-receptor mRNA is present but not significantly enriched (adj p=0.103). Optional state peptide, not a heading rule. Peptide co-labels on EPG/PEG/PEN_b/Delta7 in Eckstein known_nt are unverified (not in the TE 2020 text) and should not be used. | Turner-Evans 2020 SI; CHEMISTRY.md §9.2
- 2026-11-13 | moderate | Sanfilippo 2024 (optic lobe / MB, not CX): 11 tagged cys-loop receptor subunits show input-specific localization; nAChRα5 and nAChRα1/β1 do not colocalize even in the same T4 domain; GluClα is distal and co-localizes with Mmd (ADAM22 homolog), and mmd mutants lose GluClα staining. Anatomical synapse count is not one receptor type. Do not import Mmd into the compass without CX data. | Sanfilippo 2024 / bioRxiv 10.1101/2023.10.02.560011
- 2026-11-13 | moderate | TE 2020 SI cable model: PEN2 EB and PB are electrically isolated; Delta7 current in the PB barely depolarizes the EB, so Delta7→PEN effects may be mostly PB-local. | Turner-Evans 2020 SI
- 2026-11-13 | strong | As of September 2026 there are six adult fly EM connectomes, including two new whole-CNS volumes: MaleCNS (Berg et al. 2026; 166,700 neurons, 99% nuclei proofread, neuPrint malecns:v1.0) and BANC (Bates et al. 2026; female, 142k, Codex). Compass work stays on frozen female FlyWire v783 / hemibrain; these were not downloaded. | flyconnecto.me 2026-09-04 (hyphenated URL)

- 2026-11-13 | strong | Official compass v5 (prereg a6b86547…, frozen 10:49:48 EST): mechanistic EPG/PEN/Delta7 ring with target-specific Delta7 signs (→EPG −1, →PEN +0.5) and τ_n 0.05 s failed Stage 1: held-out gain_slope 0.2508, corr_w +0.62 (need ≥0.5). Stage 2 not run. | compass_fit/v5/RESULTS.md
- 2026-11-13 | strong | A parameter-free perfect integrator through the same calcium kernel scores held-out gain_slope 0.3154 (<0.5). The raw-frame gain gate is capped by the scoring path; v4 (0.32) was already at that ceiling. Fix the calcium kernel / metric before more wiring work. | compass_fit/v5/RESULTS.md
- 2026-11-13 | moderate | With both ω signals low-passed (σ 0.46 s, descriptive), data 0.81, oracle 0.78, UNIFORM 0.79, CHEM 0.68 all agree; the real fluorescence bump moves faster frame-to-frame than a 0.58 s first-order Ca filter allows (data delay 0.09 s vs oracle 0.19 s). | compass_fit/v5/RESULTS.md
- 2026-11-13 | moderate | Target-specific Delta7 signs did not improve dark tracking: CHEM was further from per-fly data gain than the old uniform −0.5 prior (paired bootstrap diff −0.049, CI −0.068..−0.035), but selected τ_n differed (0.05 vs 0.02 s), so this is mainly a speed difference, not evidence the chemistry is wrong. | compass_fit/v5/RESULTS.md
- 2026-11-13 | strong | Delta7→EPG must be inhibitory for a bump to exist: SWAPPED and SCRAMBLED Delta7 signs gave R≈0 and gain≈0, far worse than CHEM (CIs > 0). Delta7→PEN sign has little effect in this model. | compass_fit/v5/RESULTS.md
- 2026-11-13 | moderate | Denoising the input ω (Gaussian σ 0.184 s, preregistered) did not help (CHEM 0.2456 vs 0.2508); ball-ω noise is not the cause of under-tracking. | compass_fit/v5/RESULTS.md

## Entry count

48 entries (4 from 2026-11-12 official v1/v2 + diagnosis; 44 from 2026-11-13, including chemistry, gliome, the afternoon useful-fly / chemo-connectome pass, and compass v5).

## 2026-11-16

- 2026-11-16 | strong | Compass v6 (prereg f6752365…, frozen 07:59:46 EST): a train-fitted calcium kernel (τ_eff 0.30 s) raised the perfect-integrator held-out gain 0.315 → 0.489 and CHEM 0.251 → 0.381; shuffled/zero/flipped integrators fail correctly (0.01 / 0.00 / −0.49), so the metric measures real tracking. Stage 1 FAIL (oracle sanity missed the 0.5 floor by 0.011); Stage 2 not run. | compass_fit/v6/RESULTS.md
- 2026-11-16 | strong | No first-order calcium kernel matches real bump timing: matching train gain (τ≈0.20 s) gives 0.03 s lag vs real 0.16 s; even τ=0.72 s only reaches 0.10 s. Next measurement model needs delay + lighter filter. | compass_fit/v6/RESULTS.md
- 2026-11-16 | moderate | The [0.5, 2] gain gate sits just below real flies' own mean (0.56); a data-calibrated perfect integrator scores 0.49. Future gates should be relative to the oracle/data, set before running. | compass_fit/v6/RESULTS.md
- 2026-11-16 | strong | Under the fixed metric CHEM, UNIFORM and the perfect integrator are tied on per-fly error (CIs span 0); CHEM beats SWAPPED (+0.38) and SCRAMBLED (+0.34). Delta7→EPG inhibition is required; Delta7→PEN sign has no measurable tracking effect. | compass_fit/v6/RESULTS.md

## 2026-11-16 (chemical pass 2)

- 2026-11-16 | strong | EL neurons are octopaminergic, not GABAergic: MaleCNS v1.0 ground truth = octopamine; Wolff 2025 EASI-FISH Tdc2+Tbh; Plitt & Turner-Evans 2025 TβH RNAi. Old models gave EL→EPG a −1 GABA sign; it should be a local OA plasticity gate. | malecns_v1/cx_type_nt_malecns.csv; wolff2025_cx_peptides
- 2026-11-16 | strong | Two independent RNA datasets agree EPG has the highest GluClα (TE 621 CPM; Davis 10,283 TPM) and high Rdl of the columnar types → Δ7 glutamate inhibits EPG via Cl⁻. | te2020_rnaseq_gse155329; davis2020_gse116969
- 2026-11-16 | moderate | PEN2 has GluClα (383 CPM) + mGluR (116) and almost no ionotropic GluR, so the v5 "+0.5 Δ7→PEN" sign lacks receptor support; default should be weaker inhibition. | cx_receptor_panel_cpm.csv
- 2026-11-16 | moderate | EPG uniquely expresses the Gi muscarinic mAChR-B (200 CPM vs PEN2 7, PEG 6; Davis 591 TPM) → candidate slow negative feedback on EPG ACh recurrence. | cx_receptor_panel_cpm.csv
- 2026-11-16 | moderate | Dop1R1 is 2.7× higher in PEN2 (514 CPM) than EPG (193); DA during fast turns may act on the PEN shift, not only on ER→EPG plasticity. Untested. | cx_receptor_panel_cpm.csv
- 2026-11-16 | moderate | Δ7 = vGlut + SerT (uptake; Trh ~5 CPM) + proctolin; P1-9 = vGlut + proctolin (conflicts with OA); 51/85 CX types express a neuropeptide and all co-express a small transmitter. | Wolff 2025; TE 2020
- 2026-11-16 | moderate | MaleCNS reproduces the FlyWire Δ7→PEN : Δ7→EPG ratio exactly (7,239/4,294 = 1.69 vs 2,715/1,610 = 1.69). | malecns_v1/cx_family_matrix_malecns.csv
- 2026-11-16 | moderate | Worm neuropeptide network is 10–18× denser than the monoamine network (0.34–0.59 vs 0.03) → model peptides as receptor-masked broadcast fields. Mouse: two-fast-transmitter co-release in only 1.2% of 5,322 clusters. | celegans_neuropeptide_ripoll2023; allen_abc_nt
- 2026-11-16 | weak | EPG/PEN/PFN carry high T-type Ca²⁺ and Ih RNA (PFNa Ca-α1T 20,137 TPM) → possible rebound excitation after inhibition; untested. | davis2020_gse116969

## 2026-11-16 (09:30 EST) — Compass v7 + CHEMFLY (locked, one run; compass_fit/v7/RESULTS.md)
- Result: **FAIL**.
  - v7 metric invalid: S1 failed, with the perfect integrator at held-out gs 0.37 vs data 0.56. S2–S4 passed, so the metric now separates real, shuffled and stationary signals.
  - CHEMFLY gs 0.28 is outside the gate window. It beat SCRAMBLED_RECEPTORS (Holm p 0.0015) but lost to OLD_LABELS and PARAM_NUISANCE.
  - P2: visual drive had no effect (CHEMFLY = NO_VISUAL).
- Lesson 1: the kernel family must include "no filter". The fit landed on the grid's least-filtering corner, and even that halved the integrator's gain. Check that the kernel family can reach the data before freezing.
- Lesson 2: on this dataset and metric, structure dominates and chemistry doesn't pay. Wiring, Δ7 sign and receptor identity matter a lot, and mAChR-B is the only big chemical lever. DA, OA and glia act as static gains: time-shuffled and constant modulators did just as well. To test dynamic modulators we need data where they vary, e.g. long trials, fatigue, or DA manipulations.
- Lesson 3: the synthetic ω = 4 failure seen before any data was a real warning. Spec-default chemistry de-linearises the integrator, and the extra parameters bought nothing over a nuisance-parameter control.

## 2026-11-16 (11:30 EST) — Compass v8 + CHEMFLY (locked, one run; compass_fit/v8/RESULTS.md)
- The pre-freeze feasibility check on training flies passed: the integrator with a pure 0.08 s delay and no filter gives train gs 0.565 vs 0.517.
- **The v8 metric is VALID** (S1 gap 0.054; S2–S4 pass). It is the first valid compass metric in the series.
- **CHEMFLY: FAIL.**
  - Held-out gs is 0.439, which is 0.71× the integrator; the window starts at 0.85×.
  - It beats SCRAMBLED_RECEPTORS (Holm p 0.0015).
  - It ties with, or is slightly worse than, OLD_LABELS (Δ −0.014) and PARAM_NUISANCE (Δ −0.013), both n.s.
  - P2: visual drive has no effect.
- Lesson: real-fly "gain < 1" is mostly lag, not smoothing. Always include identity and pure-delay options in a measurement-kernel family, and run a train-only feasibility check before freezing. That check is what turned v7's invalid metric into v8's valid one.
- Lesson: the bounded velocity gate plus weaker chemistry (c = 0.5) fixed high-speed tracking (synthetic ω = 4 gain 0.04 → 0.55) and raised held-out gain from 0.28 to 0.44. Even so, the chemistry is not better than uniform-sign labels.
  - Wiring, receptor identity and the mAChR-B brake are what matter.
  - DA, OA and glia are near-static gains on this data.
  - Testing them needs different data: long or fatigue trials, pharmacology, or visual-learning paradigms.

## 2026-11-17 (morning EST) — modulator data hunt (no experiment run)

- 2026-11-17 | strong | The cleanest CHEMFLY tests are still not downloadable: Plitt & Turner-Evans 2025 (OA plasticity) DANDI:001684 remains empty (0 assets); Fisher 2022 ExR2/DA trial data are author-request only; Flores-Valle 2025 glia/sleep imaging is request-only with no public repository. | data_sources/neurochem/MODULATOR_DATA_HUNT.md
- 2026-11-17 | strong | Janelia Figshare (Noorman 2024 20-min dark EPG, TE 2020 two-colour, Kim 2019 preprocessed) still returns HTTP 403 from this box; Zenodo API also 403 ("unusual traffic"); Dryad Aimon 2023 file downloads return 401 / an Anubis bot wall even though the file list is public. | noorman_2024/; aimon_2023_dryad/README.md
- 2026-11-17 | moderate | Aimon 2023 regression tables (GitHub, now on disk): dopaminergic (TH) activity in EB/PB tracks walking (median R2Walk 0.385 / 0.400; named EB-DA / PB-DA components 0.491 / 0.455). Octopamine (Tdc2) is weaker in EB/PB (0.14) and stronger in LAL (0.52). Serotonin (Trh) in EB/PB is weak (~0.06–0.07). These are authors' walk-regression coefficients, not simultaneous EPG bumps, and not a locked test. | aimon_2023_dryad/cx_region_coefs_compact.csv
- 2026-11-17 | moderate | Best test we can actually run now is already on disk: Basnak DANDI:000289, ~20 min EPG sessions with zero/low/high cue contrast (train sub-1/2/3, held-out sub-5/6) plus varying-gain and closed-loop traces. Draft prereg CHEMFLY-STATE-1 is in MODULATOR_DATA_HUNT.md; it was not frozen or run. | dandi000289/; neurochem/MODULATOR_DATA_HUNT.md
- 2026-11-17 | weak | Noorman 2024 is the best *dark* long-session EPG set (10 flies, 20 min, 10 Hz) for fatigue / slow DA-OA-glia, but only once Figshare or a Kaggle mirror works. Kim 2019 remapping is 10.75 GB and blocked, Kaggle-only. | noorman_2024/; kim_2019/

## 2026-11-30 CHEMFLY-NOORMAN-1 official (Kaggle v2, 34470 s)
Metric valid (S1-S4 PASS). P1/P2/P3 all FAIL vs controls; overall FAIL. CHEMFLY beat OLD_LABELS on gain+drift and PARAM_NUISANCE on gain, but SCRAMBLED_RECEPTORS matched/beat it on gain+drift; bump amplitude lost to OLD_LABELS/PARAM_NUISANCE. Receptor identity specificity not supported in isolated CX. Prereg d1b3a1cb unchanged.

# Findings added December 2026

This branch adds research done on the box after the Nov 6 snapshot (PR #1) that was never pushed, plus the quantum and NEURON work from November and December. Every verdict below is copied from the experiment's own `RESULTS*.md`. Failures and null results are reported as they came out. Nothing here is a new analysis.

## Fly compass and chemistry (`compass_fit/`)

| Experiment | Verdict (from its RESULTS file) |
|---|---|
| compass v1 (`RESULTS.md`) | Real wiring with probability-weighted signs plus P-EN ω input did **not** fix the frozen bump on held-out TE Dark flies. Not claimed. |
| compass v2 (`RESULTS_v2.md`) | **MODEL BUG.** The hand-built ring failed the locked sanity gate (train Dark gain 0.289, needed 0.5–2). Not a wiring result. |
| compass v3 (`v3/RESULTS.md`) | Stage 1 **FAIL**: held-out Dark EB gain_slope 0.1512 (needed 0.5–2), corr_w 0.5367. Stage 2 not run. |
| compass v4 (`v4/RESULTS.md`) | **MODEL BUG.** Stage 1 failed the locked gate. Stage 2 not run. |
| compass v5 (`v5/RESULTS.md`) | Stage 1 **FAIL**: CHEM held-out gain_slope 0.2508 (needed ≥ 0.5), corr_w +0.6207. H1 not supported. |
| compass v6 (`v6/RESULTS.md`) | Stage 1 **FAIL**: metric sanity S1 failed, and CHEM 0.381 was below 0.5. Stage 2 not run. |
| compass v7 (`v7/RESULTS.md`) | Metric **INVALID** (S1 failed). P1 **FAIL**. CHEMFLY SUCCESS **FAIL**: beats SCRAMBLED_RECEPTORS, loses to OLD_LABELS and PARAM_NUISANCE. |
| compass v8 (`v8/RESULTS.md`) | Metric VALID (S1–S4 pass). P1 **FAIL**: CHEMFLY held-out gs 0.439 = 0.71× oracle 0.614 (window starts at 0.85×). CHEMFLY SUCCESS **FAIL**. P2 **FAIL** (same as NO_VISUAL). |
| CHEMFLY-STATE-1 (`state1/RESULTS.md`) | P1 **FAIL**, P2 **FAIL**, metric-valid **FAIL** (S1 fails). |
| CHEMFLY-STATE-2 (`state2/RESULTS.md`) | P1 **FAIL**, P2 **FAIL**, metric-valid **FAIL** (S1 fails the every-fly clause). |
| **CHEMFLY-NOORMAN-1** (`noorman1/RESULTS.md`, prereg sha256 `d1b3a1cb…7a70`) | Metric valid (S1–S4 PASS). P1 gain **FAIL**, P2 drift **FAIL**, P3 bump amplitude **FAIL**. **Overall: FAIL.** |

Also included: `compass_fit/diagnosis/DIAGNOSIS.md`, the v2 amendment, scripts, and small dev/feasibility summaries.

## Other fly-brain work

- `activity_validation/`: **tie / not supported.** The primary bump-direction memory hit a 5 s ceiling in almost every fly and in every model (real, shuffled, random), so the three wirings tie on the official test.
- `malecns/`: the male CX **replicates** the female reservoir signature (full male graph H1 2/2, H2 3/4). **No evidence of a sex difference beyond wiring density** (null result).
- `regions/superfly2/`: **all preregistered criteria NOT MET.** SF2 success 0.548 vs the old super fly 0.637, its random-wired twin 0.683, and RANDMOD 0.700 (SF2 vs RANDMOD p_bonf 0.047, in RANDMOD's favour). The RESULTS file still marks the male-wiring amendment as PENDING. The amendment's Kaggle outputs are not on the box.
- `regions/bio_wired_net/`: **NOT SUPPORTED.** No bio arm beats RAND_MATCH on both primary endpoints after Bonferroni.
- `regions/robust/`: the lesion prediction was **rejected** (the opposite happened). The RESULTS header says the noise, few-shot and hyperparameter parts were still running or being rerun when it was written.
- `regions/brain_qa/`: extractive Q&A over the results. 15/15 any-match, preferred path in top-5 for 80%. The duplicated corpus copies were left out.
- `game/`: demo of the published EMPN v2b scores (seed 0 only, not a new comparison).
- `combined/PLAN.md`: the COMBINED-1 plan for whole-fly-brain chemistry interaction. **Plan only.** It is not a preregistration and has no results.
- `LEARNING_LOG.md`, `data_sources/STUDY.md`: dated learning notes and exploratory data study.

## NEURON (`jarvis_neuron/`)

- `neuron7_compositional/`: **SUPPORTED** under the locked win rule, on a structured probe, after amendment 1 fixed a gold-label bug. The post-run RESEARCH.md is saved as `RESEARCH_after_run.md` so it doesn't overwrite the pre-run version in PR #1.
- `neuron8_callosum/`: **SUPPORTED** on a restricted structured probe.
- `neuron10_qreason/`: draft prereg, budget and research notes only. No results.
- `neuron11_understanding/`: **INCONCLUSIVE** (prereg wording: NOT SUPPORTED).
- `neuron12_acquisition/`: overall item accuracy 0.949 (94/99) vs the JARVIS-2 baseline 0.455. There were 5 eval failures, listed in its RESULTS. Session logs and the live taught-facts store were left out.

## Quantum (`quantum/`)

- `qk_cancer/`: quantum-kernel cancer classifier, **exploratory pilot on the simulator only**. Q_IDEAL ties the best classical model (SVM-RBF): ΔBA +0.0042 [−0.0004, +0.0100], p = 0.247. With scrambled genes it is slightly worse (−0.0074, p = 0.001). The no-entanglement and random-circuit controls match Q_IDEAL. **Recommendation: do not spend QPU on this.** The prereg is still a draft. No IBM job was submitted.
- `dna_tunnel/`: proton tunneling in the G–C base pair, simulator only. The closed-system thermal tautomer fraction at 298.15 K is 2.44e-8, which does not reproduce the 1.73e-4 from the 2022 open-system calculation. The noisy-sim noise floor on the tautomer-side probability is about 0.04 (2q) and 0.14 (3q), while the true values are 1e-6 to 1e-7. A classical computer solves the model exactly. **Hardware run: not worth it.**
- `ibmq/`: November IBM runs and audits. The Bell/GHZ/CHSH check found no useful edge beyond classical methods. QCE v1 did not win its prereg. QDR dynamics reconstruction works on held delays. AUTOCARTO is a null result. EUREKA found no new law offline. Also includes the QEC map corrected audit and the nitrogenase honest report.
- `physics/`: EINSTEIN-Q (a lattice analog; no new physics claimed), negative mass phase 1 (nothing new and unexcluded), SPECTATOR-DEPHASING (**A-only, model shortfall**), SQD-SPIN-24 on N2 (the QPU beat uniform random sampling but lost to classical SCI: 17.0 vs 7.48 mHa at D=10k), and the QPU-for-training audit.
- `yzg_classical/`: classical Y/Z/G search. It is a decent CEM-style searcher but **not** better than strong local-search solvers. No QPU used.

## Left out on purpose

- Raw datasets and connectome downloads: `**/data/**`, `data_sources/` (17 GB), `connectomes/`, MaleCNS feather files (up to 1.05 GB), DANDI/Turner-Evans recordings, and the TCGA/UCI data.
- Binary artifacts: `.npz`, `.npy`, `.pkl`, `.parquet`, `.h5`, `.qpy`, `.zip`/`.tar.gz`, videos, and the literature PDFs and supplementary `.docx` files.
- Files over 2 MB: `ibmq/results/noise_model.json` (20 MB) and `physics/sqd/run_n2/FAKE_counts_for_timing_only.json`.
- Fake or dry-run outputs (`dev/out_fake/`), the invalidated NEURON-7 run, Kaggle staging copies and upload zips, and the NEURON-12 session logs and taught-facts store.
- The official per-arm `out/` folders for compass v3–v8, state1/2, NOORMAN-1, activity_validation and superfly2 are **not on the box** (probably cleaned up). Only the RESULTS/prereg files and the small dev summaries are included.
- Secrets: none were found. The IBM instance CRN and plan ID in two usage files were redacted.

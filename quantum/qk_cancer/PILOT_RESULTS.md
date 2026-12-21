# PILOT_RESULTS — quantum-kernel cancer classifier (simulator only)

Run date: 2026-12-15 (ET). Status: **EXPLORATORY PILOT, not a preregistered run.** No IBM job was submitted. No hardware used.
Everything below is generated from files in `results/` (oof_*.npz, analysis_A.json, perm_null.json, small_q4_n20.json, noisy_hw20x12_s1000.json). Code in `code/`.

## 1. Data
- **UCI "gene expression cancer RNA-Seq" (id 401)** = random extract of TCGA PanCancer HiSeq: 801 tumors, 20,531 genes, 5 cancer types (BRCA 300, KIRC 146, LUAD 141, PRAD 136, COAD 78).
- Source: https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq (DOI 10.24432/C5R88H). **License: CC BY 4.0.** Creator: Samuele Fiorini. Original: Cancer Genome Atlas Research Network (Nat Genet 2013).
- sha256: uci401.zip `06bbb28393ed85b4365f461f20ad75996f2579af4a047945c038ec27386e3bfb`; inner data.csv `e3e7eff51f4a5fe5f121fb183c09786c767c755ef10d1c7b3ce3c193a7082ca9`; labels.csv `e1653ccf5a630deb3b953ccac5a8b331b89adc5433e5d2d3444c1fc01d79e7aa`; our npz `67b80fdd5195ee14a383325f89e4edf44496aa523bcf781d1b336a6f7d8673dc`.
- Limits: tumor-type labels (not tumor-vs-normal, not treatment response). Genes are anonymized (gene_0…), so selected genes can't be interpreted biologically here.
- **Split:** stratified 70/30, seed 20261215 → DEV (561) and **HOLDOUT (240, never touched in the pilot)**. Pilot used DEV only.
- **Task choice rule (made with classical LR only, DEV only):** pick the class pair with lowest 4-gene LR balanced accuracy → **BRCA vs LUAD** (BA 0.984; all other pairs ≥0.994). BRCA vs LUAD DEV = 309 samples (99 LUAD = positive, 210 BRCA).
- Secondary sanity set: sklearn Wisconsin breast cancer (569; cell-nucleus image features, NOT expression).

## 2. Pipeline (all fitted on training fold only)
Top-2000 variance genes → ANOVA-F top `n_qubits` genes → z-score → clip ±3. Nested tuning (inner 3-fold, score = AUC + balanced accuracy, 12 configs per model, same budget for all).
Quantum map: RY(γx_i) on each qubit, RZZ(γ²x_i x_{i+1}) on an open chain, RY(γx_i); kernel k = |⟨φ(x)|φ(x')⟩|² fed to a classical SVM. Numpy statevector code checked against Qiskit Statevector (max difference 1e-15, `code/test_qkc.py`).
Models: LR, SVM-RBF, SVM-Laplacian (classical kernel), RF, GBM · **Q_IDEAL** (primary) · controls: Q_SEP_ABL (same circuit with the entanglers removed — a product-state kernel, trivially classical), Q_RANDCIRC_CTRL (random axes/weights/chain order, same depth), RFF_CTRL (random Fourier features), scrambled-gene control (random genes instead of ANOVA genes), label-permutation null.
Outer CV: **20 repeats × stratified 5-fold** on DEV. CIs: 95% percentile bootstrap over samples (1000 resamples, stratified; metric averaged over the 20 repeats inside each resample). Note the CI only reflects sample variance of 309 patients, and "best classical" is picked on the same results (this favors the classical side).

## 3. Main result (BRCA vs LUAD, 4 qubits/genes, ideal statevector)
| Model | AUC [95% CI] | Balanced acc [95% CI] |
|---|---|---|
| LR | 0.9995 [0.9986–1.0000] | 0.9841 [0.9669–0.9974] |
| **SVM-RBF (best classical)** | 0.9999 [0.9995–1.0000] | 0.9884 [0.9747–0.9985] |
| SVM-Laplacian | 0.9998 | 0.9842 |
| RF | 0.9994 | 0.9834 |
| GBM | 0.9916 | 0.9807 |
| **Q_IDEAL** | 0.9999 [0.9994–1.0000] | 0.9925 [0.9845–0.9987] |
| Q_SEP_ABL (no entanglement) | 0.9998 [0.9994–1.0000] | 0.9918 [0.9832–0.9985] |
| Q_RANDCIRC_CTRL | 0.9999 [0.9995–1.0000] | 0.9901 [0.9783–0.9985] |
| RFF_CTRL | 0.9999 [0.9995–1.0000] | 0.9905 [0.9799–0.9983] |

**Q_IDEAL − SVM-RBF:** ΔAUC −0.0000 [−0.0001, +0.0000]; ΔBA +0.0042 [−0.0004, +0.0100]; paired sign-flip p = 0.247. **Q_IDEAL − LR:** ΔBA +0.0085 [+0.0010, +0.0181], p = 0.093.
Plain reading: **a tie.** The 0.4 point BA gap is about one patient out of 309 and the CI includes 0. The no-entanglement and random-circuit controls score the same as the "real" quantum map, so entanglement is not what's doing the work.

## 4. Label-permutation null (1000 permutations, full pipeline each time)
One fixed 5-fold split, mean over folds. Observed (both models): BA 0.9845, AUC 0.9995. Null mean BA 0.5005 (Q_IDEAL) / 0.5002 (SVM-RBF); null max BA 0.571 / 0.580; null max AUC 0.659 / 0.675.
**Permutation p = 0.000999 (1/1001, the minimum possible) for both Q_IDEAL and SVM-RBF.** That only says both models find real signal; it says nothing about quantum vs classical.

## 5. Other conditions (same pipeline, 20×5-fold)
| Condition | Q_IDEAL BA | best classical BA | Q − best classical (ΔBA, 95% CI, sign-flip p) |
|---|---|---|---|
| 6 qubits/genes | 0.9943 | SVM-RBF 0.9913 | +0.0030 [0.0000, +0.0071], p=0.251 (tie) |
| 2 qubits/genes | 0.9775 | SVM-Laplacian 0.9778 | −0.0004 [−0.0017, +0.0007], p=0.751 (tie) |
| **Scrambled genes** (4 random genes) | 0.8519 | SVM-RBF 0.8593 | **−0.0074 [−0.0117, −0.0029], p=0.001 (Q slightly WORSE)**; all models fall to ~0.85 → the signal is in the gene selection, not the model |
| Wisconsin (sanity, 4 features) | 0.9349 | LR 0.9395 | −0.0046 [−0.0133, +0.0035], p=0.319 (tie) |
Q_SEP_ABL and Q_RANDCIRC_CTRL again match Q_IDEAL in every row (files: `results/analysis_A.json`). Several conditions were looked at (2/4/6 qubits, 2 datasets); no multiplicity correction — treat all of it as exploratory.

## 6. Hardware-sized regime (20 training samples, 10/10)
40 independent draws from DEV, test on all remaining DEV (~289). Q_IDEAL BA 0.9839, SVM-RBF 0.9838, LR 0.9834, SVM-Laplacian 0.9839, RF 0.9798, GBM 0.9778, Q_SEP_ABL 0.9837, Q_RANDCIRC 0.9821.
Q − SVM-RBF ΔBA +0.0001 [−0.0007, +0.0008] (Q better/tie/worse in 4/32/4 draws); Q − LR +0.0005 [−0.0002, +0.0013]. CIs resample draws (test sets overlap), so they're a bit narrow. **Tie again, even with tiny training sets.**

## 7. Noisy simulation (hardware-style kernel, 30 draws)
- Noise model: **FakeFez** (Aer density-matrix, from the stored ibm_fez snapshot dated 2025-02-26). **Not current calibration** — my IBM token now sees zero instances, so I couldn't pull live backend data or usage (see §8).
- Circuit per kernel entry: U(x)·U(x')† on a 4-qubit chain (layout 136-143-142-141, best-error chain in that snapshot), ~12 CZ, depth ~67 after transpile. 1000 shots per entry. Optional 2-circuit tensored readout calibration.
- Result (12 test points, 20 train): mean kernel-entry error vs ideal **0.035 raw, 0.024 after readout mitigation**; entry correlation with ideal 0.998. SVM predictions (sign) agreed with ideal in **100%** of test points in all 30 draws; BA identical to ideal (0.989) in every draw. Noise doesn't change the answer at this size; everything is also saturated (SVM-RBF and LR also 0.989 on the same 12 points).
- Caveats: real drift/crosstalk/queue-time effects aren't modeled; a live run could look worse.

## 8. IBM budget check (read-only)
`code/ibm_readonly.py` (no submit) at 2026-12-15 ~10:41 ET: login works but **the token returns zero instances**, so `usage()` and backend listing both fail ("no matching instances"). The last number on file is 332 s remaining on 2026-11-06 (spectator job charged 13 s for 36,864 shots = 0.00035 s/shot, matching the estimate). Today's remaining time is **unverified** — the plan/instance may have rolled over or changed. Needs the user to look at the IBM Quantum dashboard before any spend.

## 9. Hardware cost plan (no submit)
Cost = 2 s per job + 0.00035 s × total shots (checked against the spectator job).
| Design | circuits | shots each | total shots | est. seconds | leaves from 300 s |
|---|---|---|---|---|---|
| **Proposed: 20 train + 12 test, 4 qubits** | 190 + 240 + 2 cal = 432 | 1000 | 432,000 | **≈155 s** (2 jobs) | ≈145 s |
| Smaller: 16 train + 10 test | 120 + 160 + 2 = 282 | 1000 | 282,000 | ≈101 s | ≈199 s |
| Max under 200 s: 24 train + 16 test | 276 + 384 + 2 = 662 | 800 | 529,600 | ≈191 s | ≈109 s |
Shot noise per entry at 1000 shots ≈ ±0.015 (worst case 0.016).
**What it could show:** that a real Heron chip can compute a 4-qubit fidelity kernel with entry error of a few percent, and that a 20-sample SVM built on it makes the same calls as the ideal kernel on 12 test points.
**What it can't show:** any advantage. The task is at ceiling (all models 98–99%), 12 test points can't resolve a 0.4-point gap (one wrong patient = 4 points), a 4-qubit kernel is classically simulable (we just did it), and the no-entanglement control ties the "quantum" map.

## 10. Honest verdict
- Quantum kernel **ties** the best tuned classical models on real TCGA expression data (BRCA vs LUAD); it **loses slightly** when the signal is weak (scrambled genes). Tuned-classical baselines, controls, and the permutation null are all consistent with that.
- Hardware isn't worth the QPU seconds for this question. Recommendation: **do not spend QPU on this.**
- Pilot limits: one hard-ish pair that is still near ceiling; 4–6 ANOVA genes; anonymized genes; DEV only (HOLDOUT untouched); exploratory multiple looks; IBM budget unverified.

# PREREG_DRAFT — Quantum-kernel classifier on real tumor expression (QK-CANCER-1)
**DRAFT. NOT FROZEN. NOT APPROVED. No QPU spend without Lanner's review and explicit approval.** Written 2026-12-15 after the pilot (see PILOT_RESULTS.md). Freeze (hash + timestamp) before any official run; no tuning after freeze.

## 0. Pilot outcome that shapes this draft
Pilot (DEV only) = tie with best tuned classical, controls tie too, task at ceiling. Recommendation was **no hardware**. This draft exists so that *if* a headroom-bearing task is chosen, the rules are already locked. As written, with the current task, **the headroom gate (H0 below) fails, so hardware is not run.**

## 1. Data
UCI 401 (TCGA PanCancer HiSeq extract, CC BY 4.0), sha256 of zip 06bbb283…e3bfb (full hashes in PILOT_RESULTS.md). DEV/HOLDOUT split fixed (seed 20261215; files data/dev_idx.npy, data/holdout_idx.npy). **HOLDOUT is used exactly once, in the official run.** Primary task: BRCA (0) vs LUAD (1). Secondary (report only): Wisconsin breast cancer (feature set, not expression).
If a new task is chosen it must be chosen by a rule using classical models on DEV only, and the whole draft re-frozen.

## 2. Pipeline (identical for all models; train-only fitting)
Top-2000 variance genes → ANOVA-F top n_qubits (primary n_qubits = 4; secondary 6, report only) → z-score → clip ±3. Nested tuning: inner stratified 3-fold, score = AUC + balanced accuracy, ties → first config; exactly 12 configs per model (grids in code/qkc.py, hashes in CODE_HASHES.txt).
Quantum map (primary Q_IDEAL, reps = 1, open chain): RY(γx_i); RZZ(γ²x_i x_{i+1}); RY(γx_i); k = |⟨φ(x)|φ(x')⟩|²; γ ∈ {0.15, 0.3, 0.6}, SVM C ∈ {0.1, 1, 10, 100}.
Classical: LR, SVM-RBF, SVM-Laplacian, RF, GBM. **Best classical = highest mean balanced accuracy among these five, chosen on DEV nested-CV only (not on holdout).**
Controls: Q_SEP_ABL (no entanglers), Q_RANDCIRC_CTRL (random axes/weights/chain order), RFF_CTRL, scrambled-gene (4 random genes), label permutation.

## 3. Hypotheses
- **H0 (headroom gate):** best classical on DEV 20×5-fold nested CV has balanced accuracy ≤ 0.95. (If it's higher, the task cannot discriminate and no hardware run is allowed.)
- **H1 (primary):** On HOLDOUT, Q_IDEAL (trained on all DEV) has higher balanced accuracy than best classical.
- **H2 (entanglement matters):** Q_IDEAL beats Q_SEP_ABL and Q_RANDCIRC_CTRL.
- **H3 (signal is real):** Q_IDEAL beats label-permutation null.
- **H4 (survives noise):** noisy-sim Q kernel (FakeFez or fresh live backend noise model, 1000 shots/entry, readout-mitigated) keeps ≥ the ideal-kernel advantage on the same draws.

## 4. Analysis (exact)
- Seeds/splits: pilot-style 20 repeats × stratified 5-fold on DEV (seeds 1000+r; fold seeds 1000·r+k). Official: fit once on all DEV, score on HOLDOUT; plus the 20×5-fold DEV numbers reported alongside. Hardware-sized regime: 40 balanced 20-sample training draws (seeds 5000+i), test on remaining DEV.
- Metrics: balanced accuracy, AUC. CIs: 95% percentile bootstrap, 1000 stratified resamples (official holdout: 2000). Paired difference CI by the same resamples; paired two-sided sign-flip test (20,000 flips) on per-sample balanced correctness.
- **Permutation null: 1000 label permutations** of the whole pipeline for Q_IDEAL and best classical; p = (1 + #null ≥ obs)/(1001). Minimum reportable p = 0.000999.
- Multiple looks: primary = 4 qubits only. 2/6 qubits, Wisconsin and scrambled-gene are secondary and uncorrected; they can't rescue a failed primary.

## 5. Pass / fail
**PASS (quantum advantage-ish claim, *simulator only*)** needs ALL of: H0 passes; H1 ΔBA ≥ +1.0 point with lower 95% CI > 0 and sign-flip p < 0.05 on HOLDOUT; ΔAUC CI doesn't exclude 0 on the wrong side; H2: Q_IDEAL ≥ both controls by ≥ 0.5 point; H3 p ≤ 0.001; direction reproduces in ≥ 16/20 DEV repeats; scrambled-gene control shows no Q advantage (Q − best classical ≤ 0 there).
**TIE** (|ΔBA| within CI of 0): report as tie; no hardware. **FAIL:** Q worse with CI < 0, or any control ties Q on H2: report failure; no hardware. No post-hoc tuning, no re-runs with other seeds if it fails; "revolutionary" is banned; if something works, first re-check against the controls and prior files.
**Pilot status vs this table:** H0 FAIL (best classical BA 0.988), H1 tie (+0.4 pt, CI includes 0), H2 FAIL (controls tie), H3 pass (p = 0.000999 for both quantum and classical).

## 6. Hardware plan (only if §5 PASSES and Lanner approves in writing)
- Device: Heron-class (ibm_fez used last time); chain of 4 qubits chosen by lowest summed CZ + readout error from **live** calibration at run time; layout recorded.
- Design: 20 balanced train + 12 balanced test (fixed seeds), 4 qubits, compute-uncompute circuit, 190 + 240 kernel circuits + 2 readout-calibration circuits = 432 circuits × 1000 shots = 432,000 shots.
- Cost: 2 s × 2 jobs + 0.00035 s × 432,000 = **≈155 s**. Hard caps: abort if (a) verified remaining < 245 s (needs ≥ 90 s left after the run), (b) estimate > 200 s, (c) any job's charged time > 100 s (cancel, don't resubmit). Use jobs, not sessions. **Verify IBM usage first** — as of 2026-12-15 the token returned no instances.
- Hardware analysis (fixed): kernel-entry mean abs error vs ideal; SVM sign agreement with ideal; BA on the 12 test points; compare with noisy-sim prediction. A hardware run can only confirm noise robustness; it can't establish advantage at 12 test points or 4 qubits.
- Any run requires Lanner's review of this file and the frozen hash first.

## 7. Known weaknesses
Genes anonymized; one tissue-type task (not clinical); 4 features; no tumor-vs-normal; "best classical" chosen on same data as the comparison (conservative for Q); regime-B CIs overlap in test samples; FakeFez noise is a 2025-02 snapshot.

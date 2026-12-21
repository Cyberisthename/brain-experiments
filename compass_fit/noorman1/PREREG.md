# PREREGISTRATION: CHEMFLY-NOORMAN-1

Frozen test of whether CHEMFLY predicts within-session change on the Noorman et al. 2024 20-minute dark EPG walking dataset (10 female flies, 5 trials A–E). v1–v8 and STATE-1/STATE-2 files are not modified. The model is the same v8 CHEMFLY wrapper used in STATE-2 (`chemfly_model.py`, `build_network.py`, `data/chemfly_net_v783.npz`). `delay_s` is the STATE-2 / v1 rule (lag on the continuous series; turning mask at lagged times).

This file, plus sha256 hashes of `run_noorman1.py`, `chemfly_model.py`, `build_network.py` and `data/chemfly_net_v783.npz`, is recorded with an America/New_York timestamp in `PREREG.freeze` **after** the train-only feasibility check and **before** any official model is run on held-out flies 390–394.

Run rules:
- One shot, no post-hoc tuning. One crash-only fix is allowed and must be logged.
- CPU only, nice 19, 5 workers (Kaggle may raise the worker count via `COMPASS_NOORMAN1_WORKERS`; that is operational, not a scientific change).
- Live JARVIS, ngrok and the watchdog are not touched.
- Official wall time is expected above one hour, so the frozen job is packaged for Kaggle rather than run on this box.

## 0. Disclosures (everything seen or decided before this freeze)

- The train / held-out split was locked from author fly IDs only, before any held-out `.npz` was opened for metrics: train = five lowest IDs (377, 378, 387, 388, 389); held-out = five highest (390, 391, 392, 393, 394).
- Train `.npz` files were opened for polarity, delay, calibration-window, kernel-family, and S1–S4 checks. Held-out files were not opened for values and are not used to choose a kernel, a window, an α rule, an arm, a threshold, or a beat rule.
- STATE-1/STATE-2 used Basnak DANDI:000289 (different animals, GCaMP7f, contrast sessions). Noorman is GCaMP6f, all dark, 5 × 20 min walking. Nothing from Basnak held-out flies is used here.
- Polarity, the trial-A calibration window, the full kernel family, and the 4-of-5 / median S1 rule were locked from train-only checks (`dev/FEASIBILITY.md`). First 2 min and first 5 min of trial A failed robust S1 on train and were rejected before this freeze.
- Pre-freeze train feasibility passed under the locked design (S1 robust rule and S2–S4). Official Stage A refits the same kernel family on train B–E frames; the pre-freeze kernel `(0.04, 0.15, 0.25)` is not itself frozen.

## 1. Data

- Source: `/workspace/flybrain/data_sources/noorman2024/compact/flies/fly_{id}.npz` (or `COMPASS_NOORMAN1_DATA`), from Noorman et al. 2024, Figshare article 26169355, CC BY-NC 4.0.
- Official bump: authors’ `bump_phase_rad` and `bump_R`. `roi_dfof` is not re-decoded.
- `TRIM_S = 3`. `ω_fly := −deg2rad(rotate_deg_s)` (train-locked polarity).
- **Calibration trial:** trial A after trim, for every fly. If that trial has fewer than 30 turning frames (`|ω_fly| > 30 deg/s`), α_fly = 1.
- Trial A is excluded from S1–S4 and from P1–P3. Evaluation trials are B, C, D, E after trim.
- **Early** = trial B. **Late** = trial E. Duration-matched (~20 min).
- A fly is ineligible for a change score if trial B or trial E has fewer than 30 turning frames (for Δgs) or fewer than 10 still-and-clear-bump frames (for Δdrift; clear bump means `bump_R > 0.125`). ΔR requires the trial-B and trial-E evaluation masks to be non-empty. If fewer than four held-out flies remain eligible for an endpoint, success cannot be claimed on that endpoint.

## 2. Model drive and the per-fly scale

- Stage A kernel is fit on **train evaluation frames (trials B–E)**, mean of per-fly means of per-trial `gain_slope` and `delay_s`. Same v8 grid and loss (gs scale 0.10, delay_s scale 0.05). Ties go to smaller `(d, τ_on, τ_off)`.
- **α_fly = clip(gs_data / gs_oracle, 0.25, 2.0)** on trial A, with the frozen kernel, unscaled drive. Fallback α = 1 if oracle `gain_slope` is non-finite or `|gs_oracle| < 0.2`, or if trial A has fewer than 30 turning frames. Held-out α is computed only after the freeze, from that fly’s trial A, never from B–E.
- Oracle and every model arm are driven with `ω_drive = α_fly · ω_fly`. Gain_slope still regresses `ω_bump` on unscaled `ω_fly` (turning gate `|ω_fly| > 30 deg/s`).
- Sessions are one concatenated A–E simulation, including the real inter-trial gaps at `ω = 0` and `speed = 0`. Initial heading is the data bump phase at the first frame of trial A. Chemistry carries across gaps and trials. The measurement kernel is applied to the concatenated EPG rates, then metrics are sliced per trial.
- All trials are dark: `stripe=None`, no visual drive. `NO_VISUAL` is reported as an ablation only (it should match CHEMFLY in darkness) and is not a required control.
- Glia speed proxy is `|forward| / speed_ref`, with `speed_ref = mean |forward|` on all train post-trim frames (train only, after the freeze). `CONSTANT_MOD` uses `da_const = mean_train |ω_fly|` and speed target 1.
- Arms, grids, and synthetic k calibration are as in STATE-2:
  - Selection: CHEMFLY, OLD_LABELS, PARAM_NUISANCE, SCRAMBLED_RECEPTORS (4 seeds, mean); c ∈ {0.25, 0.5, 1, 2}, pol ∈ {+1, −1}.
  - For each arm, `(c, pol)` is chosen on **train B–E** by minimizing mean-over-train-flies of `((gs − data_gs)/0.10)² + ((delay − data_delay)/0.05)²`, after averaging seeds, requiring `syn_ok` then `corr_w > 0`, ties to smaller `|log c|` then `pol = +1`. Change scores are **not** used for selection.
  - Ablations at the CHEMFLY-chosen `(c, pol, k)`: NO_VISUAL, CONSTANT_MOD, TIME_SHUFFLED_MOD, KO_DA, KO_OA, KO_mAChRB, KO_GLIA.
- Chemistry, wiring, and the v8 tanh velocity gate are unchanged.

## 3. Measurement, sanity, and endpoints

Per-fly evaluation metrics are the mean of trials B–E. Change scores are late minus early (E minus B). Still-drift is mean `|ω_bump|` on frames with `|ω_fly| < 5 deg/s` and `bump_R > 0.125`. OLS slopes of gs, drift, and R across B, C, D, E are descriptive only and are not used for a success claim.

**Sanity on held-out evaluation (B–E), after that fly’s α (not refit on shuffled/zero/negated):**
- **S1 mean:** `|mean oracle gs − mean data gs| ≤ 0.15` and mean `corr_w > 0`.
- **S1 median:** median over held-out flies of `|oracle gs − data gs| ≤ 0.15`.
- **S1 majority:** `|oracle gs − data gs| ≤ 0.15` and `corr_w > 0` on **at least 4 of 5** held-out flies.
- **S1** = S1 mean ∧ S1 median ∧ S1 majority. This is deliberately robust to a single odd fly.
- **S2:** shuffled `ω` (8 seeds): `|mean gs| < 0.2` and every seed `< 0.5 · oracle gs`.
- **S3:** stationary (`ω = 0`) `|gs| < 0.2`.
- **S4:** negated `ω`, `gs < 0`.
- **Metric valid** = S1 ∧ S2 ∧ S3 ∧ S4.

**Beating a control (stated in advance, robust to one odd fly).** For a change score, `err = |model_Δ − data_Δ|` and `Δerr = err_control − err_CHEMFLY`. CHEMFLY beats a control if, among eligible held-out flies: `n ≥ 4`, **median Δerr > 0**, and **Δerr ≥ 0 on at least 4 flies**. (If only four flies are eligible, all four must have Δerr ≥ 0.) Seeded controls are averaged over their four seeds before the error is computed. Bootstrap p is reported only.

**P1 (primary, gain change).** Δgs = `gain_slope(E) − gain_slope(B)`.
- **P1 SUCCESS:** metric valid ∧ CHEMFLY beats OLD_LABELS, PARAM_NUISANCE and SCRAMBLED_RECEPTORS on Δgs.

**P2 (drift change).** Δdrift = `drift_still(E) − drift_still(B)`.
- **P2 SUCCESS:** metric valid ∧ CHEMFLY beats the same three controls on Δdrift.

**P3 (bump-amplitude change).** ΔR = `R_mean(E) − R_mean(B)`.
- **P3 SUCCESS:** metric valid ∧ CHEMFLY beats the same three controls on ΔR.

**OVERALL CHEMFLY SUCCESS:** P1 ∧ P2 ∧ P3. Each endpoint is also reported on its own. No other endpoint is used for a success claim. No post-hoc arm or threshold is added after seeing held-out numbers.

## 4. Files

| path | contents |
|---|---|
| `noorman1/PREREG.md`, `PREREG.freeze`, `PREREG.frozen.md` | the plan, the hashes, the freeze time |
| `noorman1/run_noorman1.py`, `chemfly_model.py`, `build_network.py`, `data/chemfly_net_v783.npz` | frozen code and network |
| `noorman1/dev/FEASIBILITY.md` and csvs/json | pre-freeze train-only checks |
| `noorman1/out/` | official run outputs (on Kaggle: `/kaggle/working/out`) |
| `noorman1/RESULTS.md` | written after the official run; until then, records the freeze and that scoring is pending Kaggle |

# Project EUREKA — RESULTS (OFFLINE)

**Analyzed:** 2026-11-03 ~1:27–1:28 PM America/New_York  
**QPU used:** **0 s**  
**Prereg:** [`PREREG.md`](PREREG.md)  
**Fingerprint:** `db17a46f4b284f48`  
**Reconcile fingerprint:** `0540ec59b35d3dfd`  
**Artifacts:** `models/qdr_reconciled.json`, `results/eureka_full.json`, `results/synthetic_sanity.json`, `audit/RECONCILIATION.md`

## Plain-language summary (<200 words)

Offline equation search on archived `ibm_fez` data (no new QPU). First, one frozen joint-XY loader reconciled QDR: **T2\*=80.50 µs** (legacy X-only was 75.64), **η=−9.145 kHz**. Synthetic gate passed (planted Ramsey recovered; null did not false-discover under BIC).

On Ramsey **test** delays `{60,100}` µs (scored once): fitted Ramsey (B2) NLL **3883.09** bits beats cal-T2 (**3930**) and ideal (**4853**). AI search’s val winner (product exp×Gaussian envelope) ties B2 on test (Δ≈−0.013, CI includes 0) — **not** a new law. Random grammar search loses badly. A **known** drift-detuning model (B5) slightly beats B2 on test (Δ≈−0.15 bits, CI excludes 0) but is a reparameterized Ramsey with ω(t)=ω₀+αt, not novel.

Process time-varying A(t) improves **val** Bloch L2 but **worsens test** → overfit; does **not** explain the QDR semigroup failure. ZZ η still helps held neighbor Ramsey. Autocarto stays a null control. CET frozen audit unchanged (4.443 vs pair 4.468). **No offline discovery triggers the ≤40 s QPU validation.**

---

## 1. QDR reconciliation (classical only)

| Quantity | Canonical (joint XY) | Legacy disagreement |
| --- | ---: | --- |
| Ramsey \(T_2^*\) | **80.497 µs** | 75.642 µs (X-only) |
| Echo \(T_2\) | **84.437 µs** | ~84.3–84.4 (agreed) |
| ω | −0.004881 rad/µs | ≈0 in X-only |
| ZZ η | **−0.05746 rad/µs = −9.145 kHz** | −0.0533 rad/µs (~−8.44 kHz) other fitter |

**Cause:** same raw counts; different classical fitters/units — not two QPU runs. Details: `audit/RECONCILIATION.md`.

## 2. Synthetic sanity

| Check | Result |
| --- | --- |
| Planted Ramsey recovery | **PASS** (T rel-err≈0.032, \|Δω\|≈1.6e-4) |
| Null false discovery (BIC+amp gate) | **PASS** (no claim) |
| Gate | **PASS** |

## 3. Task R — Ramsey scoreboard (test once)

Splits: train `{0,2,5,10,20,40,80}` · val `{7,30}` · **test `{60,100}`**.

| Model | Test NLL (bits) | Test TVD | k | Known form? |
| --- | ---: | ---: | ---: | --- |
| B0 ideal | 4853.39 | 0.177 | 3 | yes |
| B1 cal \(T_2\) | 3930.30 | 0.053 | 3 | yes |
| **B2 fitted Ramsey** | **3883.09** | 0.0140 | 4 | yes |
| B3 black-box affine (equal k) | 3890.78 | 0.029 | 4 | no |
| **B5 drift ω(t)** | **3882.78** | 0.0123 | 5 | yes (B5) |
| AI (product env; val winner) | 3883.06 | 0.0139 | 5 | yes |
| Random grammar (equal budget 60) | 4199.36 | 0.117 | 6 | no |

Paired bootstrap ΔNLL vs B2 (negative ⇒ better than B2):

| vs B2 | Δ mean | 95% CI | excludes 0? |
| --- | ---: | --- | --- |
| B5 drift | −0.154 | [−0.256, −0.052] | **yes** |
| AI product | −0.013 | [−0.030, +0.005] | no |
| B1 cal | +23.6 | excludes 0 (worse) | yes |
| Random | +158 | excludes 0 (worse) | yes |

**Leakage:** test delays never used in fit/selection. Winner selected on **val** (AI product); test confirms it is not significantly better than B2.

**Novelty:** AI did **not** find a non-reparameterized new equation. Best test point estimate is **B5 drift**, a standard chirped-detuning Ramsey — label **KNOWN FORM**.

## 4. Hypotheses

| ID | Result | Note |
| --- | --- | --- |
| H1 AI beats B2 on test | **FAIL** | CI includes 0 |
| H2 non-known-form win | **FAIL** | val winner is product envelope (known family) |
| H3 drift explains semigroup | **FAIL** | process A(t) val L2 0.050 vs static 0.076, but **test** 0.177 vs 0.089 (overfit). Autocarto already null on pulse memory |
| H4 autocarto no false discovery | **PASS** | no directed-K claim |

## 5. ZZ / qec_map / autocarto

- **ZZ test:** with η NLL 3547 vs no-η 4179 (η kept; known interaction).
- **qec_map frozen:** CET test NLL **4.4426** vs pairwise **4.4675** vs indep **4.8025** (bits/shot); unchanged provisional H3.
- **Autocarto:** hardware null; EUREKA adds no pulse-response equation.

## 6. Proposed QPU validation (**NOT RUN**)

Offline triggers (`H1∧H2`) are **false**, so this stays a design only:

| Item | Plan |
| --- | --- |
| Cap | **≤40 s** · remaining assume 412 · after ≥372 ≥ reserve 90 |
| Backend / qubit | `ibm_fez` / 45 |
| Circuits | Ramsey XY at **new** delays `{3,12,25,45,70,90}` µs (12 pubs) ± short echo subset |
| Shots | 1024 |
| Rule | Freeze equation params; write predicted \(P_{0X},P_{0Y}\) **before** submit; score NLL/TVD once |
| When to run | Only if a future offline pass gets non-known-form test win with CI+BIC |

## 7. Limitations

1. Ramsey test has only **2** delay conditions — bootstrap CIs are thin.
2. Grammar GP without PySR/Julia is a limited search; equal budget vs random still informative.
3. Process “semigroup” of \(e^{At}\) is identically zero; empirical QDR residual (~0.20) is the relevant number and remains unexplained by autocarto pulses or a test-safe A(t) drift.
4. No claim of global novelty vs Lindblad learning / process tensors / symbolic regression literature.

## Files

| Path | Role |
| --- | --- |
| `PREREG.md` | Locked before search |
| `load_data.py` | Frozen splits + raw counts |
| `reconcile_qdr.py` | Joint-XY canonical params |
| `search.py` | Templates + GP + random baseline |
| `run_eureka.py` | Offline orchestration |
| `results/eureka_full.json` | Full numbers |

---

## 8. QPU validation (Amendment A1, RUN)

Added 2026-11-04 from `results/qpu_val_score.json` (scored once 2026-11-03T13:46:48.968278-05:00). Job `dbl2nr56p51s73cnlah0` on `ibm_fez` qubit 45, 7 s QPU, 405 s remaining after. Frozen predictions SHA-256 `893e48eb58f273a3dbecfdbe75615cfc8403204617c3013cc4c4e81aba9ace4a`.

New delays (µs): 3.0, 12.0, 25.0, 45.0, 70.0, 90.0; anchors: 0.0, 40.0.

| Model | New-delay NLL (bits) | TVD | Δ vs B2 | 95% CI | Holm sig |
| --- | ---: | ---: | ---: | --- | --- |
| AI_val_winner_product | 10267.69 | 0.1158 | -0.176 | [-0.35, -0.04] | True |
| B2_fitted_ramsey | 10268.75 | 0.1159 | ref | | |
| B5c_drift_continues | 10275.15 | 0.1156 | +1.068 | [-3.14, 5.75] | False |
| B5r_freq_recentered | 10358.26 | 0.1189 | +14.918 | [3.63, 26.95] | True |
| B1_cal_T2 | 10446.13 | 0.1264 | +29.564 | [-6.25, 68.13] | False |
| RAND_winner | 11058.63 | 0.1670 | +131.648 | [20.81, 258.82] | True |
| B0_ideal | 12104.77 | 0.1907 | +306.004 | [52.34, 582.47] | True |

Drift check: B5c claim win = False (CI excludes 0: False). B5r CI excludes 0: True but point estimate worse than B2.

**Readout:** on the six fresh delays the AI val-winner (product exp×Gaussian envelope) beats fitted Ramsey B2 by 0.18 bits total out of ~10,268 (CI [-0.35, -0.04], Holm p=0.003), a statistically resolved but practically negligible edge from a paired bootstrap over only 6 conditions. It is a known envelope family, so offline H2 (non-known-form) still fails and no new equation is claimed. The offline drift edge (B5c) does not replicate (Δ +1.07, CI includes 0); B5r is significantly worse than B2.

---

## 9. Why every model's TVD jumped ~0.014 → ~0.116 (offline audit, 2026-11-04, no QPU)

Script: `audit/drift_investigation.py` → `audit/drift_investigation.json`.

**(1) Pipeline/scoring bug? No evidence of one.** Same `ramsey_xy` circuits (`qdr/circuits_qdr.py`), same 1-clbit '0'/'1' keys, same P0 = n0/n (shots 1024 each), same TVD = ½(mean|ΔP0X|+mean|ΔP0Y|). The t=0 anchor agrees across runs (P0X 0.970→0.988, P0Y 0.529→0.494), so basis/bit-order/normalization are consistent. The X channel decays almost as predicted; the miss is almost entirely in Y.

**(2) Real hardware change, from the anchors and full fit.**

| | QDR run (11-03, ~10:49 AM ET) | Validation (11-03, ~1:46 PM ET) |
| --- | ---: | ---: |
| P0Y at t=40 µs | 0.446 | **0.657** |
| Detuning | −0.94 ± 0.10 kHz | **+2.04 ± 0.07 kHz** |
| V0 | 0.92 | 0.96 |
| T2* (joint XY fit) | 83 ± 4 µs | 159 ± 12 µs (weakly constrained, 8 points) |

The detuning moved ~3 kHz and flipped sign (>20σ). IBM's calibration `last_update` changed from 10:23 AM ET to 1:30 PM ET, i.e. **the backend was recalibrated ~16 min before the validation job**, which plausibly re-set the qubit's drive frequency. (The new snapshot failed to read q45 properties, `BackendPropertyError`, so T1/T2/frequency can't be compared directly.) The T2* change is suggestive but not reliable.

**(3) Anchor-only refit.** Keeping old V0/T2*, refitting only frequency+phase on the t=0 and t=40 anchors cuts the new-delay TVD from 0.120 → **0.055** (gap mostly closed); a full refit on all 8 points reaches 0.009 (ceiling; in-sample).

**Conclusion: real drift (frequency re-set at recalibration), not a bug.** The equation comparisons on this job really test "who survives a recalibration", not physics. The leftover ~0.05 after the anchor refit likely reflects a coherence/envelope change that two anchors can't pin down.

**Proposed follow-up (NOT RUN, ≤30 s):** same-job anchor-calibrated validation, i.e. 4 anchor delays (0, 20, 40, 60 µs) to refit detuning, plus 6 fresh held-out delays, XY, 1024 shots (20 circuits, ~6–8 s), repeated 3× across a calibration boundary (≤25 s total).


## 10. Amendment A2 — recalibration follow-up (JOB1)

**Completed:** 2026-11-05T08:17:17.945313-05:00 America/New_York  
**Jobs:** Block A `dbm7gl9kbkrc73cp0j2g` (8 s), Block B `dbm7tgu74qds73drq310` (8 s). Total used **16 s**. Remaining after JOB1: **389 s**.  
**Wait:** 1200 s — **no** `last_update` change (still `2026-11-05 12:27:03+00:00`). Block B = time-separated **same-epoch** control (H-A2.3).

| Quantity | Block A | Block B |
|---|---:|---:|
| Detuning freq (kHz) | 1.8497 | 1.4997 |
| T2* (µs) | 147.35 | 140.27 |
| Re-anchor TVD (frozen metric) | 0.0259 (A vs prior freeze context) | re-fit TVD 0.0161 |

**Hypotheses (frozen analyzer sha256 `6de9348eb209…`):**
- H-A2.1 (anchors recoverable): **PASS**
- H-A2.2 (held-out after recal): **N/A / false** — no recalibration occurred
- H-A2.3 (same-epoch stability): **FAIL_unexpected_drift_same_epoch** — freq A→B 1.85→1.50 kHz without reported recal


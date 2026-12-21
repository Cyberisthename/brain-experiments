# SQD-SPIN-24 results

Locked protocol in `PLAN.md` (section “LOCKED PROTOCOL — SQD-SPIN-24”) and `PLAN.freeze` (9:54:11 AM EST, Nov 12, 2026), before the QPU job. This file reports that frozen analysis once. No IBM calls were made for this write-up, and no job was resubmitted.

## System and why N2 was used

The approved 24-qubit test is **N2 6-31G, R = 1.6 Å, CAS(10e,12o)** — a recorded fallback, not a post-hoc swap after hardware data arrived. `FALLBACK_DECISION.md` (first written 9:36 AM EST Nov 12; rewritten 9:52 AM EST after a box reboot wiped the first copy) records the decision **before any SQD job was built or submitted**:

- The intended [Co4O4(OH)4(H2O)8]2+ triplet ROHF setup failed. Attempt 1 oscillated ±5 mHa and did not converge. Attempt 2 was too slow on the shared box (~3+ min/cycle) with no convergence guarantee and was stopped.
- A read-only IBM job list at 9:47 AM EST showed no SQD job yet (newest job 2026-11-06).
- The earlier neutral-Co4O4 finding (closed shell; lowest triplet +6.9 eV in CAS(12,12)) is unchanged.

Exact references (`run_n2/system_ref.json`): E(S=0, Ms=0) = −108.877114 Ha; lowest Ms=1 (S=1, ⟨S²⟩=2.000) = −108.817076 Ha; **S–T gap 60.04 mHa**.

## QPU job (already finished; not touched)

| Item | Value |
|---|---|
| Job id | `dbqt6onv5hds73dgm880` |
| Backend | ibm_fez (kingston had lower median CZ but 58 pending jobs, so the locked rule kept fez) |
| Circuits | 2 PUBs, 50,000 shots each, XY4 DD, 50×1,000 gate twirls, 60 s cap |
| Transpile | Ms0: 430 CZ, 2Q depth 60, 7.88 µs, ΠF_CZ = 0.304; Ms1: 389 CZ, 2Q depth 46, 6.71 µs, ΠF_CZ = 0.426 |
| Created / running / finished (EST) | 9:55:30 / 9:55:31 / 9:56:15 AM EST, Nov 12, 2026 (from UTC timestamps in `job_metrics.json`) |
| Execution / billed | 26.49 s execution; **29 s billed** |
| Usage after this job (`usage_after.json`, snapshot 9:57:51 AM EST) | **297 s used / 600 s limit, 303 s remaining** in the window 10:57:51 AM EDT Oct 15 → 9:57:51 AM EST Nov 12, 2026 |

## Analysis status

Process pid 41467 was **not running**. `run_n2/analysis.log` and `run_n2/analysis_rows.json` were already complete at 4:13:49 PM EST: **264/264** locked rows (2 sectors × 3 D × (4 sampled arms × 5 seeds × 2 spin modes + 2 deterministic arms × 2 spin modes)), no missing or duplicate configs. Only the locked `run/summarize.py` (then presentation-only `run/make_tables.py`) was run, at nice 19, with `OUT=run_n2`. No analysis settings were changed. Output: `run_n2/summary.json`.

## Arms table

Error is E − E_exact in mHa. Sampled arms: mean ± 95% CI (1.96·s.e., n=5 seeds). Deterministic arms: a single value. ⟨S²⟩ / Var(S²) and dim are means over those seeds (or the single deterministic result). Criteria use the **spin-target** columns (spin_sq = 0 in Ms=0, 2 in Ms=1).

### Sector Ms0

| D | arm | no penalty | ⟨S²⟩ / Var | spin_sq=0 | ⟨S²⟩ / Var | dim |
|---|---|---|---|---|---|---|
| 2500 | qpu | 32.21 ± 0.00 (n=5) | 0.010 / 0.060 | 32.34 ± 0.00 (n=5) | 0.007 / 0.041 | 2500 |
| 2500 | uniform | 167.06 ± 1.48 (n=5) | 0.114 / 0.670 | 157.36 ± 26.35 (n=5) | 0.022 / 0.131 | 2500 |
| 2500 | noise_standin | 113.64 ± 42.07 (n=5) | 0.072 / 0.425 | 82.76 ± 13.90 (n=5) | 0.012 / 0.074 | 2500 |
| 2500 | noiseless | 141.71 ± 0.00 (n=5) | 0.561 / 3.054 | 154.15 ± 0.00 (n=5) | 0.126 / 0.741 | 441 |
| 2500 | classical_SCI_topk | 19.05 (det.) | 0.018 / 0.113 | 19.28 (det.) | 0.010 / 0.060 | 2500 |
| 2500 | oracle_FCI_topk | 19.05 (det.) | 0.018 / 0.113 | 19.28 (det.) | 0.010 / 0.060 | 2500 |
| 10000 | qpu | 16.83 ± 0.15 (n=5) | 0.008 / 0.049 | 17.00 ± 0.19 (n=5) | 0.006 / 0.035 | 10000 |
| 10000 | uniform | 73.39 ± 30.66 (n=5) | 0.036 / 0.217 | 77.94 ± 27.87 (n=5) | 0.027 / 0.163 | 10000 |
| 10000 | noise_standin | 58.01 ± 8.49 (n=5) | 0.024 / 0.144 | 66.74 ± 3.40 (n=5) | 0.010 / 0.059 | 10000 |
| 10000 | noiseless | 141.71 ± 0.00 (n=5) | 0.561 / 3.054 | 154.15 ± 0.00 (n=5) | 0.126 / 0.741 | 441 |
| 10000 | classical_SCI_topk | 7.42 (det.) | 0.005 / 0.033 | 7.48 (det.) | 0.003 / 0.020 | 10000 |
| 10000 | oracle_FCI_topk | 7.32 (det.) | 0.005 / 0.033 | 7.38 (det.) | 0.003 / 0.020 | 10000 |
| 40000 | qpu | 6.90 ± 0.08 (n=5) | 0.006 / 0.034 | 6.80 ± 0.08 (n=5) | 0.004 / 0.022 | 40000 |
| 40000 | uniform | 28.26 ± 7.62 (n=5) | 0.023 / 0.143 | 34.59 ± 12.75 (n=5) | 0.011 / 0.070 | 40000 |
| 40000 | noise_standin | 24.37 ± 9.06 (n=5) | 0.023 / 0.137 | 23.22 ± 5.34 (n=5) | 0.010 / 0.061 | 40000 |
| 40000 | noiseless | 141.71 ± 0.00 (n=5) | 0.561 / 3.054 | 154.15 ± 0.00 (n=5) | 0.126 / 0.741 | 441 |
| 40000 | classical_SCI_topk | 1.93 (det.) | 0.001 / 0.010 | 1.95 (det.) | 0.001 / 0.007 | 40000 |
| 40000 | oracle_FCI_topk | 1.95 (det.) | 0.001 / 0.010 | 1.96 (det.) | 0.001 / 0.007 | 40000 |

### Sector Ms1

| D | arm | no penalty | ⟨S²⟩ / Var | spin_sq=2 | ⟨S²⟩ / Var | dim |
|---|---|---|---|---|---|---|
| 2500 | qpu | 42.45 ± 0.08 (n=5) | 2.025 / 0.198 | 42.90 ± 0.06 (n=5) | 2.012 / 0.076 | 2500 |
| 2500 | uniform | 128.89 ± 30.18 (n=5) | 2.049 / 0.265 | 130.01 ± 29.65 (n=5) | 2.030 / 0.143 | 2500 |
| 2500 | noise_standin | 48.35 ± 3.08 (n=5) | 2.010 / 0.059 | 50.68 ± 5.34 (n=5) | 2.008 / 0.046 | 2500 |
| 2500 | noiseless | 59.00 ± 0.00 (n=5) | 2.031 / 0.229 | 59.55 ± 0.00 (n=5) | 2.015 / 0.103 | 484 |
| 2500 | classical_SCI_topk | 19.36 (det.) | 2.010 / 0.071 | 19.45 (det.) | 2.008 / 0.053 | 2500 |
| 2500 | oracle_FCI_topk | 19.35 (det.) | 2.010 / 0.073 | 19.45 (det.) | 2.008 / 0.054 | 2500 |
| 10000 | qpu | 25.89 ± 0.03 (n=5) | 2.015 / 0.097 | 26.10 ± 0.04 (n=5) | 2.008 / 0.043 | 10000 |
| 10000 | uniform | 77.69 ± 27.05 (n=5) | 2.045 / 0.320 | 79.68 ± 13.52 (n=5) | 2.013 / 0.060 | 10000 |
| 10000 | noise_standin | 36.19 ± 0.74 (n=5) | 2.010 / 0.067 | 35.46 ± 1.34 (n=5) | 2.006 / 0.035 | 10000 |
| 10000 | noiseless | 59.00 ± 0.00 (n=5) | 2.031 / 0.229 | 59.55 ± 0.00 (n=5) | 2.015 / 0.103 | 484 |
| 10000 | classical_SCI_topk | 6.37 (det.) | 2.003 / 0.024 | 6.40 (det.) | 2.003 / 0.017 | 10000 |
| 10000 | oracle_FCI_topk | 6.35 (det.) | 2.003 / 0.024 | 6.38 (det.) | 2.003 / 0.017 | 10000 |
| 40000 | qpu | 11.16 ± 1.45 (n=5) | 2.006 / 0.035 | 10.49 ± 1.51 (n=5) | 2.004 / 0.022 | 40000 |
| 40000 | uniform | 16.58 ± 2.29 (n=5) | 2.009 / 0.056 | 17.58 ± 2.63 (n=5) | 2.006 / 0.030 | 40000 |
| 40000 | noise_standin | 17.74 ± 0.64 (n=5) | 2.012 / 0.088 | 15.68 ± 1.61 (n=5) | 2.005 / 0.029 | 40000 |
| 40000 | noiseless | 59.00 ± 0.00 (n=5) | 2.031 / 0.229 | 59.55 ± 0.00 (n=5) | 2.015 / 0.103 | 484 |
| 40000 | classical_SCI_topk | 1.67 (det.) | 2.001 / 0.006 | 1.68 (det.) | 2.001 / 0.004 | 40000 |
| 40000 | oracle_FCI_topk | 1.69 (det.) | 2.001 / 0.005 | 1.69 (det.) | 2.001 / 0.004 | 40000 |

### Singlet–triplet gap (mHa), exact = 60.04

| D | arm | gap with spin targets | gap no penalty |
|---|---|---|---|
| 2500 | qpu | 70.59 | 70.28 |
| 2500 | uniform | 32.68 | 21.86 |
| 2500 | noise_standin | 27.96 | −5.25 |
| 2500 | noiseless | −34.57 | −22.67 |
| 2500 | classical_SCI_topk | 60.21 | 60.35 |
| 2500 | oracle_FCI_topk | 60.20 | 60.34 |
| 10000 | qpu | 69.14 | 69.10 |
| 10000 | uniform | 61.78 | 64.34 |
| 10000 | noise_standin | 28.76 | 38.21 |
| 10000 | noiseless | −34.57 | −22.67 |
| 10000 | classical_SCI_topk | 58.96 | 58.99 |
| 10000 | oracle_FCI_topk | 59.04 | 59.07 |
| 40000 | qpu | 63.72 | 64.29 |
| 40000 | uniform | 43.03 | 48.35 |
| 40000 | noise_standin | 52.50 | 53.41 |
| 40000 | noiseless | −34.57 | −22.67 |
| 40000 | classical_SCI_topk | 59.77 | 59.78 |
| 40000 | oracle_FCI_topk | 59.77 | 59.78 |

## Preliminary Ms0 numbers vs locked metrics

Compared to the earlier unofficial Ms0 (spin-target) figures, against `run_n2/summary.json`:

| Claim | Locked result | Verdict |
|---|---|---|
| QPU 32.3 mHa at D=2.5k | 32.34 ± 0.00 | confirmed |
| QPU 17.0 mHa at D=10k | 17.00 ± 0.19 | confirmed |
| (D=40k was not in the preliminary set) | QPU 6.80 ± 0.08 | new, complete |
| uniform 157 / 78 | 157.36 ± 26.35 at D=2.5k; 77.94 ± 27.87 at D=10k (34.59 ± 12.75 at D=40k) | confirmed at the two quoted D |
| noise stand-in 58–67 | that band is only D=10k (58.01 no-penalty, 66.74 spin-target). At D=2.5k spin-target is 82.76 ± 13.90; at D=40k it is 23.22 ± 5.34 | correct only for D=10k; do not use 58–67 as a general range |
| noiseless ~150 | 154.15 at every D (subspace stuck at dim 441) | confirmed |
| classical SCI 19 / 7.5 | 19.28 at D=2.5k; 7.48 at D=10k (1.95 at D=40k) | confirmed at the two quoted D |
| oracle 7.4 | 7.38 at D=10k (19.28 at D=2.5k, same as SCI; 1.96 at D=40k) | confirmed at D=10k |

The noiseless LUCJ arm is weak because the ansatz samples a tiny support (mean dim 441 in Ms0, 484 in Ms1 at every D). Hardware noise spreads the bitstrings and lets SQD use the requested subspace size; that is why QPU beats both noiseless LUCJ and the noise stand-in, and it is **not** a claim that QPU beats a strong classical selected-CI baseline.

## Preregistered criteria and verdict

Locked tests, Ms=0 with spin_sq = 0 unless noted; no post-hoc changes.

1. **Quantum signal (QPU vs uniform):** err(uniform) − err(QPU) > 1.96·√(se_Q² + se_U²) at ≥ 2 of 3 D.  
   Result: **true, true, true** at D = 2.5k / 10k / 40k. **Passed.**

2. **Usefulness (QPU vs classical SCI top-k):** err(QPU) ≤ err(SCI) + 1.96·se_Q at ≥ 2 of 3 D.  
   Result: **false, false, false** (32.34 vs 19.28; 17.00 vs 7.48; 6.80 vs 1.95). **Failed.** Classical SCI is better at every matched D, and nearly ties the FCI-oracle top-k arm.

3. **Spin + gap, QPU arm at D = 40k:** |⟨S²⟩ − target| < 0.01 and Var(S²) < 0.01 in both sectors, and |gap − 60.04 mHa| < 5 mHa.  
   Result: ⟨S²⟩_Ms0 = 0.0037, ⟨S²⟩_Ms1 = 2.0039 (both within 0.01 of target); Var(S²) = 0.0225 (Ms0) and 0.0218 (Ms1), **both above 0.01**; gap = 63.72 mHa, |gap − 60.04| = 3.68 mHa (within 5). Spin purity fails, so criterion 3 **failed**.

**Honest verdict:** Criterion 1 passed, so this is **not** a null result and **not** a replication of the audit finding that hardware samples are no better than uniform. The QPU samples are a better SQD source than uniform random, the noise stand-in, and noiseless LUCJ at every D in Ms=0 with the spin target. Criteria 2 and 3 failed: classical selected CI still wins at matched dimension, and QPU spin variances miss the frozen 0.01 cutoff even though the S–T gap at D=40k is within 5 mHa of FCI. This is a small, preregistered 24-qubit N2 control result — not a Co4O4 result, and not a claim of beyond-classical accuracy.

`summary.json` sets `"null": false`. The locked protocol ties “no further QPU spend on this line” to a null (criterion 1 fail). That null condition was not met; this write-up still does not approve or submit any further QPU job.

## Usage left

After job `dbqt6onv5hds73dgm880` (29 s billed): **303 s remaining** (297 s used of 600 s), per `run_n2/usage_after.json`. That figure was not re-checked on IBM for this report.

# QEC-map audit provenance (no QPU)

**Audit date:** 2026-11-03 ~11:00 AM America/New_York  
**Frozen script:** `analyze_qec_frozen.py`  
**Determinism:** `audit/summary_run1.json` and `audit/summary_run2.json` share fingerprint  
`ef22f9484bbcf3df386ed279fb916e9058014277351abb9f0b67ab9349bfeaab`.

## Timeline of on-disk artifacts (box clock = America/New_York / UTC-5 label; mtimes below are UTC)

| UTC mtime | Artifact | Role |
| --- | --- | --- |
| 15:34 | `analyze_qec.py` | Only analysis source left on disk before audit |
| 15:36 | `data/analyze.log`, `models/cet.json`, `models/pairwise.json` | **Pass A** (first full run of `analyze_qec.py`) |
| 15:38 | `models/cet_exact.json`, `models/pairwise_exact.json`, `results/models.json`, `figs/models_nll.png` | **Pass B** (exact-MLE path; **no matching source remains**) |
| 15:39 | `RESULTS.md`, `results/summary.json` | Written from Pass B numbers |

No git history under `/workspace/ibmq`.

## What produced which numbers

### Pass A → `data/analyze.log` (archive discrepancy)

- `nll_independent` used `np.log` **without** `/ln(2)` → independent test NLL reported as **3.3288 nats**.
- Pairwise / CET used exact enumeration NLL in **bits** (~4.47).
- Unit mismatch made BIC prefer **independent** and made `cet_vs_indep` look largely negative.
- CET fit was PL-initialized greedy with **`max_trip=5` call-site**; saved `models/cet.json` kept only **3** triplets → test NLL **4.4711** vs pairwise **4.4667** (CET slightly worse).
- Aer `NoiseModel.from_backend` + full-backend transpile failed: `CircuitTooWideForTarget` (156q > sim coupling max 29).

### Pass B → `RESULTS.md` / `results/models.json` (superseded claim)

- Numbers match **exact-MLE CET with 6 triplets** (train NLL 4.1138169, BIC 105323.24, test 4.4334).
- Reproduced exactly by frozen script stopped at the 6-trip greedy checkpoint.
- Source that wrote `*_exact.json` / `pairwise_ising_exactMLE` keys is **not** present; current `analyze_qec.py` cannot emit those filenames/keys.
- `aer_local_noise_model` test NLL 5.4788 in Pass B is a local proxy (not the failed full Aer job).

### Frozen audit (this work)

- Prereg: `nperm=2000`, depth-8 holdout, greedy triplets under **train BIC** with exact enum NLL.
- Independent NLL in **bits**.
- Aer: patch-only 8q `NoiseModel` from `calibration_current_fez.json` (no QPU).
- Greedy BIC continued past 6 → **8** triplets (BIC still improving); test NLL **4.4426**.

## Other methodology issues (user-flagged)

| Issue | Finding |
| --- | --- |
| Prereg 2000 perms vs code 1000 | Confirmed: `perm_test_mi(..., nperm=1000)` at call site; p≈0.000999 = 1/(1000+1) floor |
| Report 6 triplets vs `max_trip=5` | Pass A call used 5; Pass B / report used 6-trip exact model; frozen greedy selects 8 under uncapped BIC |
| Crosstalk n=4 seeds | Confirmed; CIs are bootstrap over 4 paired seeds only |

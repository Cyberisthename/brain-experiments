# NEURON-10 — IBM QPU budget (verified from local files only; NO query, NO job)
Audit: 2026-11-06 ~9:05 AM ET. Token: IBM_QUANTUM_TOKEN is present in env (value not read/printed). Not used.

## Latest recorded usage-API reading
- Source: /workspace/physics/einsteinq/data/usage_after.json (EINSTEIN-Q, job dbmcnfm74qds73ds2oe0)
- Queried 2026-11-05 ~1:39 PM ET: consumed 255 s / limit 600 s -> **remaining 345 s**
- No later QPU job artifacts found on box (newest IBM usage file is this one; N4-QPU pilot and QMS-1 at 2026-11-05 evening were sim-only).
- Caveat: that record's usage_period was 2026-10-08T18:39Z -> 2026-11-05T18:39Z (= query time), so the window may be rolling or may have reset. TRUE current balance is UNVERIFIED; a read-only usage query (no job) would be needed before any future submit.

## Ledger (usage-API remaining, ET)
| When (ET) | Project | Backend | Charged | Remaining after |
|---|---|---|---:|---:|
| 11-03 ~10:01 | ibmq CHSH/sim compare | ibm_marrakesh | 6 s | — |
| 11-03 ~10:15 | QCE v1 (QAOA-8 MaxCut, HEA) | ibm_fez | 10 s | ~584 |
| 11-03 ~10:30-40 | QEC_MAP | ibm_fez | 37 s | 547 |
| 11-03 10:44-11:16 | QDR (A/B/C) | ibm_fez | 73 s | 474 |
| 11-03 ~1:00 PM | AUTOCARTO | ibm_fez | 62 s | 412 |
| 11-03 | EUREKA (offline) | — | 0 s | — |
| 11-05 ~8:05 AM | EUREKA recal_B | ibm_fez | (412->389) | 389 |
| 11-05 ~8:15 AM | Nitrogenase JOB2 FBSC CHSH | ibm_fez | 39 s (cap 30, OVERRUN) | 350 |
| 11-05 ~1:39 PM | EINSTEIN-Q | ibm_fez | 5 s | **345** |

Sources: ibmq/RESULTS.md, ibmq/qce_v1/RESULTS.md, ibmq/qec_map/data/usage_log.json, ibmq/qdr/share/usage.json, ibmq/autocarto/RESULTS.md, ibmq/eureka/data/usage_after_recal_B.json, ibmq/nitrogenase_honest/job2_qpu_candidates/JOB2_RESULTS.md, physics/einsteinq/data/usage_after.json.

## Rules for N10
- Reserve >= 90 s (user rule). Spendable at most 345-90 = 255 s, but any N10 cap should be <= 40 s.
- Lesson from JOB2: shot fallback overran cap by 30%. Any future submit must hard-assert shots per pub and estimate with the conservative 0.70 s/circuit@1024 rate.

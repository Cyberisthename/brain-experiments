# QDR A_ramsey — 14 s vs 28 s reconciliation

**Sources (no new QPU):**  
`/workspace/ibmq/qdr/data/collect.log`, `jobs_log.json`, `job_A_ramsey.json`, `usage_start.json`.

## Timeline (America/New_York)

| Event | Value |
| --- | --- |
| Usage before A | remaining **547 s**, consumed **53 s** (limit 600) |
| Submit A_ramsey | job `dbl02it6p51s73cngg0g`, 40 circuits × 1024 shots, ibm_fez |
| Dry-run heuristic | **8.8 s** (`0.22 × 40`) |
| After A (`collect.log`) | `spent=28s rem=519s` |
| `job.metrics()["usage"]["qpu_charge_time_seconds"]` | **14** |
| `circuits_execution_time_ns` | 11 839 776 512 ≈ **11.84 s** |

## Arithmetic

- Monthly counter delta: \(547 - 519 = 28\) s → matches `project_spent_after = consumed_after - 53`.
- Analyzer `A_ramsey.json` copied **metrics** charge → **14 s**.
- Collect log reported **usage API** project delta → **28 s**.

Both are “true” reads of different IBM fields. They disagree by **2×** on this job.

## Per-circuit factors @ 1024 shots

| Estimator | Seconds | s / circuit |
| --- | ---: | ---: |
| Heuristic (old QDR) | 8.8 | 0.22 |
| Circuit execution time | 11.84 | 0.296 |
| Job metrics `qpu_charge_time_seconds` | 14 | **0.35** |
| `svc.usage()` remaining drop | 28 | **0.70** |

## Interpretation (provisional)

1. Metrics `qpu_charge_time_seconds` was still `"status": "pending"` when saved — may finalize later; do not treat 14 as the sole billing truth.
2. Open-plan `usage()` remaining is what gates the reserve; **budget planning must follow usage delta**.
3. Possible contributors to 28 vs 14: session/overhead billing, delayed settlement of prior jobs into the same counter window, or a platform multiplier. Not resolved from client-side logs alone.
4. Old heuristic **0.22 underpredicted** both metrics (1.6×) and usage (3.2×).

## AUTOCARTOGRAPHY planning rule (locked)

- **Conservative (cap checks):** \(\hat t = 0.70\, N\, (\mathrm{shots}/1024)\).
- **Optimistic (lower bound only):** \(0.35\, N\, (\mathrm{shots}/1024)\).
- After first autocarto job, re-calibrate both factors from that job’s usage delta vs metrics before further submits.
- Never submit if `remaining - conservative_estimate < 90` or `project_spent + estimate > 120`.

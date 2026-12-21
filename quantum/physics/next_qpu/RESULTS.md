# SPECTATOR-DEPHASING — Results

**Verdict: A-only (model shortfall)**

Analyzed 2026-11-06T11:40:39.512280-05:00 (America/New_York). Job `dbmuo4674qds73dt0uog` on ibm_fez q45+q46.
QPU charge 13 s; usage delta consumed 13 s; remaining after 332 s.

## T2 / T2* fits (bootstrap 95% CI, 2000 resamples)
- n0 Ramsey (unheralded): 117.0 µs (95% CI 102.4–135.3, boot n=2000)
- n1 Ramsey (unheralded): 44.7 µs (95% CI 41.5–48.7, boot n=2000)
- n1 Ramsey postselect q46=1: 121.0 µs (95% CI 101.3–147.5, boot n=2000)
- n1 Ramsey postselect q46=0: 47.2 µs (95% CI 40.0–56.3, boot n=2000)
- n1 Hahn echo (unheralded): 79.0 µs (95% CI 69.6–91.3, boot n=2000)
- n1 Hahn echo postselect q46=1: 111.3 µs (95% CI 91.0–142.0, boot n=2000)

## Model checks
- Frozen telegraph prediction (pre-submit): 53.05 µs
- In-job η (w_n1 − w_n0): -0.056922553129307926 rad/µs
- QDR prior (do not recycle as today's scale): n0=74.0 µs, n1=42.7 µs
- Device-day note: Changed device day relative to QDR (today n0≈117 µs)
- Reason: postselected n1 overlaps n0 (telegraph/T1 decay explains the neighbor penalty); unheralded T2* is below the frozen 53 µs prediction so residual loss vs the simple model remains
- Limitation: Package has n1 echo only (no n0 echo). Echo postselect q46=1 overlaps n0 Ramsey, consistent with A. Do not recycle QDR 74.0/42.7 as today's absolute scale.

## Integrity
- No new QPU submit from this analysis
- No NEURON / JARVIS changes
- No quantum-advantage claim
- Prereg sha256: `db488ba4dc76c8082a6c4fe36f431dbb3805901eebaa8346ea087e8f411e64a0`

Artifacts: `data/counts_hw.json`, `data/analysis.json`, `data/job_metrics.json`

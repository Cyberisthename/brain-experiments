# AUTOCARTOGRAPHY — RESULTS

**Analyzed:** 2026-11-03 01:19 PM America/New_York  
**Backend:** ibm_fez · **Amendment:** A1 (held τ={8,20} locked before submit)  
**Frozen script:** `analyze_autocarto.py` (run twice; identical)  
**Fingerprint:** `41352877eb690f71`  
**Aer baseline:** **not used** (qec_map patch-Aer bug unverified on synthetic; excluded per PREREG)

## QPU usage (true)

| | Seconds |
| --- | ---: |
| Account remaining before | 474 |
| Account remaining after | 412 |
| **Project spent (usage API)** | **62** |
| Planning estimate (0.70 rate) | ~118 |
| Hard cap / reserve | 120 / ≥90 |

| Pass | Job id | Circuits | Est (0.70) | Metrics `qpu_charge` |
| --- | --- | ---: | ---: | ---: |
| screening | `dbl29s8nceqs73amsoog` | 148 | 51.8 | 26 |
| adaptive | `dbl2a7d6p51s73cnkl9g` | 32 | 11.2 | 7 |
| pairs | `dbl2aalgg49c73djt8h0` | 36 | 12.6 | 8 |
| validation | `dbl2aelgg49c73djt8m0` | 118 | 41.3 | 21 |

Metrics charge sum = **62 s** = usage-API project delta (unlike QDR A_ramsey’s 14 vs 28 split). At 512 shots the realized rate is ≈ **0.35 s/circuit@1024**, matching the old metrics factor; the 0.70 planning rate was conservative and safe.

## Synthetic gate (pre-submit, A1)

Recovery + null re-run after A1: H1/H2/H3 pass; null_gate_pass; K rel-Fro≈0.099. Fingerprint `de4dc49c0dc9f92a`.

## Hypothesis tests (hardware)

| Test | Result | Detail |
| --- | --- | --- |
| **H1** Directed response | **FAIL** | Holm rejects **0** / screening cells; neighbor rejects **0** (need ≥2 neighbor or ≥3 total) |
| **H2** Memory kernel | **FAIL** | ΔMSE static−K = 0.000420, CI [-0.000896, 0.001791] (includes 0); BIC prefers static (-15.12 vs K 11.05) |
| **H3** Higher-order L | **FAIL** | ΔMSE add−L = 8.53726e-05, CI [2.80987e-05, 0.000151341] excludes 0 but **BIC prefers additive** (44.69 vs L 69.58); perm p=0.0915 (not <0.05). Per PREREG: CI-without-BIC → not a full pass |

### Held-out model scores (singles)

| Model | Held MSE | Held NLL (bits) |
| --- | ---: | ---: |
| Independent (Δz=0) | 0.069278 | — |
| Static pairwise | 0.069683 | -0.7489 |
| K-only exp memory | 0.069287 | -0.7571 |

Independent ≈ K ≈ static on held MSE — no actionable directed memory signal under this design/budget.

### Pairs (H3)

| Model | Held MSE |
| --- | ---: |
| K-only additive | 0.279987 |
| K+L | 0.279901 |

Largest demodulated \|K\| cells (not significant under Holm): j=37 τ=8 \|K\|=0.0841 p=0.009, j=48 τ=20 \|K\|=0.0594 p=0.097, j=47 τ=8 \|K\|=0.0533 p=0.152, j=25 τ=8 \|K\|=0.0517 p=0.170, j=46 τ=8 \|K\|=0.0516 p=0.172.

## QDR semigroup link

H2 failed; identity \|z\| mean≈0.673 with std≈0.043 (raw, few unique identity IDs — see limitation). **Data do not support** timed spectator pulses / memory kernels as an explanation of the QDR semigroup failure; more consistent with weak crosstalk under 512 shots or drift/other mechanisms outside this intervention set.

## Limitations (honest)

1. **Identity circuit name collisions** dropped repeated `id_inter` counts within a job (25 duplicate pub names). Drift TVD under-powered; H1 σ from fewer identities.
2. Screening used 2-phase cycling; adaptive added quadratures only on fit τ∈{2,48}.
3. Effects at the \|K\|≈0.05–0.08 level are below Holm power at n=512 for 28 cells.
4. No Aer comparator (known patch bug).
5. Null result is informative: additive/static/independent suffice for this patch under the locked budget.

## Artifacts

- `PREREG.md` (A1), `USAGE_RECONCILIATION.md`
- `data/job_*.json`, `data/counts_*.json`, `share/` mirrors, `share/calibration_snapshot.json`
- `results/hardware_eval_run1.json`, `run2.json`, `synthetic_recovery.json`
- Jobs: screening `dbl29s8nceqs73amsoog`, adaptive `dbl2a7d6p51s73cnkl9g`, pairs `dbl2aalgg49c73djt8h0`, validation `dbl2aelgg49c73djt8m0`

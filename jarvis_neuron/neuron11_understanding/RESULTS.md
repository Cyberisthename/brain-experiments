# NEURON-11 Understanding Engine — Official Results

**Decision: INCONCLUSIVE** (prereg wording: NOT SUPPORTED)

Finished 2026-11-06 11:01:04 EST (America/New_York). Run id `20261106_110055_EST`.

This study does **not** claim genuine understanding. It tests whether a Situation Model built before reasoning improves interpretation and downstream answers on a frozen natural-language gold set.

## Win-rule clauses
- `1_downstream_acc`: PASS
- `2_cwr`: PASS
- `3_interpretation`: PASS
- `4_missing_vs_false`: FAIL
- `5_act_penalties`: PASS
- `6_ambiguity`: PASS
- `7_paraphrase`: FAIL
- `8_regression`: PASS
- `9_statistics`: PASS

## Primary slice S (n=25) — downstream
| Arm | Accuracy | Coverage | CWR | Interpretation |
|---|---:|---:|---:|---:|
| A1 | 0.160 | 0.000 | undefined | undefined |
| A2 | 0.760 | 0.600 | 0.000 | 0.600 |
| A3 | 0.760 | 0.720 | 0.167 | 0.480 |
| A4 | 1.000 | 0.600 | 0.000 | 0.720 |
| jarvis_cad (report only) | 0.080 | — | 0.920 | — |

## Regression R (n=8)
| Arm | Accuracy | CWR |
|---|---:|---:|
| A1 | 0.000 | undefined |
| A2 | 1.000 | 0.000 |
| A3 | 1.000 | 0.000 |
| A4 | 1.000 | 0.000 |

## Other win-clause numbers
- Missing-vs-false A4 vs A2 (u030–u036): 1.000 vs 1.000
- false_abstain_or_clarify_rate on gold_act=answer in S: A4=0.000, A2=0.000
- A4 bare_clarify (all 40): 0
- forced_unique_rate on must_keep_rivals: A4=0.000, A3=1.000
- paraphrase_consistency: A4=0.333, A2=0.333; vacuous_A4=5

## Family F1 (Holm–McNemar on S downstream)
- A4_vs_A2: n01=0, n10=6, raw_p=0.03125, Holm_p=0.03125
- A4_vs_A1: n01=0, n10=21, raw_p=9.53674e-07, Holm_p=1.90735e-06

## Family F2 (report only)
{
  "A4_vs_A3_downstream_S": {
    "n01": 0,
    "n10": 6,
    "raw_p": 0.03125
  },
  "A4_vs_A2_interpretation_S": {
    "n01": 3,
    "n10": 6,
    "raw_p": 0.5078125,
    "n": 25
  },
  "wilcoxon_family_A4_vs_A2": {
    "p": 1.0,
    "mean_A4": 0.3333333333333333,
    "mean_A2": 0.3333333333333333
  },
  "wilcoxon_family_A4_vs_A3": {
    "p": 0.5,
    "mean_A4": 0.3333333333333333,
    "mean_A3": 0.27777777777777773
  },
  "forced_unique_A4_vs_A3": {
    "n01": 6,
    "n10": 0,
    "raw_p": 0.03125,
    "rate_A4": 0.0,
    "rate_A3": 1.0
  }
}

## Per-category accuracy (A4, all canonical)
| Category | Accuracy | n |
|---|---:|---:|
| ambiguity | 1.000 | 6 |
| compose | 1.000 | 7 |
| constraint_temporal | 1.000 | 2 |
| context_dependent | 1.000 | 4 |
| definition | 1.000 | 3 |
| denied | 1.000 | 3 |
| distractor | 1.000 | 2 |
| missing | 1.000 | 4 |
| multihop | 1.000 | 4 |
| unambiguous_fact | 1.000 | 5 |

## Notable A4 failures
None.

## Handoff audit
Flagged: False (n_flags=0)

## Integrity
{
  "neuron4_unchanged": true,
  "neuron7_unchanged": true,
  "neuron8_unchanged": true,
  "prereg_sha256": "bf214707ca36b6167ccaac40ac75f66c05a672a7ef3275d3ba88ab48e1518b8e",
  "prereg_unchanged": true,
  "production_jarvis_modified": false,
  "qpu_jobs_submitted": false
}

## Limitations
- Author-written natural-language items; FAST n (40 situations, primary S=25).
- Shared downstream reasoner is frozen NEURON-7 HSR; gains are front-end-relative to that backend.
- No claim of genuine understanding, world models, or consciousness.
- Gold review was separate/blinded from arm outputs but not a designated external human reviewer outside this project.
- Knowledge limited to existing local cards (uploaded_facts, jarvis_notes); no Institutional Books, no fine-tuning, no external teacher API, no QPU.
- jarvis_cad is a confound snapshot only and cannot create or prevent SUPPORTED.

## Rerun
```bash
cd /workspace/jarvis/neuron/neuron11_understanding && nice -n 19 env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 run_neuron11.py
```

Artifacts: `runs/20261106_110055_EST`

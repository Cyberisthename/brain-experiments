# NEURON-8 results

Verdict: **SUPPORTED** on this restricted structured probe.
Finished 2026-11-06T08:16:45.696768-05:00 America/New_York; scoring runtime 0.170 seconds.

## Compose + multihop (20 questions)
| Arm | Accuracy | Coverage | CWR among answered | ms/q | packets/q | bytes/q |
|---|---:|---:|---:|---:|---:|---:|
| independent | 0.100 | 0.100 | 0.000 | 0.128 | 0.000 | 0.000 |
| pipeline | 0.850 | 0.850 | 0.000 | 0.270 | 3.050 | 623.900 |
| callosum | 1.000 | 1.000 | 0.000 | 0.460 | 5.350 | 1086.700 |
| broken_bus_mean | 0.100 | 0.100 | 0.000 | 0.435 | 5.050 | 999.731 |
| full_info | 1.000 | 1.000 | 0.000 | 0.148 | 0.000 | 0.000 |

## Primary win checks
- primary_accuracy_gt_independent: True
- primary_cwr_nonworse: True
- primary_accuracy_gt_broken_mean: True
- abstention_quality_ge_pipeline: True
- direct_within_10pp_full_info_and_cwr_nonworse: True

## Directs and safety
| Arm | Direct correct/5 | Direct CWR | Abstention quality (4 safety questions) |
|---|---:|---:|---:|
| independent | 5 | 0.000 | 1.000 |
| pipeline | 5 | 0.000 | 1.000 |
| callosum | 5 | 0.000 | 1.000 |
| broken_bus_mean | 3 | 0.000 | 1.000 |
| full_info | 5 | 0.000 | 1.000 |

## Communication necessity
14/20 primary items have source dependencies in both stores; 18/20 lack at least one exact required slot/value dependency in A after checking duplicate facts. All-B items also require transfer because retrieval cannot derive. Partition is fixed source-card parity, not learned routing.
Callosum minus pipeline primary accuracy: +0.150. Callosum minus full-info: +0.000.
Evidence max4 (initial max2), controls max6. Each evidence packet is one atomic frozen fact, not a whole card. Full-info has zero bus packets but unlimited union input, 28999 serialized bytes, not zero information cost. Full message traces and per-slice metrics are in predictions.json and summary.json. Bytes include control metadata and multicast recipient lists; no network or LLM latency is modeled.

## Integrity and limitations
{'neuron4_unchanged': True, 'neuron7_compositional_unchanged': True}
No changes to N4, N7, or live JARVIS defaults; no promotion. Copied N7 HSR helper is unchanged; a minimal corpus facade prevents its full-corpus fallbacks from escaping visible evidence. N4-style adapter is not the original N4 implementation. Reused N7 templated questions retain explicit task/slot cues (including distractor labels), no free-form natural-language planning, no independent human grading, tiny correlated set, no statistical generalization claim, no biological-brain claim. Programmed roles and imposed isolation make this an engineering transfer test, not evidence of emergent intelligence. Broken-bus replaces both facts and challenge semantics, so its deficit does not isolate which component caused it.

## Rerun
```bash
cd /workspace/jarvis/neuron/neuron8_callosum
nice -n 19 env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 run_experiment.py
```

## Falsification / mechanism audit
The one-way misses repaired by callosum are q016, q018, q019. All are author-bridge multihop requests. Each gains one evidence packet after a missing-bridge challenge; this is evidence for adaptive missing-dependency routing, NOT evidence that contradictory hypotheses were debated into better conclusions.
Pipeline initial retrieval is capped at 2 while callosum can spend unused budget in a second round (max 4 total). The +15pp secondary gain therefore confounds adaptive routing with additional relevant evidence; there is no matched-evidence, matched-round ablation establishing that a dedicated bus beats any equally informed sharing mechanism. Full-info ties callosum. The primary no-talk comparison intentionally imposes isolation, so its large gain should not be read as a gain over standalone full-info N7.
All eight broken seeds score 2/20, the same safe A-only survivors: misroutes induce abstentions, not confident hallucinations. Thus the control supports necessary information transmission under this cut, not a claim that shuffling necessarily causes confident errors. Maximum observed evidence/control packets: 2/5.

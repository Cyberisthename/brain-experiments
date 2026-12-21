# NEURON-7 Hypothesis Space Reasoning — FAST results
Finished 2026-11-06 08:08:33 EST (America/New_York).

**Overall: SUPPORTED** under the locked win rule.

## Preregistration / amendments
- Original PREREG locked 2026-11-06 08:05:09 EST; hash in `prereg_lock.json`.
- **Amendment 1** (2026-11-06 ~08:08:40 EST): dataset gold bug on `q004` (count above 0.5) corrected from 3→2 because CAD accuracy 0.433 is not >0.5. No system/arm/metric/win-rule change. Invalidated first run retained under `invalidated_runs/20261106_080806_EST/` (that run marked HSR wrong on the factually-correct answer 2). See `PREREG_AMENDMENT_1.md`.
- Runner latency dict-comprehension NameError fixed before any summary/RESULTS were written; no hypothesis change.

## Interpretation (do not overclaim)
- HSR wins this **structured** FAST probe: shared task/slot cues, 31 templated items, local notes only.
- Bag cannot emit derived differences/counts (0/20 on compose+multihop). Association joins same-author pairs (5/20) but not numeric composition or multihop other-work.
- Shuffle control (~0.44 acc, ~0.56 CWR) shows real dependency machinery matters versus random hypothesis pairing.
- This is **not** proof of free-form natural-language understanding, not independent human validation, and not a reason to change JARVIS default answers.
- Self-revise tied unrevised HSR (already perfect on primary slice); no extra gain.

## Central question
Can HSR derive more correct conclusions from the same local knowledge without increasing confident errors?

## Win-rule checks
| Check | Result |
|---|---|
| hsr_acc_gt_bag | True |
| hsr_acc_gt_assoc | True |
| hsr_cwr_not_above_bag | True |
| hsr_cwr_not_above_assoc | True |
| hsr_abstention_not_worse_n4 | True |
| hsr_direct_within_10pp_bag | True |
| hsr_direct_cwr_not_above_bag | True |
| hsr_acc_gt_shuffle | True |

## compose+multihop (primary)
| Arm | Acc | Coverage | Ans. cov | CWR | Selective |
|---|---:|---:|---:|---:|---:|
| bag | 0.000 | 0.000 | 0.000 | undefined | undefined |
| assoc | 0.250 | 0.250 | 0.250 | 0.000 | 1.000 |
| n4_boundary | 0.250 | 0.250 | 0.250 | 0.000 | 1.000 |
| hsr | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| hsr_shuffle | 0.444 | 1.000 | 1.000 | 0.556 | 0.444 |
| hsr_revise | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |

## Per-slice accuracy
| Slice | bag | assoc | n4_boundary | hsr | hsr_shuffle | hsr_revise |
|---|---:|---:|---:|---:|---:|---:|
| compose | 0.000 | 0.312 | 0.312 | 1.000 | 0.430 | 1.000 |
| multihop | 0.000 | 0.000 | 0.000 | 1.000 | 0.500 | 1.000 |
| compose_multihop | 0.000 | 0.250 | 0.250 | 1.000 | 0.444 | 1.000 |
| conflict | 1.000 | 0.000 | 1.000 | 1.000 | 0.125 | 1.000 |
| uncertain | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| missing | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| distractor | 0.000 | 0.000 | 1.000 | 1.000 | 0.750 | 1.000 |
| conflict_missing_uncertain | 1.000 | 0.500 | 1.000 | 1.000 | 0.531 | 1.000 |
| direct | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 |
| all | 0.290 | 0.387 | 0.516 | 1.000 | 0.484 | 1.000 |

## Abstention quality (conflict+missing+uncertain)
| Arm | Abstention quality | Correct abstentions | N unanswerable | False abstentions (answerable) |
|---|---:|---:|---:|---:|
| bag | 1.000 | 4 | 4 | 0 |
| assoc | 0.500 | 2 | 4 | 0 |
| n4_boundary | 1.000 | 4 | 4 | 0 |
| hsr | 1.000 | 4 | 4 | 0 |
| hsr_shuffle | 0.531 | 2.125 | 4.0 | 0.0 |
| hsr_revise | 1.000 | 4 | 4 | 0 |

## Latency and memory
| Arm | mean ms/q | mean hypothesis structs (bytes) | mean #hypotheses |
|---|---:|---:|---:|
| bag | 0.547 | 0.0 | 0.00 |
| assoc | 0.548 | 0.0 | 0.00 |
| n4_boundary | 0.547 | 0.0 | 0.00 |
| hsr | 0.597 | 112.8 | 1.42 |
| hsr_shuffle | 0.569 | 56.0 | 1.42 |
| hsr_revise | 0.569 | 112.8 | 1.42 |
Peak RSS ≈ 22.2 MB (delta 2.1 MB). Wall time 0.27s.

## Exploratory self-revise
hsr_revise compose+multihop acc=1.000 (hsr=1.000); improved_acc=False; improved_cwr=False.
One revision pass only; not retry-until-convincing.

## Methods
- Arms: bag extract, association graph, N4-style E-boundary association readout, HSR, shuffled-hypothesis control (8 seeds), HSR+one revision.
- HSR mechanisms: competing hypotheses, dependency tracking, counterfactual invalidators, recursive slot/author subproblems.
- Full frozen NEURON-4 E_auto was **not** run; `n4_boundary` is the disclosed reliability baseline.
- 31 new questions; association primary question file and historical 30Q excluded.
- Deterministic arms scored once (not fake replication). `hsr_shuffle` uses seeds 0..7.

## Limitations
- Small/fast auto-templated set (~31 items). Not independent human labels (NEURON-6 still owns that).
- Some author-conjunction answers are strings that also appear as spans; numeric differences/counts are the cleaner composition probes.
- Cue fields (`task`, `slot_a`, …) are shared literal query structure for all arms — not natural-language understanding.
- jarvis_notes were used in earlier sorter/shadow work; not a fresh held-out corpus.
- No production promotion. CAD hybrid default untouched.

## Safety
```json
{
  "neuron4_unchanged": true,
  "neuron4_files": 69,
  "default_files_unchanged": true,
  "no_training": true,
  "no_qpu": true,
  "no_upload": true,
  "no_git_push": true,
  "no_institutional_books": true
}
```

## Rerun
```bash
cd /workspace/jarvis/neuron/neuron7_compositional
nice -n 19 env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 run_experiment.py
```
Uses frozen snapshots; do not regenerate questions after freeze.

Files under `/workspace/jarvis/neuron/neuron7_compositional`: PREREG.md, system.py, make_dataset.py, run_experiment.py, cards/facts/questions, summary.json, RESULTS.md, runs/*/

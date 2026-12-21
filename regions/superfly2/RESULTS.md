# Super Fly 2: results (main locked run)

Prereg: `PREREG.md`, sha256 `4b1fd71953204698ec86f872ce2b9c0c9144824080da461d9072c5cc77c9f79e`, frozen 2026-11-12 09:02:43 EST
(hash re-verified after the box reboot, unchanged). Recipe lock: `out/recipe_lock.json`, sha256 `007e9d7c…14b7`, written 10:07 EST,
before any eval job. Lessons: `LESSONS.md`.

**Run history:** the first tune attempt was killed twice, once by me because it was starved under `nice` and once by the 9:37 EST box reboot.
No eval had run and no tune results were used. After the reboot I regenerated `regions/empn/out/circuit.npz` with the unchanged
`build_circuit.py` (N=8765, 424,977 edges, same as before). Then tune and eval each ran exactly once. The tune values matched the
pre-reboot partial log exactly, because the run is deterministic.

## Tune (SUPERFLY2 only, seeds 90–92)
| r_cx | mean success |
|---|---:|
| 0.5 | 0.600 |
| **0.7 (locked)** | **0.756** |
| 0.85 | 0.489 |

## Eval (seeds 0–7, 60 test episodes each)
| Arm | success | sd | train food | threat hit (loom) | steps to food | ‖Wq‖ | sec/seed | v2b published |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SUPERFLY2 | **0.548** | 0.159 | 0.231 | 0.098 | 20.1 | 1.15 | 433 | — |
| SUPERFLY2_RANDWIRE | 0.683 | 0.180 | 0.294 | 0.060 | 16.3 | 1.33 | 426 | — |
| EMPN+SCNC+ALL3+TR (prev. super fly) | 0.637 | 0.170 | 0.281 | 0.078 | 20.2 | 1.12 | 467 | 0.637 |
| RANDMOD (prev. best) | **0.700** | 0.174 | 0.356 | 0.061 | 18.3 | 1.17 | 81 | 0.700 |
| FLY | 0.562 | 0.237 | 0.231 | 0.082 | 25.7 | 1.00 | 79 | 0.562 |

Reproduction check: the fresh reruns of the three v2b arms match the published v2b means exactly.

Per-seed success:
| seed | SF2 | SF2_RANDWIRE | prev SF | RANDMOD | FLY |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.550 | 0.867 | 0.867 | 0.883 | 0.817 |
| 1 | 0.600 | 0.850 | 0.617 | 0.817 | 0.483 |
| 2 | 0.317 | 0.333 | 0.633 | 0.583 | 0.533 |
| 3 | 0.583 | 0.583 | 0.617 | 0.600 | 0.583 |
| 4 | 0.867 | 0.733 | 0.900 | 0.983 | 0.950 |
| 5 | 0.417 | 0.667 | 0.433 | 0.517 | 0.167 |
| 6 | 0.517 | 0.833 | 0.450 | 0.683 | 0.500 |
| 7 | 0.533 | 0.600 | 0.583 | 0.533 | 0.467 |

## Primary contrasts (paired Wilcoxon, two-sided, Bonferroni ×3)
| Contrast | Δ (SF2 − other) | seeds SF2 better / tied / worse | p | p_bonf | MW p_bonf |
|---|---:|---|---:|---:|---:|
| SF2 vs previous super fly | −0.090 | 1 / 0 / 7 | 0.109 | 0.328 | 0.466 |
| SF2 vs RANDMOD | −0.152 | 0 / 1 / 7 | 0.0156 | **0.047** | 0.308 |
| SF2 vs SF2_RANDWIRE | −0.135 | 1 / 1 / 6 | 0.078 | 0.234 | 0.277 |

## Verdict (against the preregistered criteria)
- **"Better super fly": NOT MET.** SF2 scored lower than the previous super fly (0.548 vs 0.637, not significant).
- **"New best fly": NOT MET.** SF2 lost to RANDMOD, and that difference is significant **in RANDMOD's favour** (p_bonf=0.047, paired Wilcoxon). It is not significant under Mann–Whitney.
- **"Real wiring matters": NOT MET.** The random-wired twin with the identical tricks did better (0.683 vs 0.548, 6 of 8 seeds, n.s.).
  As the prereg says, this points to the tricks driving any effect, not the wiring. On the real circuit the tricks hurt: SF2 is below
  the plain v2b agent it was built on.

Honest read: the reservoir-benchmark lessons (depth-ordered delays, a slower CX time constant, and a separate CX readout block) **did not
transfer** to the maze. On real FlyWire wiring they made the agent worse. On shuffled wiring the same recipe landed close to RANDMOD.
The tune result (0.756 on 3 seeds) did not hold on the 8 eval seeds, which is another sign of the large seed variance this maze has
(sd about 0.16–0.24). RANDMOD, the same-size random module, is still the best maze agent.

## Artifacts
- `out/eval.jsonl`, `out/tune.jsonl`, `out/recipe_lock.json`, `out/summary.json`, `out/identity_check.json` (wrapper with every ingredient off is bit-identical to v2b).
- Trained SUPERFLY2 seed 0: `out/trained_SUPERFLY2_seed0.pkl`, holding 60 test-episode trajectories plus the trained state (Wq, TBU, SCNC, maps) captured at the last test step. Unpickling needs `sys.path` to include `regions/empn`.
- Video: `superfly2.mp4` (15 s, test episode 400, the first test episode, chosen in advance; the fly takes the safe column-6 route around the looming threat and reaches the food in 13 steps). Still frame: `superfly2_last_frame.png`.
  That one episode is a success, but seed 0's overall test success is 0.55.

## Amendment (male wiring / inspection rules): PENDING
`/workspace/flybrain/malecns/INSPECTION.md` did not exist when the main run finished (10:52 EST check), so neither SUPERFLY3_RULES
nor the amendment prereg has been locked. The parts that are ready, built and smoke-tested at tiny budget but with no results:
`male_circuit.py` and `amend.py`. They replace the FlyWire CX block with the MaleCNS v1.0 CX (2,950 neurons, 439k internal edges).
Non-CX↔CX edges are re-attached by cell type: 62% match on exact type, 37% on CX family, and 0.6% have no match. Each arm has a RANDWIRE twin.

# NEURON-10 Quantum-Assisted Reasoning Optimization — RESEARCH & DATA AUDIT
2026-11-06 ~9:05 AM ET. **Audit only. No QPU job, no token use, no change to N4/N7/N8/JARVIS defaults.** No quantum-advantage claim.

## 1. Prior quantum work (all classically simulable sizes; none claimed advantage)
| Study | Mode | Objective | Outcome | QPU s |
|---|---|---|---|---:|
| ibmq CHSH vs user sim | HW ibm_marrakesh | sim-vs-HW TVD | S≈2.70; user sim = ideal QM; Y/Z/G no edge | 6 |
| QCE v1 | HW | QAOA-8 MaxCut, HEA distributions | distribution comparison only | 10 |
| QEC_MAP | HW | error cartography | corrected audit, noise characterization | 37 |
| QDR | HW | Ramsey/process/ZZ dynamics | T2*≈80.5 µs, ZZ ≈ −9.1 kHz; semigroup failure not claimed as non-Markovian | 73 |
| AUTOCARTO | HW | directed/memory error kernels | H1/H2/H3 FAIL (null) | 62 |
| EUREKA | offline + recal | equation search on archived data | no new law; recal ~23 s | ~23 |
| Nitrogenase JOB2 | HW | FBSC 2-qubit CHSH | S_raw 2.61; ordinary entanglement; cap overrun | 39 |
| EINSTEIN-Q | HW | lattice entanglement entropy | κ-sweep null; HW noisy | 5 |
| NEURON-4 QPU pilot | **sim only** | 16-edge keep/cut QAOA | brute force/SA/greedy/ideal QAOA all hit optimum 16.0; recommended NO hardware | 0 |
| QMS-1 | **sim only** | 10-bit memory config, S=w1A−w2L−w3M−w4F, 20 seeds | exact = greedy = SA = default; surrogate QAOA *worse* (test correct 0.826/0.870 vs 0.911). "Hardware rule MET" only because QAOA differed by being worse — not a reason to run HW | 0 |
| QK1 boundary classifier | design only | quantum kernel vs SVM/RFF | blocked on N6 human labels; not approved | 0 |

Takeaway: every reasoning/memory optimization so far was tiny enough for exact brute force in <1 s; ideal QAOA at best matched it, and a surrogate-QAOA was worse.

## 2. Problem structure reused
- **N7**: 31 templated questions; HSR 20/20 primary, CWR 0; shuffle control 0.44 acc. Ceilinged.
- **N8**: callosum 20/20 at 5.35 packets/q (1087 B/q); pipeline 17/20 at 3.05 packets/q; full-info 20/20; knobs in settings.json: initial_evidence_max=2, total=4, control_max=6, threshold 0.5. Callosum gain = 3 author-bridge items (q016/q018/q019) fixed by one extra retrieval.
- **N4/QMS**: frozen 10-16 binary keep/cut configs with exact optima already known.

## 3. Per-target assessment
### T1 Routing for N8 — NEEDS CLASSICAL FIRST; likely NOT WORTH HARDWARE
- Can be posed as ~10-16 bits: per-(module-pair, question-type) enable bits + packet-cap levels (one-hot/binary) + request-round on/off.
- Accuracy is ceilinged (20/20 already). Only non-vacuous objective: **minimize packets/bytes subject to accuracy ≥ callosum and CWR ≤ 0** (e.g. reach 20/20 with < 5.35 packets/q), or a harder split / free-form items where callosum < 20/20.
- Objective is a black-box run of the router over 31 items (~0.2 s per full eval) — NOT a native QUBO. QAOA would need a fitted quadratic surrogate (QMS showed surrogates lose fidelity: median R² 0.68, min −0.44). 2^16 = 65,536 evals ≈ hours single-thread at 0.2 s, still feasible; 2^12 in minutes. Classical exact likely suffices.
### T2 Reasoning-path for N7 — NOT WORTH HARDWARE (now)
- HSR is 20/20 with CWR 0; "efficiency" (hypotheses evaluated, dependency checks) is measurable but the policy space (check ordering, pruning thresholds) is sequential/ordering, which maps poorly to small QUBOs (permutations need n² qubits). Runtime is ~ms; no cost to optimize that matters vs QPU queue latency (minutes). Revisit only after a free-form N7 shows real misses.
### T3 Memory organization — NOT WORTH HARDWARE (already tested)
- This is QMS-1 / N4-QPU pilot. Already answered: exact classical optimum trivially found; ideal QAOA ties at best; surrogate-QAOA worse. Only reopen with a harder exported N4 slice (≥ ~40 frustrated variables where SA/greedy disagree with exact or exact becomes expensive) — and at that size, current noisy hardware at p=1-2 is very unlikely to beat SA.

## 4. Noise/overhead reality
- Hardware: ibm_fez 2-qubit errors give noisy-Aer/HW distributions far from ideal (EINSTEIN-Q: ideal 0.143 vs HW 0.50). At 16 qubits, p=1 QAOA sampling on HW will concentrate less on the optimum than ideal sim, which itself only ties brute force.
- Overhead: queue + transpile + job typically minutes wall-clock vs <1 s classical. Billed 5-40 s per job of a 345 s (unverified current) balance.
- Therefore: measurable *improvement* from HW on these instances is implausible; the only measurable thing would be "how much noise degrades a solved instance" — a hardware-characterization result, not a JARVIS improvement.

## 5. Verdict
**Central question answer (pre-experiment, honest): No — on current problem sizes, IBM hardware cannot plausibly find a better reasoning/communication architecture than exact classical search; classical brute force already reaches the optimum.** No QPU spend recommended.
Recommended next step (CPU only): **N10-R0 classical routing rehearsal** (PREREG_DRAFT.md) — exact + SA + random + greedy over a ≤14-bit N8 routing space, cost-accuracy objective. Hardware revisited ONLY if (a) a harder instance makes exact search infeasible AND (b) ideal-sim QAOA beats equal-budget SA on held-out items. Both must hold; neither currently does.

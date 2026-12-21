# NEXT QPU EXPERIMENT — data audit + 3 candidates
**Written:** Fri Nov 6, 2026 ~9:52 AM ET · **QPU used for this audit: 0 s** · no IBM API calls (files only)
**Status:** proposals only. Nothing locked, nothing approved, nothing submitted.

## Budget (UNVERIFIED)
- Last record `physics/einsteinq/data/usage_after.json`: 255/600 s used, **345 s left**, usage_period ended 2026-11-05 1:39 PM ET → window may have reset. Fresh read-only usage check required before any submit.
- Rules: ≤40 s billed per job, ≥90 s left after. Plan with 0.70 s/circuit@1024 shots (realized has been ~0.35; autocarto/USAGE_RECONCILIATION.md). Lesson from nitrogenase JOB2 (39 s vs 30 s cap): one global shot count, no per-pub shot tuples, dry-run must not submit (QDR accidental 14 s submit).

## Leftover question per prior study
| Study | Leftover unanswered question | Source |
|---|---|---|
| CHSH (marrakesh) | S=2.70 vs ideal 2.83; noisy Aer *under*-predicted (2.32). Why the backend noise model is too pessimistic on 2q circuits is open. Repeating CHSH adds nothing. | ibmq/RESULTS.md |
| QCE v1 | Closed null: HW-learned samplers don't beat matched classical ones at 8–12q. Its own advice: spend QPU on hardware-noise learning instead. | ibmq/qce_v1/RESULTS.md |
| QEC_MAP | Crosstalk effect is large (+71%/+107%) but rests on n=4 seeds; CET triplet edge (4.443 vs 4.468 bits) is "provisional"; patch-Aer was terrible (6.37). | ibmq/qec_map/RESULTS.md |
| QDR | (a) Neighbor q46 in \|1⟩ cut q45 T2* from 74 → 42.7 µs, mechanism never tested; (b) semigroup residual 0.20 unexplained. q46 was never measured (1 clbit). | ibmq/qdr/results/analysis.json `zz`, circuits_qdr.py:220 |
| AUTOCARTO | Null: spectator pulses/memory kernels don't explain the semigroup residual (H1–H3 FAIL). | ibmq/autocarto/RESULTS.md |
| EUREKA | No new law. q45 detuning jumps: −0.94 → +2.04 kHz across a recal, and **1.85 → 1.50 kHz within one calibration epoch** (H-A2.3 FAIL_unexpected_drift). Drift vs telegraph (TLS) unresolved. | ibmq/eureka/RESULTS.md §9–10 |
| Nitrogenase | Claim refuted classically; JOB2 braid CHSH S_raw=2.61 is standard Bell physics. No open physics question QPU can answer at this scale. | nitrogenase_honest/HONEST_REPORT.md, job2_qpu_candidates/JOB2_RESULTS.md |
| EINSTEIN-Q | Hardware S_A (0.50 Rindler, 0.68 flat) sits **between** exact (0.155/0.413) and noisy Aer (0.81–0.91): the fez noise model overstates entanglement inflation ~2×. Why is unexplained. | physics/einsteinq/results/RESULTS.md |

Cross-cutting pattern: saved Aer noise models are consistently wrong in direction/size (CHSH, QEC_MAP, EINSTEIN-Q), and the one sharp, unexplained physical number on q45 is the neighbor-conditioned dephasing.

## Offline pre-check done for Candidate 1 (no QPU)
Telegraph model: q46 decays 1→0 with saved T1=157 µs, ZZ η=−0.0533 rad/µs, base T2*=74 µs → predicted q45 1/e coherence time **≈53 µs**. Observed 42.7 µs. So neighbor T1 explains only ~55% of the extra dephasing rate (0.0054 of 0.0099 /µs). Saved q46 T2 is only **12.4 µs** (share/calibration_snapshot.json) → a second mechanism (η jitter from q46 frequency noise) is plausible.

---
## Candidate 1 — SPECTATOR-DEPHASING: why does a neighbor in |1⟩ halve q45's T2*?
**Hypothesis:** The extra q45 dephasing with q46=|1⟩ is a sum of (A) random-time q46 T1 decay switching off ZZ phase and (B) quasi-static fluctuation of η driven by q46 frequency noise; A alone predicts ~53 µs, not 42.7.
**Motivation:** qdr/results/analysis.json zz fits (74.0 vs 42.7 µs, η=−0.0533); calib q46 T1 157 µs, T2 12.4 µs.
**Distinguishes:** A telegraph decay · B slow η jitter (refocusable) · C fast η noise / leakage / q46 prep error (not refocusable, not heralded).
**Protocol:** ibm_fez q45 (Ramsey) + q46 (spectator), **measure both** (new). Arms: n1-Ramsey X/Y × 8 delays {0,5,10,20,30,40,60,80} µs (16); n0 control X/Y × 4 delays (8); n1 Hahn-echo on q45 X/Y × 4 delays (8); readout cal 4 → **36 circuits, 1024 shots**. Est. 36×0.70 = **25 s conservative** (~13 s realized-rate); cap 40 s.
**Controls:** ideal statevector; telegraph Lindblad sim with saved T1/T2/η (prediction frozen pre-submit); noisy Aer patch; QDR C counts as prior-day reference (same delays reused).
**Decision readings:** Postselect q46-final=1. A-only → postselected T2* ≈ n0 T2* (±CI) and unheralded matches 53 µs model. B → postselected still short but echo restores it. C → neither postselection nor echo restores. **+**: mechanism decomposed quantitatively (useful for qubit picking / every 2q model we've built). **−/null**: if n1 penalty vanished (drift), we learn it was day-specific — itself a result on stability.
**Not a repeat:** QDR C measured only q45, no echo, no heralding. Not an optimizer, not NEURON.
**Risks:** q46 readout heralding errors (0.44% saved, fine); recal changes η (measure η in-job from n0/n1 so analysis is self-contained); postselected sample shrinks at 80 µs (~60% survive) — OK at 1024.
**Scores:** science 4/5 · feasibility 5/5 · cost 5/5 (≤25 s).

## Candidate 2 — FREQ-TELEGRAPH: is q45's same-epoch detuning wander a two-level fluctuator or smooth drift?
**Hypothesis:** The 1.85→1.50 kHz shift without recal is a TLS telegraph (detuning hops between discrete values) rather than continuous drift.
**Motivation:** eureka RESULTS §10 H-A2.3 FAIL; §9 sign flip across recal.
**Distinguishes:** telegraph (bimodal detuning histogram) · linear/1/f drift (smooth trend) · fit artifact (stable within error).
**Protocol:** q45 compact Ramsey frequency estimator (anchors 0,20,40,60 µs X/Y = 8 circuits, 1024 shots) repeated in **4 jobs** ~10 min apart. 32 circuits → ~22 s conservative, but 4 separate job overheads (min charge each ~5–8 s) → budget **~32 s**, tight.
**Controls:** EUREKA A2 Block A/B values; synthetic telegraph vs drift sims for power.
**+/−/null:** bimodal → TLS (q45 should be avoided / tracked); smooth → drift model with refit cadence; stable → A2 shift was a fit fluke.
**Not a repeat:** first multi-point time series within one epoch. **Risks:** 4 points barely discriminate telegraph vs drift (low power); multi-job overhead overrun risk; recal mid-series confounds.
**Scores:** science 3/5 · feasibility 3/5 · cost 3/5.

## Candidate 3 — NOISE-MODEL GAP: why does fez Aer overpredict decoherence ~2× (EINSTEIN-Q)?
**Hypothesis:** The gap is mostly over-stated 2q depolarizing in NoiseModel.from_backend, so gate-folded (ZNE ×1,×3) EINSTEIN-Q circuits will scale with a slope much shallower than noisy Aer predicts.
**Motivation:** einsteinq RESULTS (HW 0.50/0.68 vs Aer 0.81/0.91 vs exact 0.155/0.413); CHSH Aer 2.32 vs HW 2.70.
**Distinguishes:** over-stated 2q error · readout-dominated error · coherent (non-depolarizing) error.
**Protocol:** reuse EINSTEIN-Q N=4 Rindler/flat circuits (6 bases each) at fold ×3 only + 4 readout-cal → 16 circuits ×2048 shots ≈ **22 s conservative**.
**Controls:** existing ×1 HW counts (data/counts_hw.json), noisy Aer at ×1/×3, rescaled-Aer fits.
**+/−/null:** slope ratio tells which noise channel the model gets wrong. **Risks:** day-to-day recal makes ×1 (Nov 5) vs ×3 (new) comparison confounded → must rerun ×1 too (~33 s, near cap); conclusion is about IBM's noise model, less physics. **Not a repeat** of EINSTEIN-Q physics; is ZNE, a known technique.
**Scores:** science 3/5 · feasibility 4/5 · cost 3/5.

## Ranking
| Rank | Candidate | Science | Feasibility | Est. billed (conservative) | Fits 40 s cap / 90 s reserve |
|---|---|---|---|---|---|
| **1** | SPECTATOR-DEPHASING (q45/q46) | high: sharp unexplained number + offline model already shows a ~2× gap | 1 job, 36 circuits | **~25 s** (~13 realized) | yes / yes (if ≥115 s left) |
| 2 | NOISE-MODEL GAP (EINSTEIN-Q ZNE) | medium | 1 job | ~22–33 s | yes, tight if ×1 rerun |
| 3 | FREQ-TELEGRAPH (q45) | medium, low power | 4 jobs | ~32 s | marginal |

Rejected: repeat CHSH, more QCE sampling, QAOA on N4/QMS-1 sizes, nitrogenase on hardware, EUREKA equation revalidation. **No quantum-advantage claim** in any candidate.

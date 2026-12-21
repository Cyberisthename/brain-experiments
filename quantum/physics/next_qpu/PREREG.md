# SPECTATOR-DEPHASING — LOCKED experimental plan

**Status: LOCKED 2026-11-06 09:55:16 EST.** Not approved for submission. Do not submit any IBM job until (1) the user approves this locked plan and (2) a fresh read-only usage check in `USAGE_READING.json` shows at least 130 seconds remaining (40 s job cap + 90 s reserve).

This document finalizes the draft in `RECOMMENDED_PLAN.md`. No quantum-advantage claim. Device-physics characterization of one ibm_fez pair on one day. Does not modify NEURON or JARVIS.

## Question
Why does holding neighbor q46 in |1⟩ cut ibm_fez q45 Ramsey T2* from 74.0 µs to 42.7 µs (QDR `zz.fits` in `/workspace/ibmq/qdr/results/analysis.json`)?

An offline telegraph model, using saved q46 T1 = 157.0 µs and the measured ZZ coupling η = −0.0533 rad/µs, predicts about 53 µs if random-time neighbor decay were the whole extra-loss story. That accounts for only about 55% of the extra dephasing rate. Saved q46 T2 = 12.4 µs (calibration snapshot 2026-11-03 10:44 ET) makes a second, frequency-noise mechanism plausible.

## Device and constants (from saved files, to be remeasured in-job)
- Backend: `ibm_fez`
- Qubits: q45 (Ramsey / echo), q46 (spectator)
- Prior QDR: T2*(q46=|0⟩) = 74.0 µs; T2*(q46=|1⟩) = 42.7 µs; η = −0.0533 rad/µs
- Saved calib (2026-11-03): q46 T1 = 157.0 µs, q46 T2 = 12.4 µs, q46 readout error = 0.439%; q45 T1 = 148.1 µs, q45 T2 = 135.9 µs, q45 readout error = 2.39%
- Frozen telegraph prediction before submit: unheralded n1 T2* ≈ 53 µs if A-only, recomputed after the job from *in-job* η and same-day T1 if calibration is fetched read-only at submit time; the pre-submit hash of the 53 µs calculation stays as the a-priori reference.

## 1. Locked 36-circuit design and shot allocation
One SamplerV2 job. One global `default_shots = 1024`. **No per-pub shot tuples** (that fallback overran nitrogenase JOB2). Total shots = 36 × 1024 = 36,864.

Measure both qubits on every circuit. Classical bits: c45 then c46 (document actual bit order after transpile; analysis must map them explicitly).

### A. n1 Ramsey — 16 circuits
Prepare q46 in |1⟩. Ramsey on q45: π/2 — delay — π/2, with final-axis X or Y (8 delays × 2 axes).
Delays: 0, 5, 10, 20, 30, 40, 60, 80 µs.

### B. n0 Ramsey control — 8 circuits
Prepare q46 in |0⟩. Same Ramsey on q45, X and Y.
Delays: 0, 20, 40, 80 µs.

### C. n1 Hahn echo — 8 circuits
Prepare q46 in |1⟩. Echo on q45: π/2 — t/2 — π — t/2 — π/2, X or Y readout axis.
Total evolution times t: 10, 30, 60, 80 µs.

### D. Readout calibration — 4 circuits
Prepare computational |c45 c46⟩ ∈ {00, 01, 10, 11} and measure immediately (no delay).

Circuit IDs:
- `n1_ramsey_t00_X`
- `n1_ramsey_t00_Y`
- `n1_ramsey_t05_X`
- `n1_ramsey_t05_Y`
- `n1_ramsey_t10_X`
- `n1_ramsey_t10_Y`
- `n1_ramsey_t20_X`
- `n1_ramsey_t20_Y`
- `n1_ramsey_t30_X`
- `n1_ramsey_t30_Y`
- `n1_ramsey_t40_X`
- `n1_ramsey_t40_Y`
- `n1_ramsey_t60_X`
- `n1_ramsey_t60_Y`
- `n1_ramsey_t80_X`
- `n1_ramsey_t80_Y`
- `n0_ramsey_t00_X`
- `n0_ramsey_t00_Y`
- `n0_ramsey_t20_X`
- `n0_ramsey_t20_Y`
- `n0_ramsey_t40_X`
- `n0_ramsey_t40_Y`
- `n0_ramsey_t80_X`
- `n0_ramsey_t80_Y`
- `n1_echo_t10_X`
- `n1_echo_t10_Y`
- `n1_echo_t30_X`
- `n1_echo_t30_Y`
- `n1_echo_t60_X`
- `n1_echo_t60_Y`
- `n1_echo_t80_X`
- `n1_echo_t80_Y`
- `readout_cal_00`
- `readout_cal_01`
- `readout_cal_10`
- `readout_cal_11`

**Count check:** 16 + 8 + 8 + 4 = 36.

In-job η: extract the extra Ramsey oscillation frequency of n1 versus n0 from the same job so analysis does not depend on a stale coupling.

## 2. Conditioning method and limitations
**Method.** For n1 arms, split shots by the measured spectator bit:
- *Unheralded:* all shots (compare to QDR, which never read q46).
- *Postselected q46=1:* keep only shots whose spectator readout is |1⟩. If extra dephasing is caused by q46 decaying 1→0 at a random time and switching off ZZ, those decay events are removed and postselected T2* should approach the n0 value.
- *Postselected q46=0:* the complementary set; these should look more dephased if A is true.
For n0 arms, report the fraction read as |0⟩ (prep + readout fidelity). Use the four readout-cal circuits to invert assignment error before interpreting heralding fractions.

**Limitations (locked, do not overclaim):**
1. End-of-circuit readout of q46 says whether it finished in |1⟩, not *when* it decayed. A late decay still imprints some extra phase, so postselection cannot recover a perfectly clean n0 curve even if A is the only mechanism.
2. q46 readout error is 0.439% in the saved snapshot; q45 readout error is 2.39%. Heralding is imperfect. Assignment mitigation helps but does not make a perfect label.
3. At 80 µs, about exp(−80/157) ≈ 60% of n1 shots should still have q46 in |1⟩ if T1 is unchanged. Longer delays have less postselected statistics. 1024 shots still leaves hundreds of survivors at 80 µs; CIs will be wider than unheralded fits.
4. Postselection can bias the sample (shots that did not decay may come from quieter intervals).
5. Leakage of q46 into |2⟩ can be misread as |0⟩ or |1⟩; we do not have a leakage discriminator in this 36-circuit package.
6. Measuring q46 at the end is new relative to QDR; any extra measurement disturbance is expected to be small but is not separately calibrated.
7. A same-day recalibration can change η and T1. In-job η and a note of backend update time protect against silently comparing to November 3 numbers.
8. Conditioning on final |1⟩ does **not** remove dephasing from q46 frequency jitter while it remains in |1⟩ (hypothesis B). That is why the echo arm exists.

## 3. Expected IBM billing (conservative, 40 s cap)
Planning rule from QDR/AUTOCARTO usage reconciliation (`/workspace/ibmq/autocarto/USAGE_RECONCILIATION.md`): gate the reserve with `svc.usage()` remaining drop, not metrics charge time.

- Conservative estimate (usage-API factor 0.70 s per circuit @ 1024 shots): 36 × 0.70 = **25.2 s**
- Optimistic lower bound (metrics factor 0.35): 36 × 0.35 = **12.6 s**
- **Hard cap: 40 s.** 25.2 < 40, margin 14.8 s.
- **Submit gate:** remaining ≥ 130 s, so even a full 40 s charge would leave the 90 s reserve. Equivalently: remaining − 40 ≥ 90.
- Abort before submit if a local dry-run duration estimate (no submit path) exceeds 40 s, or if remaining < 130 s.
- Single job only. `sampler.options.default_shots = 1024`. Verify `len(circuits)==36` and no per-pub shot argument immediately before any future submit.
- Lesson: nitrogenase JOB2 billed 39 s against a 30 s cap after a per-pub shot fallback.

This lock does not submit. Billing above is an estimate until a job runs.

## 4. Competing hypotheses and every outcome
**A — Telegraph decay.** q46 decays 1→0 at a random time and switches off ZZ. Predicts unheralded n1 T2* ≈ 53 µs (frozen offline model) and postselected-q46=1 T2* overlapping n0 T2* within 95% bootstrap CIs.

**B — Quasi-static coupling jitter.** q46 frequency noise makes η wander slowly (saved q46 T2 = 12.4 µs). An echo on q45 should refocus that. Predicts postselected n1 Ramsey still short versus n0, but n1 echo restored toward the n0 echo within CI.

**C — Fast or invisible.** Leakage, q46 prep error, or fast η noise that is neither heralded by the final bit nor refocused by a single echo. Predicts neither postselection nor echo restores n1 coherence to the n0 reference.

Fit T2* (and echo T2) per arm with bootstrap 95% CIs. Compare n1 vs n0 and vs the frozen ~53 µs telegraph prediction, recomputed with in-job η for a secondary check.

| Outcome | What we conclude |
|---|---|
| Postselected n1 T2* overlaps n0, and unheralded n1 matches the ~53 µs model | **A-only** (neighbor T1 decay explains the extra loss) |
| Postselected n1 still short, but n1 echo overlaps n0 echo | **B** present (slow η jitter); if unheralded also matches 53 µs, **A+B** |
| Postselected n1 partly restored (moves toward n0) but leftover gap is not closed by echo | **A+C** |
| Neither postselection nor echo restores n1 toward n0 | **C** |
| Unheralded n1 T2* already overlaps n0 (penalty gone) | **Effect-gone** — the QDR penalty was day-specific; still a result about stability |
| CIs too wide to separate the rows above | **Inconclusive** — report the numbers, do not force a mechanism |
| n1 echo *worse* than n1 Ramsey, or n0 itself far from 74 µs | **Changed device day** — report η, T1/T2 if available, and do not recycle QDR's 74.0 / 42.7 as truth for this day |

Positive, negative, and null all count as a completed experiment. No mechanism is assumed in advance.

## 5. Controls (no extra QPU)
- Ideal statevector of the same 36 circuits
- Telegraph Lindblad simulation with saved T1 / η (prediction hashed before any future submit)
- Saved ibm_fez patch / Aer noise model, with its known overstatement flagged (CHSH, QEC_MAP, EINSTEIN-Q)
- QDR experiment C counts as the prior-day unheralded reference (q45 only)
- Readout-cal inversion for heralding fractions

## Integrity
- Do not change NEURON-4/7/8 or JARVIS defaults
- Do not claim quantum advantage
- Do not submit from this lock
- Fresh read-only usage goes in `USAGE_READING.json` beside this file

## Approval gate (human)
Submit is forbidden until the user explicitly approves this locked plan *and* `USAGE_READING.json` shows `usage_remaining_seconds >= 130`.

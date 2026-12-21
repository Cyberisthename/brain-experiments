# RECOMMENDED PLAN — SPECTATOR-DEPHASING (DRAFT)
**STATUS: NOT LOCKED · NOT APPROVED · DO NOT SUBMIT.** Requires (1) user approval of a locked PREREG, and (2) a fresh read-only usage check showing ≥ 40 + 90 = 130 s remaining.

## Question
Why does q46=|1⟩ cut ibm_fez q45 Ramsey T2* from 74.0 to 42.7 µs (qdr/results/analysis.json)? Offline telegraph model using saved q46 T1=157 µs and η=−0.0533 rad/µs predicts only ~53 µs.

## Competing explanations
A neighbor T1 decay (heralded by q46 readout) · B quasi-static η jitter from q46 frequency noise (q46 T2=12.4 µs; refocused by echo) · C fast/unheralded (leakage, prep error, fast η noise).

## Circuits (single job, ibm_fez, q45+q46, both measured, one global shots=1024, no per-pub shot tuples)
- n1 Ramsey X/Y × {0,5,10,20,30,40,60,80} µs = 16
- n0 Ramsey X/Y × {0,20,40,80} µs = 8
- n1 Hahn echo on q45 X/Y × {10,30,60,80} µs = 8
- readout cal {00,01,10,11} = 4
Total 36 circuits. Estimate 36 × 0.70 = 25.2 s (cap 40 s). Abort before submit if transpiled duration or a fresh dry-run (local only, no submit path) exceeds this.

## Pre-registered decision rule (to freeze before submit)
Fit T2* per arm; bootstrap 95% CIs.
- Heralding test: T2*(n1, q46-final=1) vs T2*(n0). Overlap → A explains the heralded part.
- Model test: unheralded n1 T2* vs frozen telegraph prediction (~53 µs, recomputed from in-job η and same-day calib).
- Echo test: echo restores n1 coherence to within CI of n0 echo → B (quasi-static) present.
- Verdicts: A-only / A+B / A+C / effect-gone (day-specific) — all reported.

## Controls
Ideal sim; telegraph-Lindblad sim with saved params (prediction hash frozen pre-submit); patch Aer (flag known bug); QDR C counts as prior reference.

## Not claimed
No quantum advantage; device-physics characterization of one qubit pair on one day.

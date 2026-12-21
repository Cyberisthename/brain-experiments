# NEURON-10 R0 — PREREG **DRAFT** (NOT LOCKED, NOT APPROVED, NOT FOR QPU)
Status: design only, 2026-11-06. No outcomes examined. Hardware arm **disabled**; requires separate user approval + verified budget query.

## Question
Can a search over N8 routing policies reach callosum accuracy (20/20, CWR 0) with fewer packets, and does any solver class find that better than exact classical search?

## Search space (≤14 bits, frozen before run)
- initial_evidence_max ∈ {1,2,3,4} (2 bits); second-round request on/off (1); total cap ∈ {2..5} (2); control_max ∈ {2,4,6,8} (2); challenge module (N4-style) on/off per item type compose/multihop/conflict/uncertain (4); confidence threshold ∈ {0.4,0.5,0.6,0.7} (2); multicast vs targeted (1). Total 14 → 16,384 configs.
- Frozen N8 questions/partition/system code (copied, hashes recorded); N4/N7/N8 originals untouched (hash check before/after).

## Objective (locked in draft form)
J = acc_primary − 2·CWR_answered − 0.02·packets/q, with hard constraints CWR ≤ 0 on safety items and directs 5/5. Optimise on a dev half (by question id parity), report on held-out half — prevents fitting 31 items.

## Arms (identical eval, equal evaluation budget B = 256 evals except exact)
exact enumeration (reference) · random search · greedy/coordinate descent · simulated annealing · fitted quadratic surrogate + classical minimiser · fitted surrogate + **ideal statevector QAOA p=1,2** (simulator) · noisy-Aer QAOA (from saved ibm_fez noise model, offline) · [hardware QAOA: DISABLED].

## Metrics
held-out accuracy, CWR, coverage, packets/q, bytes/q, solver wall time, true-objective evals, optimality gap vs exact, P(sample = exact optimum).

## Decision rule for EVER proposing hardware
All required: exact enumeration infeasible or >1 h; ideal-QAOA held-out J beats equal-budget SA by ≥ 2 pp on ≥ 25% of seeds **in its favour** (not merely "differs"); noisy-Aer QAOA retains that edge; est ≤ 40 s with ≥ 90 s reserve after a fresh read-only usage query. Otherwise report NOT WORTH HARDWARE.

## Expected (stated a priori)
Exact search finds the optimum in minutes; SA matches; QAOA ties at best. Likely outcome: NOT WORTH HARDWARE.

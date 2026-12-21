# Lessons audit for Super Fly 2 (from result files, 2026-11-12)

Sources read: `regions/*/RESULTS*.md` (empn v2b + DIAGNOSIS_organ_harm, best_fly, myelin_real, myelin_real_rep,
myelin_mechanism, xor_cx, xor_rep, gated_team, team_franken, oscillation_gating (+FLY_FOLLOWUP), neuromod_real,
callosum_scaled, realistic_callosum, plasticity, hippo, hippo_plastic, thinking, robust, compass, fewshot_delay,
designed_brain, mega_franken) and `/workspace/flybrain/RESULTS.md`. `ei_cross_species` has a prereg but **no RESULTS file** (no evidence either way).
Caveat for all of these: almost every positive result is a **reservoir** benchmark (NARMA / MC / delayed XOR), not the maze. Transfer to the maze is a hypothesis, which is what this run tests.

## Replicated / supported as helpful (candidate ingredients)
| # | Lesson | Evidence | Used in SF2? |
|---|---|---|---|
| L1 | Conduction delays that grow with **feed-forward distance from the input** (deeper = longer delay) | myelin_real_rep: real placement beats shuffle on NARMA, 24 new seeds, p=2e-9; myelin_mechanism: RULE_FF_DEPTH is the only rule that passes (recovers 61% of REAL−SHUF gap, p_bonf=5e-7). Delays of any kind raise MC ~3× vs no delay. | **Yes** — depth-from-sensory-input delay rule on the fly circuit |
| L2 | Fly CX wiring with its **E/I (Dale) makeup** carries delayed-XOR memory; an E/I-class-preserving rewire (EI_SHUF) does as well or better | xor_cx: CX ≫ ER/SHUF/DENS (p_bonf ≤ 2e-5); EI_SHUF 0.70 ≥ CX 0.66; xor_rep: lesioning fly CX kills the FRANKEN XOR edge | **Yes (already in the circuit)**; and the random twin keeps per-neuron sign + degree (the fair control, since EI_SHUF tied/won) |
| L3 | **Per-module time constants + separate (block-normalised) specialist readouts** stop one module diluting another | gated_team: H1 (joint specialists) passes p_bonf=0.037; dropping the per-module leak cut XOR 0.96 → 0.72; team_franken shows plain concatenation dilutes CX XOR (0.64 → 0.46) | **Yes** — slower CX time constant + its own normalised readout block next to DN |
| L4 | v2b learner fixes: keep online TD always; +TR only a small L2-normalised episodic bonus (η=0.02); planning bias assist-only, seen-only, fallback when unsure | empn v2b: EMPN 0% → 56%, FLY+TR 2.5% → 59%, ‖Wq‖ healthy ~1 | **Yes** (inherited by importing `empn_v2b.run_fixed`) |
| L5 | Block-normalised features so each input block keeps equal voice | v2b `_feat` diagnosis (DN-only φ nearly flat, drowned obs) | Yes (inherited, extended to the CX block) |

## Failed / null (dropped)
- **Brain waves / coherence gating** (oscillation_gating): CTC not supported; myelin+sync no better than either alone. Dropped.
- **Neuromodulator gain dial** (neuromod_real): 1/3 hypotheses, NM_REAL not better than shuffles. Dropped.
- **Callosum layout itself** (callosum_scaled, realistic_callosum): real bridge ≈ degree-shuffled/random bridge. Dropped (no bridges here).
- **Hippocampus wiring / plastic hippocampus** (hippo, hippo_plastic): no gain over random module or CX alone. (EMPN's TBU hippocampus is kept only because it is part of the v2b base agent.)
- **Inert EMPN organs**: CFS is a no-op after the assist-only fix; CTB and CVB are bit-identical no-ops; ALL3 ≡ MGM. Dropped CTB/CVB (Super Fly 2 base = `EMPN+SCNC+MGM+TR`, which is behaviourally identical to the previous super fly `EMPN+SCNC+ALL3+TR`).
- **Adding more species/organs** (mega_franken, team_franken, designed_brain): null vs size-matched random. Dropped.
- **Robustness to lesion** (robust): prediction rejected; real wiring lost *more*. **Few-shot** (fewshot_delay): did not replicate under fair α. **Compass** proxy: null vs delay-matched random.
- plasticity, thinking: **no data** (run bugs) — not evidence either way.

## Recurring caveat (the big one)
Random wiring given the **same tricks** ties or beats real wiring in most tests: best_fly (ER_BEST beat BEST on all 3 tasks, raw p≈0.008–0.016), RANDMOD best on the maze (0.700 vs 0.637), robust, compass, fewshot_delay, hippo, mega_franken, and round 2 of the original reservoir study (ER MC 17.5 vs fly 13.6 after fair tuning). The clean real-wiring wins are narrow: delayed XOR in fly CX (but EI-shuffle ties) and myelin *placement* in the human patch. So Super Fly 2 must be judged against a random-wiring twin with identical tricks.

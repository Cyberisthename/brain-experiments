# Super Fly 2 — preregistration (main run)

Written and locked **before any tune or eval job**. Only the short-budget identity check
(`identity_check.py`, NTRAIN=15/NEVAL=6, seed 3 — not a tune or eval seed) has run; it confirmed the wrapper with all
ingredients off is bit-identical to `empn_v2b.run_fixed("EMPN+SCNC+MGM+TR")`.

## Agent
`superfly2.py` imports `empn.py` / `empn_v2b.py` unchanged and monkeypatches the fly circuit (`E.Fly`) and readout
(`V._feat`) inside each worker. Base learner = **EMPN+SCNC+MGM+TR** under v2b (τ=0.85 locked in v2b, NTRAIN×2=400 train + 60 eval
episodes, same 7×7 maze `E.Env(100+seed)`, food switching every 10 eps, loom/door). MGM base chosen because v2b showed
`EMPN+SCNC+ALL3+TR ≡ EMPN+SCNC+MGM+TR` bit-identically (CTB/CVB inert); dropping inert organs changes no behaviour.

Added ingredients (from LESSONS.md, replicated-helpful only):
1. **L1 depth-from-input delays**: hop distance from the sensory input set (ORN+VPN) along the circuit; neurons ranked by
   depth → 3 equal bins → presynaptic delay 1/2/3 inner iterations (deeper = longer; the sign of the H01 myelin-depth
   correlation, RULE_FF_DEPTH). DMAX=3 fixed a priori.
2. **L3 per-module time constant + specialist readout**: CX neurons get their own retain factor r_cx (others stay 0.5 as in
   v2b); a fixed random 32-d projection of CX state is a separate block-normalised readout block next to DN.
3. **L2 E/I**: real FlyWire signs kept (as before). The random twin keeps them too (EI_SHUF tied/won in xor_cx, so this is the fair control).
Dropped (null/failed): oscillation gating, neuromodulator gain, callosum layout, extra species/organs, CTB/CVB, hippocampal-structure claims.

## Tuning (only one knob, only on SUPERFLY2)
r_cx ∈ {0.5, 0.7, 0.85}, tune seeds 90, 91, 92. Pick highest mean success; ties → smaller r_cx. The recipe is written to
`out/recipe_lock.json` with its own sha256 **before** eval starts, and applied unchanged to SUPERFLY2_RANDWIRE ("identical tricks").

## Arms (eval seeds 0–7, each run once)
| Arm | What |
|---|---|
| SUPERFLY2 | recipe above on the real FlyWire circuit (8765 neurons) |
| SUPERFLY2_RANDWIRE | identical recipe; circuit rewired per seed by permuting postsynaptic targets within each presynaptic-sign class (keeps every neuron's out-degree, out-weights, Dale sign and total in-degree), rescaled to the real |λ|max; depths/delays recomputed on the rewired graph by the same rule |
| EMPN+SCNC+ALL3+TR | previous super fly, untouched v2b code (fresh rerun; raw v2b runs were lost in a box wipe) |
| RANDMOD | previous best (v2b 0.700), untouched v2b code, fresh rerun |
| FLY | plain fly, untouched v2b code, fresh rerun |

## Metrics (same as v2b)
Primary: **success** (eval food rate, 60 eps). Secondary: train food rate, threat hit when loom, steps to food, ‖Wq‖, sec.

## Primary contrasts (paired by seed; same maze per seed)
1. SUPERFLY2 vs EMPN+SCNC+ALL3+TR
2. SUPERFLY2 vs RANDMOD
3. SUPERFLY2 vs SUPERFLY2_RANDWIRE

Test: paired Wilcoxon signed-rank, two-sided, exact, zero differences dropped (scipy default); **Bonferroni ×3**, α=0.05.
Also reported (secondary, same correction): two-sided Mann–Whitney as in v2b. Note: with n=8 the smallest exact two-sided
p is 0.0078 (×3 = 0.023), so a significant win needs essentially every seed to favour one side.

## Success criteria (stated in advance)
- **"Better super fly"**: contrast 1 favours SUPERFLY2 with p_bonf < 0.05.
- **"New best fly in the maze"**: contrast 2 favours SUPERFLY2 with p_bonf < 0.05.
- **"Real wiring matters for Super Fly 2"**: contrast 3 favours SUPERFLY2 with p_bonf < 0.05.
- If no contrast passes, the verdict is **null**: report means and say the lessons did not transfer measurably to the maze.
  A higher mean without significance is reported as "not distinguishable". If RANDWIRE ≥ SUPERFLY2, say the tricks, not the wiring, drive any gain.
- Reproduction sanity (not a criterion): fresh reruns of FLY / RANDMOD / ALL3+TR are compared with the published v2b means.

## Artifacts
`out/tune.jsonl`, `out/recipe_lock.json`, `out/eval.jsonl`, `out/trained_SUPERFLY2_seed0.pkl` (60 eval trajectories +
run_fixed's trained state captured at the last eval step: Wq, TBU, SCNC, maps). Optional video `superfly2.mp4` (one test episode).

## Male wiring / inspection-rule follow-up
MaleCNS data and the INSPECTION.md design rules are being produced by another job. This main run does not wait for them.
A **separately locked amendment** (new sha256 + time) will add SUPERFLY2_MALE (male CX wiring) and SUPERFLY3_RULES
(Super Fly 2 + 1–3 inspection rules chosen before running), each with a random-wiring twin, once those files exist.

## CPU
Box is shared (other jobs running). WORKERS=3, nice 10. No GPU.

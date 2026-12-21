# Super Fly 2 — male amendment preregistration (SUPERFLY2_MALE + SUPERFLY3_RULES)

Written and locked **before any amendment tune or eval job**. No new tuning is allowed.
The Super Fly 2 main run is already complete (`PREREG.md` sha256
`4b1fd71953204698ec86f872ce2b9c0c9144824080da461d9072c5cc77c9f79e`, frozen 2026-11-12 09:02:43 EST).
`male_circuit.py` and the `amend.py` stub were previously built and smoke-tested at a tiny budget with
**no results used** (see Super Fly 2 `RESULTS.md`). `/workspace/flybrain/malecns/INSPECTION.md`
(sha256 `d015e0230b1ba936bd4e983e66908f7524832ffa30b552f5e930bcbefa54ac5c`) is exploratory; it is
the source of the design rules below, not a result of this amendment.

This amendment is intended to run on a Kaggle GPU T4 x2 machine (Internet OFF) so it does not load
the shared box. A tiny local CPU smoke test (non-eval seed, a few episodes) may be used only to
prove the package runs. That smoke test is not an eval and must not use seeds 0–7 or 90–92.

## Agent and recipe (unchanged from Super Fly 2)

The locked Super Fly 2 recipe is reused as-is. No knob is retuned.

- File: `regions/superfly2/out/recipe_lock.json` (file sha256
  `a1cab1dad044d8964215d84992510952461850629c74efdb4bae2717b223ab0f`; inner sha256
  `007e9d7c45395a1343a82e53680726a334a22b2a3242e306ee949ad0c76314b7`, written 10:07 EST before the
  Super Fly 2 eval).
- `r_cx = 0.7`, `dmax = 3`, `k_cx = 32`.
- Wrapper: `superfly2.py` imports `empn.py` / `empn_v2b.py` unchanged and monkeypatches the circuit
  and readout. Base learner = **EMPN+SCNC+MGM+TR** under v2b (τ=0.85 locked in v2b, NTRAIN×2 = 400
  train + 60 eval episodes, same 7×7 maze `E.Env(100+seed)`, food switching every 10 eps, loom/door).
- Ingredients: L1 depth-from-input delays, L3 per-module CX time constant + specialist readout, L2
  real signs kept (RANDWIRE twin keeps per-neuron sign and degree), L4/L5 inherited from v2b.

## SUPERFLY2_MALE

Replace the FlyWire CX block with the MaleCNS v1.0 CX, using `male_circuit.py` (seed 0 for the
type-reattachment RNG, then cached):

- Male CX: 2,950 neurons, 439,492 internal signed edges (`malecns/male_cx_graph.npz`, sha256
  `a221bd029c498e78938f9b6ddf87243475c18104f2160878eb63c1eb945a0a33`). MaleCNS v1.0, CC-BY
  (Berg et al., Cell 189(18):5504–5526, 2026).
- Female host circuit: `regions/empn/out/circuit.npz` (sha256
  `e1e2225bd61dbca7d29ffad177d961d57bc967eeeade965a7972257500d7c518`) and `circuit_meta.npz`
  (sha256 `c5c884e02eeea4acc9d15c22c9c81e7755095ba7c34fdaa8b452edd7a50847e6`).
- Non-CX↔CX edges keep their FlyWire weights and are re-attached by cell type (exact type, else CX
  family). Female CX neurons with no male match lose those external edges (reported).
- Signed weight magnitudes and Dale signs are kept. The whole circuit is then scaled to spectral
  radius **ρ = 0.95** (the same rule as `build_circuit.py`). Do not retune by matching Frobenius
  norms to random graphs.

## SUPERFLY3_RULES (inspection design rules, chosen before any run)

Start from the same male-CX-swapped circuit as SUPERFLY2_MALE, then apply the following locked
rules, taken from INSPECTION.md design rules 1–5. They are not tuned.

1. **Keep signed, type-structured weights.** Weight magnitudes and Dale signs stay. Weights are not
   shuffled. Within-type partner choice *may* be loosened according to the inspection; this arm does
   **not** loosen it (the optional relaxation is not used).
2. **Keep radius scaling at ρ = 0.95 and keep real E/I placement.** After the ER-ring change below,
   rescale the whole circuit to ρ = 0.95. Do not match Frobenius / "gain" to random graphs. Do not
   drop or flip inhibition; the real sign placement is kept.
3. **Do not maximize reciprocity, male density, or a faithful ER-ring copy.** The one active
   structural change is a **weakened ER→ER self-inhibition**: every synapse whose pre and post
   neurons are ellipsoid-body ring cells (male CX cell type starting with `"ER"`) is multiplied by
   **0.5**, then the whole matrix is rescaled to ρ = 0.95. Reciprocity is left as in the real male
   graph (not maximized, not cut). Density is the full male CX (not density-matched, not increased).
   These choices are explicit reported factors, not knobs.
4. **Male-specific / fru+ / dimorphic pathways are a behavioral add-on, not a memory hack.** This
   arm does **not** graft on extra oviIN inputs or extra PFL→DNa03 / DNb01 / DNa02 routing, and does
   not amplify fru+ (FC1, hΔ) cells as a memory feature. fru+ neurons that already sit inside the
   male CX block remain only because they are part of that block.
5. **This document, and the eval below, are frozen before any amendment run.**

## RANDWIRE twins (same procedure as Super Fly 2)

Degree- and Dale-preserving shuffle: permute the postsynaptic end of edges within each presynaptic
sign class. Keeps each neuron's out-degree, out-weights, Dale sign, and total in-degree; destroys
who-talks-to-whom. Rescaled to the parent matrix's |λ|max. Depths/delays are recomputed on the
rewired graph by the same L1 rule. The circuit RNG is `default_rng(777000 + seed)`, same as Super
Fly 2.

- `SUPERFLY2_MALE_RANDWIRE` = RANDWIRE of the unmodified male-CX-swapped circuit.
- `SUPERFLY3_RULES_RANDWIRE` = apply the ER→ER ×0.5 rule and ρ = 0.95 rescale first, **then**
  RANDWIRE that matrix (identical tricks and weight rule; wiring destroyed). This is the fair
  "identical tricks" control. Rewiring first would erase the ER block and make the rule a no-op.

## Arms (eval seeds 0–7, each run once)

| Arm | What |
|---|---|
| SUPERFLY2_MALE | locked SF2 recipe on the male-CX-swapped circuit |
| SUPERFLY2_MALE_RANDWIRE | identical recipe; RANDWIRE twin of the male circuit |
| SUPERFLY3_RULES | male circuit + locked inspection rules above + locked SF2 recipe |
| SUPERFLY3_RULES_RANDWIRE | identical rules and recipe; RANDWIRE after the ER→ER change |
| EMPN+SCNC+ALL3+TR | previous super fly, untouched v2b code, fresh run |
| RANDMOD | previous best (v2b 0.700), untouched v2b code, fresh run |
| FLY | plain fly, untouched v2b code, fresh run |

SUPERFLY2 (female FlyWire + SF2 recipe) is **not** re-run here. Its locked main-run numbers stay
on the original box and are not a primary contrast.

## Metrics (same as Super Fly 2 / v2b)

Primary: **success** (eval food rate, 60 eps). Secondary: train food rate, threat hit when loom,
steps to food, ‖Wq‖, sec.

## Primary contrasts (paired by seed; same maze per seed)

Test: paired Wilcoxon signed-rank, two-sided, exact, zero differences dropped (scipy default),
α = 0.05. Two families, each **Bonferroni ×3**. Also reported (secondary, same per-family
correction): two-sided Mann–Whitney as in v2b. With n = 8 the smallest exact two-sided Wilcoxon p
is 0.0078 (×3 = 0.0234), so a significant win needs essentially every seed to favour one side.
The two families answer different questions and are corrected separately; do not treat a raw p
from one family as significant under the other family's threshold.

Family A — male CX swap:

1. SUPERFLY2_MALE vs EMPN+SCNC+ALL3+TR
2. SUPERFLY2_MALE vs RANDMOD
3. SUPERFLY2_MALE vs SUPERFLY2_MALE_RANDWIRE

Family B — inspection rules:

4. SUPERFLY3_RULES vs SUPERFLY2_MALE
5. SUPERFLY3_RULES vs RANDMOD
6. SUPERFLY3_RULES vs SUPERFLY3_RULES_RANDWIRE

## Success criteria (stated in advance)

Family A:

- **"Better super fly"**: contrast 1 favours SUPERFLY2_MALE with p_bonf < 0.05.
- **"New best fly in the maze"**: contrast 2 favours SUPERFLY2_MALE with p_bonf < 0.05.
- **"Male wiring matters"**: contrast 3 favours SUPERFLY2_MALE with p_bonf < 0.05.
- If MALE_RANDWIRE ≥ SUPERFLY2_MALE, say the tricks, not the male wiring, drive any gain.

Family B:

- **"Rules improve the male swap"**: contrast 4 favours SUPERFLY3_RULES with p_bonf < 0.05.
- **"Rules yield a new best fly"**: contrast 5 favours SUPERFLY3_RULES with p_bonf < 0.05.
- **"Rules-modified wiring matters"**: contrast 6 favours SUPERFLY3_RULES with p_bonf < 0.05.
- If RULES_RANDWIRE ≥ SUPERFLY3_RULES, say the tricks / ER weakening, not the remaining real
  wiring, drive any gain.

If no contrast in a family passes, that family's verdict is **null**: report means and say the
male swap and/or the inspection rules did not transfer measurably to the maze. A higher mean
without significance is "not distinguishable".

Secondary, not a criterion: fresh reruns of FLY / RANDMOD / ALL3+TR compared with the published
v2b means (0.562 / 0.700 / 0.637). The official numerical backend is **CPU float64 scipy/numpy**,
the same as Super Fly 2; a Kaggle vs original-box difference is possible and will be reported.
SUPERFLY3_RULES vs the previous super fly is also reported as an uncorrected secondary contrast.

## Numerical backend and platform (locked)

- Official math: CPU, float64, scipy sparse and numpy, one process-local circuit at a time.
  GPU kernels are **not** part of the official path (they would change numerics). The Kaggle
  session is GPU T4 x2 because that is the approved job machine; workers use the machine's CPUs.
- WORKERS = number of CPUs (typically 4 on T4 x2). `OMP_NUM_THREADS=1` per process, as in SF2.
- One run per (arm, seed). No post-hoc tuning. Resumable via jsonl, same as `run.py`.
- Dataset slug: `lanneryen/superfly-male-data`. Notebook title: `superfly-male-amendment`.
  Internet OFF.

## Artifacts

`out_amend/rules_lock.json` (constants copied from this document, written before the first eval
job), `out_amend/eval.jsonl`, `out_amend/summary.json`. Optional trained pickles for
SUPERFLY2_MALE seed 0 and SUPERFLY3_RULES seed 0 (60 eval trajectories + trained state), if disk
allows.

## CPU / box

Do not run the full amendment on the shared box. Local work is limited to a `nice 19` smoke test
with a few episodes and a leftover seed (99). Do not touch JARVIS (ports 8099/8107), ngrok, or
the watchdog.

# RESULTS: Compass v7 + CHEMFLY (one locked run)

- PREREG sha256 `eed142be…441420c`, frozen 2026-11-16 08:51:45 EST. Code and network hashes are in `PREREG.freeze`, and the harness checked them at start.
- Run ran once: 08:51:53 to 09:25:56 EST, 34 min wall time on the box CPU (nice 19, 5 workers). No crash and no edits.
- Outputs are in `out/` (`summary.json`, `run.log`, per-arm CSVs).

## Verdict
- **v7 metric: INVALID.** S1 failed. S2, S3 and S4 passed.
- **P1 gate: FAIL.** The metric is invalid, and CHEMFLY's gain is outside the window: 0.280 / 0.373 = 0.75×, below the 0.85× lower limit.
- **CHEMFLY SUCCESS: FAIL.** It beats SCRAMBLED_RECEPTORS. It **loses** to OLD_LABELS and PARAM_NUISANCE.
- **P2 (visual anchoring): FAIL.** CHEMFLY is the same as NO_VISUAL and KO_OA.

## Stage A: the v7 measurement kernel
- The fitted kernel (train flies only) is d = 0, τ_on = 0.05 s, τ_off = 0.15 s. This is the grid's corner, i.e. the least filtering the grid allowed.
- With that kernel the perfect integrator reaches train gs 0.283, while the data train gs is 0.517.
- Even the smallest kernel in the grid roughly halves the integrator's gain. So the "pure delay + rise/decay" family cannot reproduce real-fly gain_slope here. The grid had no "no filter / τ→0" option, and that design error is mine.

| check (held-out) | value | rule | pass |
|---|---|---|---|
| S1 perfect integrator vs data | gs 0.373 vs 0.560 (gap 0.19); corr 0.53 | gap ≤ 0.15, corr > 0 | **no** |
| S2 shuffled-ω (8 seeds) | mean gs 0.010, max 0.020 | \|mean\| < 0.2, each < 0.5·oracle | yes |
| S3 stationary bump | gs 0 | \|gs\| < 0.2 | yes |
| S4 negated integrator | gs −0.373 | < 0 | yes |

The metric is no longer blind: it separates real, shuffled and stationary signals cleanly. Its absolute scale is still off.

## Stage B/C: P1, held-out dark flies (n = 7)
- Data: gs 0.560, corr 0.342. Perfect integrator: gs 0.373, corr 0.53.
- Below, Δerr = mean over flies of (|gs_ctrl − gs_data| − |gs_CHEM − gs_data|). Positive means CHEMFLY is closer to the data.
- Bootstrap uses 10,000 resamples; p values are Holm-corrected across the 15 controls.

| arm | gs | corr | Δerr [95% CI] | Holm p | CHEMFLY better? |
|---|---|---|---|---|---|
| **CHEMFLY** (pol +1, c 1) | 0.280 | 0.461 | – | – | – |
| OLD_LABELS (**required**) | 0.337 | 0.510 | −0.057 [−0.106, −0.009] | 1.0 | **no, worse** |
| SCRAMBLED_RECEPTORS (**required**) | 0.176 | 0.385 | +0.104 [0.081, 0.127] | 0.0015 | yes |
| PARAM_NUISANCE (**required**) | 0.330 | 0.510 | −0.050 [−0.097, −0.005] | 1.0 | **no, worse** |
| EM_LABELS | 0.341 | 0.505 | −0.061 | 1.0 | no, worse |
| SIGN_FLIP (harness +ctrl) | 0.013 | 0.008 | +0.267 | 0.0015 | yes (expected) |
| D7PEN_PLUS (+0.5 test arm) | 0.050 | 0.125 | +0.230 | 0.0015 | yes |
| RANDOM_WIRING | 0.008 | 0.028 | +0.272 | 0.0015 | yes |
| KO_DA | 0.271 | 0.475 | +0.009 | 0.99 | no (n.s.) |
| KO_OA | 0.282 | 0.462 | −0.003 | 1.0 | no |
| KO_mAChRB | 0.174 | 0.447 | +0.106 | 0.0015 | yes |
| KO_GABAB | 0.268 | 0.458 | +0.012 | 0.0015 | yes (tiny) |
| KO_mGluR | 0.276 | 0.464 | +0.004 | 0.010 | yes (tiny) |
| KO_GLIA | 0.264 | 0.460 | +0.016 | 0.0015 | yes (tiny) |
| TIME_SHUFFLED_MOD | 0.284 | 0.469 | −0.004 | 1.0 | no |
| CONSTANT_MOD | 0.290 | 0.471 | −0.010 | 1.0 | no, slightly worse |

Train-side notes:
- CHEMFLY failed the synthetic range check, as disclosed pre-data: gain collapses at ω = 4 rad/s.
- SCRAMBLED, SIGN_FLIP, D7PEN_PLUS and RANDOM_WIRING mostly could not be calibrated (k hit its cap). That explains their near-zero gains.

## P2, held-out 1x closed loop (4 flies with usable 1x)
- R_off: data 0.693 (dark 0.384), CHEMFLY 0.760, NO_VISUAL 0.760, KO_OA 0.821, EM_LABELS 0.840, OLD_LABELS 0.919.
- All four comparisons have Holm p = 1.0.
- CHEMFLY ≈ NO_VISUAL, so the visual ER drive does essentially nothing to the bump in this model. Offset stability here comes from the attractor itself, not from vision or OA-gated learning.

## What this does and doesn't show
- **Wiring matters a lot.** Random wiring, a sign flip on Δ7, or the +0.5 Δ7→PEN excitation all destroy the compass.
- **Receptor identity matters.** Scrambling receptor expression across cell types breaks it.
- **The mAChR-B brake is the one chemical component with a large effect.** Knocking it out makes the fit worse by 0.11.
- DA, OA, GABA-B, mGluR and glia have small or no effects on this metric.
- **Time-locking the modulators does not help.** Time-shuffled and constant modulators do as well or better. The modulators act as static gain changes, not as dynamic signals.
- **The full chemistry is worse than plain EM labels, and worse than a nuisance model with the same number of parameters.** On this dataset and metric, the added chemistry does not earn its place.
- Caveat: everything sits under an invalid absolute metric. Every model, and the perfect integrator, undershoots data gain. Rankings between arms are informative, but the absolute gate is not.

## Not done
- MaleCNS replication: no per-neuropil split, so the compartment rule cannot be applied.
- 2x trials: the meaning of `angle` is ambiguous.
- No rerun and no tuning. A v8 would need a new prereg, including a no-filter option in the kernel grid.

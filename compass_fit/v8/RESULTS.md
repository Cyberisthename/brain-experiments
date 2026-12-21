# RESULTS: Compass v8 + CHEMFLY (one locked run)

- PREREG sha256 `92412913…076187f`, frozen 2026-11-16 10:30:33 EST. Code and network hashes are in `PREREG.freeze`, and the harness checked them at start.
- The run happened once, from 10:30:39 to 11:21:38 EST (51 min, box CPU, nice 19, 5 workers). It did not crash and nothing was edited.
- Outputs are in `out/`.

## Verdict
- **Pre-freeze feasibility (train flies only): PASS.** A pure delay of 0.08 s with no filter gives perfect-integrator train gs 0.565 vs data 0.517.
- **v8 metric: VALID.** S1–S4 all pass.
- **P1 gate: FAIL.** CHEMFLY held-out gs is 0.439, which is 0.71× the oracle (0.614). The window starts at 0.85×.
- **CHEMFLY SUCCESS: FAIL.** It beats SCRAMBLED_RECEPTORS but does **not** beat OLD_LABELS or PARAM_NUISANCE. Against those two it is slightly worse, though not significantly.
- **P2: FAIL.** CHEMFLY is the same as NO_VISUAL again.

## Stage A: measurement (fixed)

| check (held-out, kernel d = 0.08 s, no filter) | value | rule | pass |
|---|---|---|---|
| S1 perfect integrator vs data | gs 0.614 vs 0.560 (gap 0.054); corr 0.68 | gap ≤ 0.15, corr > 0 | yes |
| S2 shuffled-ω (8 seeds) | mean 0.009, max 0.022 | \|mean\| < 0.2, each < 0.5·oracle | yes |
| S3 stationary | 0.00 | \|gs\| < 0.2 | yes |
| S4 negated | −0.614 | < 0 | yes |

- On training flies, every v7-style rise/decay kernel stays at gs ≤ 0.30. With no filter and zero delay the integrator scores gs = 1.0.
- So the real flies' gs of about 0.5 is mostly an 80 ms timing lag at the 0.09 s frame rate, not low-pass smoothing.
- The integrator's measured delay (0.092 s) is still frame-quantised, below the data's 0.163 s. This is reported only.

## P1: held-out dark flies (n = 7; data gs 0.560, corr 0.342)

How to read the table:
- Δerr = mean over flies of (|gs_ctrl − gs_data| − |gs_CHEM − gs_data|). A positive value means CHEMFLY is closer to the data.
- Holm correction is across 15 controls.
- "Selected on train" is (c, pol, whether the synthetic check passed).

| arm | selected on train | gs | corr | Δerr [95% CI] | Holm p | CHEMFLY better? |
|---|---|---|---|---|---|---|
| **CHEMFLY** | c 0.5, +1, syn ok | 0.439 | 0.624 | – | – | – |
| OLD_LABELS (**req.**) | c 1, syn ok | 0.499 | 0.664 | −0.014 [−0.054, 0.026] | 1.0 | **no** |
| SCRAMBLED_RECEPTORS (**req.**) | c 0.25, syn fail | 0.374 | 0.594 | +0.058 [0.031, 0.083] | 0.0015 | yes |
| PARAM_NUISANCE (**req.**) | c 0.25, syn ok | 0.497 | 0.664 | −0.013 [−0.053, 0.025] | 1.0 | **no** |
| EM_LABELS | c 0.5 | 0.505 | 0.655 | −0.019 | 1.0 | no |
| SIGN_FLIP | | −0.007 | 0.008 | +0.439 | 0.0015 | yes |
| D7PEN_PLUS | | 0.442 | 0.547 | +0.007 | 1.0 | no |
| RANDOM_WIRING | | 0.015 | 0.061 | +0.417 | 0.0015 | yes |
| KO_DA | | 0.410 | 0.625 | +0.022 | 0.045 | yes (small) |
| KO_OA | | 0.440 | 0.624 | −0.002 | 1.0 | no |
| KO_mAChRB | | 0.339 | 0.605 | +0.093 | 0.0015 | yes |
| KO_GABAB | | 0.435 | 0.625 | +0.003 | 0.018 | yes (tiny) |
| KO_mGluR | | 0.440 | 0.629 | −0.002 | 1.0 | no |
| KO_GLIA | | 0.437 | 0.624 | +0.002 | 0.62 | no |
| TIME_SHUFFLED_MOD | | 0.433 | 0.625 | +0.006 | 0.0015 | yes (tiny) |
| CONSTANT_MOD | | 0.435 | 0.624 | +0.002 | 0.55 | no |

Descriptive (not tested): CHEMFLY vs the perfect integrator gives Δerr +0.028 [−0.057, 0.120], so they are about equally far from the data. CHEMFLY sits about 0.12 below the data. The integrator sits about 0.05 above it.

## P2: held-out 1x closed loop (4 flies)
- R_off values: data 0.693, CHEMFLY 0.821, NO_VISUAL 0.820, KO_OA 0.864, EM_LABELS 0.836, OLD_LABELS 0.898.
- All Holm p = 1.0.
- The visual pathway still has no measurable effect on the bump.

## Interpretation
1. **The measurement is now right.** v7 failed because the kernel family could not represent "no smoothing". With a pure-delay option the integrator matches real flies on held-out data within 0.05, and every null still fails. Future experiments should use this metric.
2. **The high-speed fix worked on synthetic inputs.** With the bounded gate and c = 0.5, CHEMFLY passed the synthetic check and was selected with syn_ok. Its held-out gain rose from 0.28 (v7) to 0.44.
3. **The chemistry still does not earn its place.**
   - CHEMFLY ties with, or is slightly worse than, uniform-sign EM labels and the parameter-matched nuisance model.
   - It is better than scrambled receptor maps and broken wiring, so receptor identity and connectome structure carry information.
   - Within the chemistry, only the mAChR-B brake matters. Removing it costs 0.09 of fit.
   - DA (+0.02), GABA-B (tiny) and modulator timing (+0.006) are significant but have negligible effects.
   - OA, glia and mGluR have no effect.
   - This matches v7: on dark-trial gain, the modulators act as near-static gain terms.
4. CHEMFLY under-rotates (0.71× the integrator). The P1 window is defined relative to the integrator, so it fails the gate even though its error relative to the real flies is about the same as the integrator's.

## Not done
- MaleCNS replication, 2x trials, Dh31 and 5-HT were not run, for the same reasons as in v7.
- No rerun and no tuning after the freeze.

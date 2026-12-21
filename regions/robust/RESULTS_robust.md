# Robustness results

Prereg: `PREREGISTRATION_robust.md`. Lesion finished 2026-10-28; noise/few-shot/hyper still running (noise first pass failed on NumPy `trapz`→rerunning with `trapezoid`).

## (1) Lesion — COMPLETE (8 seeds × 5 arms)

Retention = MC_les/MC_intact (↑) or NARMA_intact/NARMA_les clipped to [0,2] (↑). W not retrained; readout retrained. Random and hub-targeted deletions at 5/10/20/40%.

### Intact baselines (same protocol as frankenstein fast)

| arm | MC ↑ | NARMA ↓ |
|---|---:|---:|
| FLY_CX | 6.276 ± 1.032 | 0.618 ± 0.034 |
| FRANKEN | 7.020 ± 0.901 | 0.589 ± 0.031 |
| ER | 7.585 ± 1.313 | 0.570 ± 0.036 |
| SHUF | 6.093 ± 1.593 | 0.571 ± 0.033 |
| DENS_MATCHED | 5.589 ± 1.136 | 0.573 ± 0.037 |

### Mean retention across 5/10/20/40% (per-seed mean of four fracs)

| arm | MC random | MC hub | NARMA random | NARMA hub |
|---|---:|---:|---:|---:|
| FLY_CX | 0.887 ± 0.025 | 0.810 ± 0.014 | 0.940 ± 0.012 | 0.921 ± 0.019 |
| FRANKEN | 0.880 ± 0.031 | 0.780 ± 0.036 | 0.948 ± 0.008 | 0.904 ± 0.021 |
| ER | 0.982 ± 0.017 | 1.014 ± 0.027 | 0.992 ± 0.008 | 1.000 ± 0.004 |
| SHUF | 1.233 ± 0.220 | 1.108 ± 0.111 | 1.003 ± 0.010 | 1.005 ± 0.010 |
| DENS_MATCHED | 1.309 ± 0.141 | 1.227 ± 0.104 | 1.006 ± 0.017 | 1.009 ± 0.014 |

### Retention at 40% lesion

| arm | MC random | MC hub | NARMA random | NARMA hub |
|---|---:|---:|---:|---:|
| FLY_CX | 0.761 ± 0.052 | 0.709 ± 0.021 | 0.865 ± 0.025 | 0.864 ± 0.033 |
| FRANKEN | 0.734 ± 0.048 | 0.752 ± 0.041 | 0.865 ± 0.027 | 0.878 ± 0.021 |
| ER | 0.913 ± 0.032 | 1.017 ± 0.028 | 0.976 ± 0.014 | 0.999 ± 0.005 |
| SHUF | 1.305 ± 0.305 | 1.113 ± 0.109 | 0.998 ± 0.014 | 1.004 ± 0.011 |
| DENS_MATCHED | 1.424 ± 0.218 | 1.246 ± 0.113 | 1.004 ± 0.026 | 1.010 ± 0.015 |

### Absolute MC at 40% lesion (not just retention)

| arm | intact MC | @40% random | @40% hub |
|---|---:|---:|---:|
| FLY_CX | 6.276 | 4.779 | 4.458 |
| FRANKEN | 7.020 | 5.168 | 5.302 |
| ER | 7.585 | 6.935 | 7.697 |
| SHUF | 6.093 | 7.599 | 6.676 |
| DENS_MATCHED | 5.589 | 7.822 | 6.894 |

### Retention by fraction — MC random

| arm | 5% | 10% | 20% | 40% |
|---|---:|---:|---:|---:|
| FLY_CX | 0.968 | 0.946 | 0.872 | 0.761 |
| FRANKEN | 0.965 | 0.953 | 0.869 | 0.734 |
| ER | 1.005 | 1.012 | 0.996 | 0.913 |
| SHUF | 1.158 | 1.168 | 1.300 | 1.305 |
| DENS_MATCHED | 1.135 | 1.270 | 1.404 | 1.424 |

### Retention by fraction — MC hub

| arm | 5% | 10% | 20% | 40% |
|---|---:|---:|---:|---:|
| FLY_CX | 0.916 | 0.828 | 0.786 | 0.709 |
| FRANKEN | 0.806 | 0.799 | 0.764 | 0.752 |
| ER | 1.008 | 1.014 | 1.015 | 1.017 |
| SHUF | 1.098 | 1.108 | 1.111 | 1.113 |
| DENS_MATCHED | 1.195 | 1.228 | 1.240 | 1.246 |

### FRANKEN vs controls (lesion-family Bonferroni m=32)

| metric | FRANKEN | control | ctrl | Δ | p | p_bonf | sig |
|---|---:|---|---:|---:|---:|---:|---|
| mean_ret_MC_random | 0.880 | ER | 0.982 | -0.101 | 0.0002 | 0.0050 | YES |
| mean_ret_MC_random | 0.880 | SHUF | 1.233 | -0.352 | 0.0002 | 0.0050 | YES |
| mean_ret_MC_random | 0.880 | DENS_MATCHED | 1.309 | -0.428 | 0.0002 | 0.0050 | YES |
| mean_ret_MC_random | 0.880 | FLY_CX | 0.887 | -0.006 | 0.1949 | 1.0000 | no |
| mean_ret_MC_hub | 0.780 | ER | 1.014 | -0.233 | 0.0002 | 0.0050 | YES |
| mean_ret_MC_hub | 0.780 | SHUF | 1.108 | -0.327 | 0.0002 | 0.0050 | YES |
| mean_ret_MC_hub | 0.780 | DENS_MATCHED | 1.227 | -0.447 | 0.0002 | 0.0050 | YES |
| mean_ret_MC_hub | 0.780 | FLY_CX | 0.810 | -0.029 | 0.0499 | 1.0000 | no |
| mean_ret_NARMA_random | 0.948 | ER | 0.992 | -0.044 | 0.0002 | 0.0050 | YES |
| mean_ret_NARMA_random | 0.948 | SHUF | 1.003 | -0.055 | 0.0002 | 0.0050 | YES |
| mean_ret_NARMA_random | 0.948 | DENS_MATCHED | 1.006 | -0.058 | 0.0002 | 0.0050 | YES |
| mean_ret_NARMA_random | 0.948 | FLY_CX | 0.940 | 0.007 | 0.5054 | 1.0000 | no |
| mean_ret_NARMA_hub | 0.904 | ER | 1.000 | -0.095 | 0.0002 | 0.0050 | YES |
| mean_ret_NARMA_hub | 0.904 | SHUF | 1.005 | -0.101 | 0.0002 | 0.0050 | YES |
| mean_ret_NARMA_hub | 0.904 | DENS_MATCHED | 1.009 | -0.105 | 0.0002 | 0.0050 | YES |
| mean_ret_NARMA_hub | 0.904 | FLY_CX | 0.921 | -0.017 | 0.0830 | 1.0000 | no |
| at40_MC_random | 0.734 | ER | 0.913 | -0.179 | 0.0002 | 0.0050 | YES |
| at40_MC_random | 0.734 | SHUF | 1.305 | -0.572 | 0.0002 | 0.0050 | YES |
| at40_MC_random | 0.734 | DENS_MATCHED | 1.424 | -0.690 | 0.0002 | 0.0050 | YES |
| at40_MC_random | 0.734 | FLY_CX | 0.761 | -0.027 | 0.5737 | 1.0000 | no |
| at40_MC_hub | 0.752 | ER | 1.017 | -0.265 | 0.0002 | 0.0050 | YES |
| at40_MC_hub | 0.752 | SHUF | 1.113 | -0.361 | 0.0002 | 0.0050 | YES |
| at40_MC_hub | 0.752 | DENS_MATCHED | 1.246 | -0.494 | 0.0002 | 0.0050 | YES |
| at40_MC_hub | 0.752 | FLY_CX | 0.709 | 0.042 | 0.0499 | 1.0000 | no |
| at40_NARMA_random | 0.865 | ER | 0.976 | -0.111 | 0.0002 | 0.0050 | YES |
| at40_NARMA_random | 0.865 | SHUF | 0.998 | -0.133 | 0.0002 | 0.0050 | YES |
| at40_NARMA_random | 0.865 | DENS_MATCHED | 1.004 | -0.139 | 0.0002 | 0.0050 | YES |
| at40_NARMA_random | 0.865 | FLY_CX | 0.865 | -0.000 | 0.9591 | 1.0000 | no |
| at40_NARMA_hub | 0.878 | ER | 0.999 | -0.121 | 0.0002 | 0.0050 | YES |
| at40_NARMA_hub | 0.878 | SHUF | 1.004 | -0.126 | 0.0002 | 0.0050 | YES |
| at40_NARMA_hub | 0.878 | DENS_MATCHED | 1.010 | -0.132 | 0.0002 | 0.0050 | YES |
| at40_NARMA_hub | 0.878 | FLY_CX | 0.864 | 0.015 | 0.3823 | 1.0000 | no |

### Plain verdict — lesion

**Prediction rejected.** Prereg said FRANKEN/FLY_CX would lose less under lesion than ER. The opposite happened.

- FRANKEN mean MC retention (random) **0.880** vs ER **0.982**, SHUF **1.233**, DENS_MATCHED **1.309** — all three losses survive Bonferroni (p_bonf=0.005).
- Hub lesions: FRANKEN **0.780** vs ER **1.014** / SHUF **1.108** / DENS **1.227** — same pattern.
- FLY_CX ≈ FRANKEN (no significant difference after Bonf). Real multi-species graft does not protect beyond fly CX alone.
- Absolute MC at 40% random: DENS 7.82 > SHUF 7.60 > ER 6.94 > FRANKEN 5.17 > FLY 4.78. Random arms not only retain more — they end higher.
- Retention > 1 for SHUF/DENS means lesioning *improved* MC. Likely: overcomplete random reservoirs benefit from sparsification (less interference); real wiring is already sparse/low-dimensional so every deleted neuron costs echo capacity.
- NARMA shows the same direction with smaller gaps (FRANKEN still loses every Bonf contrast vs ER/SHUF/DENS).

Honest one-liner: **on this lesion suite, real frankenstein wiring is more fragile than matched random, not more robust.**

## (2) Noise — rerunning (first pass crashed: NumPy 2 removed `np.trapz`)

## (3) Few-shot — running

## (4) Hyperparameter grid — queued after few-shot

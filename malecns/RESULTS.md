# RESULTS — Male (MaleCNS v1.0) vs female (FlyWire v783) central complex as a reservoir

PREREG.md sha256 `f2bfbccd5e73fee33f85d27cf363b2e9685b569c523c85c74bc57a527f66a866`, frozen 2026-11-12 08:34:27 EST, before any reservoir run.
Run once with the frozen settings; analysis = `analyze.py` exactly as preregistered. Raw: `results_main/results.csv`, `results_main/analysis.json`.

## Key findings
1. **The male CX reproduces the female's memory result.** Real wiring gives about 2x the memory capacity of random wiring (ER) in both sexes, and about 1.4x that of degree-matched shuffles (all p ≤ 5e-5).
2. **The female's weak spot also reproduces.** Real male wiring is again worse at the harder computing tasks (NARMA-10, T0). In the full male graph, 3 of 4 tests pass Bonferroni; the 4th points the same way.
3. **We found no sex difference.** Measured relative to their own random controls, male and female differ by at most 4% on memory and NARMA, and by at most 13% on T0. None of the 12 cross-sex ratio tests is significant.
4. **The male having 46% more connections changes nothing.** Pruning the male graph to the female's edge count gives the same numbers.
5. **The female rerun matches round 1 to within 0.7%** on every metric, so the pipeline is reproducible.

## Sizes (extraction rule: annotation class "CX", induced subgraph; sign: GABA/Glu = inhibitory, else excitatory)
| | neurons | connections | synapses | exc / inh connections | inhibitory share of synapses | inhibitory neurons |
|---|---:|---:|---:|---:|---:|---:|
| female FlyWire v783 | 2,875 | 300,234 | 1,360,661 | 163,416 / 136,818 | 51.7% | 33.7% |
| male MaleCNS v1.0 | 2,950 | 439,492 | 2,791,672 | 242,274 / 197,218 | 54.4% | 31.3% |
| male density-matched (MT) | 2,950 | 300,234 (strongest kept) | – | – | – | – |

## Results (12 seeds, mean ± sd; LEAK 0.5, ρ 0.95, untuned)
| network | condition | Memory capacity ↑ | NARMA-10 NRMSE ↓ | T0 MSE ↓ |
|---|---|---:|---:|---:|
| Female | REAL | **8.84 ± 0.41** | 0.504 ± 0.026 | 0.0620 ± 0.0107 |
| Female | ER | 4.24 ± 0.33 | 0.465 ± 0.043 | 0.0355 ± 0.0024 |
| Female | DEG shuffle | 6.49 ± 0.64 | 0.443 ± 0.037 | 0.0428 ± 0.0091 |
| Male | REAL | **8.51 ± 0.43** | 0.514 ± 0.023 | 0.0672 ± 0.0129 |
| Male | ER | 4.40 ± 0.90 | 0.469 ± 0.052 | 0.0356 ± 0.0121 |
| Male | DEG shuffle | 5.95 ± 0.70 | 0.442 ± 0.037 | 0.0481 ± 0.0092 |
| Male density-matched | REAL | **8.49 ± 0.43** | 0.514 ± 0.023 | 0.0672 ± 0.0128 |
| Male density-matched | ER | 4.13 ± 0.29 | 0.473 ± 0.049 | 0.0377 ± 0.0082 |
| Male density-matched | DEG shuffle | 6.20 ± 0.62 | 0.437 ± 0.034 | 0.0515 ± 0.0135 |

## Preregistered tests (Bonferroni α = 0.05/15 = 0.00333)
| test | male (primary) p | pass | male density-matched p | pass |
|---|---:|:-:|---:|:-:|
| H1 MC REAL > ER | 4e-5 | ✅ | 4e-5 | ✅ |
| H1 MC REAL > DEG | 5e-5 | ✅ | 4e-5 | ✅ |
| H2 NARMA REAL worse than ER | 0.035 | ❌ (right direction) | 0.040 | ❌ (right direction) |
| H2 NARMA REAL worse than DEG | 3.1e-4 | ✅ | 1.6e-4 | ✅ |
| H2 T0 REAL worse than ER | 2.0e-4 | ✅ | 6e-5 | ✅ |
| H2 T0 REAL worse than DEG | 1.1e-3 | ✅ | 0.010 | ❌ (right direction) |
| H3 REAL/null ratio, male vs female (6 tests) | min p 0.29; largest gap −9.8% (T0/DEG) | none meaningful | min p 0.16; largest gap −13% (T0/DEG, p=0.44) | none meaningful |
| H4 raw REAL, male vs female (3 tests) | MC −2.7% (p 0.10), NARMA +2.8%, T0 +4.8% | none | MC −2.9% (p 0.053) | none |

## Verdicts against the preregistered rules
- **Signature:** the full male graph meets the rule for "male CX replicates the female reservoir signature" (H1 2/2, H2 3/4). The density-matched male counts as "partial" (H1 2/2, H2 2/4), because two H2 tests miss Bonferroni even though they point the right way.
- **Sex difference:** none of the H3 tests is meaningful in either male graph, so the verdict is **"no evidence of a sex difference beyond wiring density"**. This is a null result.
- **Reproduction check:** it passed. Female means are within 0.7% of round 1 (MC 8.841 vs 8.84; NARMA 0.504; T0 0.0620).
- **Prediction scorecard:**
  - H1 predicted "yes" and was right.
  - H2 predicted "yes" and was mostly right.
  - H3 predicted "no difference" and was right.
  - H4 predicted the raw values "may differ". They didn't, after spectral-radius scaling.

## Caveats
- **Different reconstruction pipelines.** The male is FIB-SEM with FlyEM segmentation and proofreading. The female is ssTEM with FlyWire. The male's 2x synapse count and +46% connections are probably mostly pipeline, not biology. The minconf-0.5 male table was used without a threshold, as preregistered.
- **Different neurotransmitter predictors.** Signs come from different predictors. Male uses `consensus_nt`, while female uses Shiu et al.'s edge signs. The predictors disagree on modulatory labels: female has 147 serotonin-labelled CX neurons versus 50 in the male, and 33 female hDelta neurons are labelled serotonergic. Both still map serotonin to excitatory, so the signs are barely affected.
- **One adult of each sex, one reservoir design, one untuned hyperparameter setting.** Round 2 already showed that tuning per arm can let ER beat the fly on memory capacity.
- **Same CX definition, different naming.** The CX definition uses the same "CX" class label in both datasets, but type names differ (for example, male `ER3d_a`–`_e` versus female `ER3d`).
- **T1 dropped.** T1 was dropped because `adapters/*.json` is absent, as stated in the prereg.
- **Interrupted run, resumed deterministically.** The run was killed twice: once by OOM from other jobs on the shared box, and once by a reboot at about 9:37 AM EST. It resumed by skipping completed (network, seed) blocks. Every block is deterministic: the restarted M seed 5 REAL matched to about 1e-9, and the female matched round 1. Completed rows were rebuilt from the run logs after the reboot wiped `out/`. No settings changed.
- **Data credit:** Berg et al., *Cell* 189(18):5504–5526 (2026), doi:10.1016/j.cell.2026.08.015 (MaleCNS v1.0, CC-BY); FlyWire (Dorkenwald et al. 2024, Schlegel et al. 2024); Shiu et al. 2024.

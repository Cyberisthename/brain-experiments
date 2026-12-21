# RESULTS — bio_wired_net

Prereg: `PREREG_bio_wired_net.md` (frozen 2026-10-29 08:31:39 EDT).

Primary (Bonferroni α=0.05/6): each of EI_SBM, DEPTH, BOTH vs RAND_MATCH on XOR (higher better) and CHAR (lower better). Seeds 1100–1111.


## Summary (mean ± sd over seeds)

| arm | XOR acc ↑ | CHAR CE ↓ | NARMA NRMSE ↓ | n_params |
|---|---|---|---|---|
| EI_SBM | 0.649±0.054 | 2.046±0.024 | nan±nan | 10873 |
| DEPTH | 0.596±0.077 | 2.006±0.017 | nan±nan | 10873 |
| BOTH | 0.645±0.119 | 2.218±0.026 | nan±nan | 10873 |
| RAND_MATCH | 0.514±0.009 | 1.819±0.017 | nan±nan | 10873 |
| DENSE | 1.000±0.000 | 2.068±0.012 | nan±nan | 9702 |

## Primary tests vs RAND_MATCH (paired Wilcoxon, Bonferroni)

| comparison | task | direction | p raw | p adj | pass? |
|---|---|---|---|---|---|
| EI_SBM vs RAND_MATCH | XOR | greater | 0.0002441 | 0.001465 | YES |
| EI_SBM vs RAND_MATCH | CHAR | less | 1 | 1 | no |
| DEPTH vs RAND_MATCH | XOR | greater | 0.0002441 | 0.001465 | YES |
| DEPTH vs RAND_MATCH | CHAR | less | 1 | 1 | no |
| BOTH vs RAND_MATCH | XOR | greater | 0.0002441 | 0.001465 | YES |
| BOTH vs RAND_MATCH | CHAR | less | 1 | 1 | no |

**Primary verdict:** NOT SUPPORTED — no bio arm beats RAND_MATCH on both primary endpoints after Bonferroni. (3/6 comparisons significant).


## Learning curves
See `figs/bio_wired_net.png` (mean metric vs epoch ± SEM).


## Honesty notes

- Hyperparams tuned on seeds 90–92 only (EI_SBM + RAND_MATCH, XOR+CHAR).

- Eval seeds 1100–1111 held out.

- Dense arm uses smaller N so parameter count ≈ sparse nnz + Win + readout.

- CPU PyTorch BPTT; ≤2 workers; engine2 concurrent.


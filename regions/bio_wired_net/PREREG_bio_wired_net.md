# PREREGISTRATION — bio_wired_net

**Frozen at:** 2026-10-29 08:31:39 EDT (America/New_York)  
**Repo path:** `regions/bio_wired_net/`  
**Status:** preregistered before any evaluation scores on seeds 1100–1111.

## Question

Do recurrent wiring biases taken from prior flybrain wins — (a) FlyWire CX excitatory/inhibitory stochastic-block densities+signs (`DESIGN_EI_ONLY` / CX `ei_blocks`), and/or (b) feedforward-depth–timed delays (`RULE_FF_DEPTH` from `myelin_mechanism`) — improve a **trainable** small rate-RNN (BPTT/Adam) over a density- and E/I-fraction–matched random mask, on delayed XOR and a tiny character LM task?

## Model

- Rate RNN: \(x_{t+1} = (1-\alpha) x_t + \alpha \tanh(W_{\mathrm{eff}}[x] + W_{\mathrm{in}} u_t + b)\), leak \(\alpha\) tuned.
- Hidden size **N = 512** for sparse arms.
- **Trainable** nonzero weights under a frozen binary mask (and frozen signs for E/I arms); Adam + BPTT.
- Delay arms: integer per-edge delays in \(\{1,\ldots,D_{\max}=5\}\); implementation = tapped delay buffer of past states (no learnable delays).
- Threads / workers: **≤ 2** (shared box).

## Arms (wiring only; same train budget)

| Arm | Wiring |
|-----|--------|
| `EI_SBM` | Mask+signs from CX E/I SBM (frac_E≈0.5917; block dens from `extracted_stats.json` cx.ei_blocks). Delays all 1. |
| `DEPTH` | ER-matched density mask with random signs (or ±1 with same E/I frac on nodes); delays from BFS depth from a fixed input set (L4-analogue): deeper → longer delay (matches `spearman_mf_depth < 0` → less myelin → longer delay via `myelin_to_delay`). |
| `BOTH` | EI_SBM mask+signs + DEPTH delays on that graph. |
| `RAND_MATCH` | Same total density and same E/I neuron fraction as EI_SBM, but **block structure destroyed** (edges rewired / Bernoulli with global dens; signs shuffled among edges preserving E→*/I→* magnitude of counts approximately by keeping node signs and resampling edges uniformly). Delays all 1. |
| `DENSE` | Fully connected unconstrained RNN with hidden size \(N_d = \mathrm{round}(\sqrt{\mathrm{nnz}(\mathrm{EI\_SBM})})\) so parameter count ≈ sparse nnz (+ shared Win/b accounting noted in RESULTS). Delays all 1. |

Frozen CX block densities (copied from designed_brain `extracted_stats.json`):

- frac_E = 0.5916521739130435  
- dens: I→I 0.053294, I→E 0.025839, E→I 0.031486, E→E 0.038859  
- Graph template seed for EI_SBM structure: 7 (same as DESIGN_GRAPH_SEED); per-eval seed only re-inits trainable weights and task noise.

## Tasks

1. **delayed XOR**, delay d=5 (binary accuracy; primary).  
2. **NARMA-10** (NRMSE; secondary).  
3. **char-level next-char** on first ~100KB of Gutenberg *Alice’s Adventures in Wonderland* (`data/alice.txt`, public domain); bits/char or CE loss (primary).

## Hyperparameters

Tuned **only** on seeds **90, 91, 92** (never 1100–1111): learning rate, leak α, epochs, BPTT truncation length, batch size. Chosen config frozen in `out/hparams.json` before eval. Same hparams for every arm.

## Evaluation

- Seeds **1100–1111** (n=12), one run per (arm, seed, task).  
- Record full learning curves (train loss / task metric vs epoch) for sample-efficiency plots.

## Primary endpoints (Bonferroni)

Family: 6 tests = {EI_SBM, DEPTH, BOTH} × {XOR accuracy, char CE} vs `RAND_MATCH` (paired Wilcoxon over 12 seeds; higher XOR / lower CE better).  
α_fam = 0.05; per-test α = 0.05/6.  
**Win** for an arm if it beats RAND_MATCH on **both** XOR and char after correction.  
DENSE is a reference ceiling/floor, not in the primary family.

## Secondary

- NARMA NRMSE vs RAND_MATCH (uncorrected, descriptive).  
- Learning-curve AUC / epochs-to-threshold (descriptive).  
- Param counts and wall time.

## Analysis script

`analyze_bio_wired_net.py` → `RESULTS_bio_wired_net.md` + `figs/bio_wired_net.png`.

## Honesty

Null is allowed and expected to be reported. No peeking at 1100–1111 before freezing hparams.

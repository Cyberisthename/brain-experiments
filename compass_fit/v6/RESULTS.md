# RESULTS: Compass v6 (fix the measurement step, then re-score)

- Prereg sha256 `f6752365076150d88540d626b834f2472740bfcf24037f70e941818e7aba3571`; frozen 2026-11-16 07:59:46 EST (America/New_York). Code hash `89d66484…` and v5 dependency hashes matched at run time.
- One locked shot, no post-hoc tuning, no crash fixes. CPU only, nice 19; wall time 6.0 min. Live JARVIS 8099/8107, ngrok, watchdog untouched.

## Real flies (TE PEN1-EB Dark, fly means)
- Train (n=12): gain_slope 0.517, corr_w 0.184, delay 0.163 s
- Held-out (n=7): gain_slope **0.560**, corr_w 0.342, delay 0.092 s; low-pass gain 0.81, corr 0.69

## 1. Kernel fit (train flies only)
| τ_eff (s) | 0 | 0.06 | 0.12 | 0.20 | 0.25 | **0.30** | 0.40 | 0.58 | 0.72 |
|---|---|---|---|---|---|---|---|---|---|
| oracle train gain | 1.00 | 0.88 | 0.69 | 0.53 | 0.47 | **0.42** | 0.35 | 0.27 | 0.23 |
| oracle train delay (s) | 0 | 0 | 0.002 | 0.031 | 0.064 | **0.079** | 0.089 | 0.093 | 0.099 |
Selected τ_eff = **0.30 s** (min joint loss 3.72). No first-order kernel matches both: the τ that matches train gain (≈0.20 s) gives almost no lag (0.03 s vs real 0.16 s), and even τ = 0.72 s only reaches 0.10 s lag.

## 2. Metric sanity (preregistered, held-out)
| check | result | pass |
|---|---|---|
| S1 perfect integrator near data (gs ∈ [0.5,2], within 0.15 of 0.560, corr>0) | gs **0.489**, corr 0.809 (diff 0.071) | **FAIL** (0.011 below window) |
| S2 shuffled-ω integrator fails (8 seeds) | mean gs 0.010, max 0.020, corr −0.01 | PASS |
| S3 stationary bump fails | gs 0.000 | PASS |
| S4 sign-flipped integrator negative | gs −0.489 | PASS |
**Metric validity: INVALID** (S1 missed by 0.011) → by prereg the Stage 1 gate is FAIL; model numbers below are descriptive.

## 3. Models on the same 7 held-out flies (fitted kernel; selection on train)
| model | τ_n / p / s | gain_slope | corr_w | R_mean | low-pass gain | synthetic |
|---|---|---|---|---|---|---|
| data | – | 0.560 | 0.342 | – | 0.808 | – |
| perfect integrator | – | 0.489 | 0.809 | – | 0.917 | – |
| CHEM | 0.05 / +1 / 0.5 | **0.381** | 0.741 | 0.90 | 0.807 | PASS |
| UNIFORM | 0.02 / +1 / – | 0.473 | 0.782 | 0.85 | 0.929 | PASS |
| SWAPPED | 0.02 / −1 / 1.0 | −0.004 | −0.001 | 0.00 | −0.020 | FAIL |
| SCRAMBLED (8 seeds) | 0.02 / +1 / 0.5 | 0.037 (seeds −0.002…0.182) | 0.145 | 0.08 | 0.003 | FAIL |

Paired bootstrap, per-fly |gs − data|, level 1−0.05/3 (positive = CHEM closer):
- vs SWAPPED: +0.377 [0.342, 0.415] → **CHEM better**
- vs SCRAMBLED: +0.336 [0.295, 0.373] → **CHEM better**
- vs UNIFORM: −0.024 [−0.072, 0.051] → tie
- vs perfect integrator (descriptive): −0.019 [−0.083, 0.071] → tie

## Verdict
**Stage 1 FAIL** (metric sanity S1 failed; CHEM 0.381 also below 0.5). CHEM did beat SWAPPED and SCRAMBLED. **Stage 2 (FlyWire v783) not run.**

## What this shows
1. The measurement fix halved the gap: the perfect integrator went 0.315 (v5) → 0.489, and CHEM 0.251 → 0.381. Null checks behave correctly (shuffled ≈ 0, flipped = −0.49), so the metric is measuring real tracking.
2. A single exponential calcium kernel cannot reproduce real bump timing: real flies show more lag at less attenuation than any first-order filter. The next measurement model needs a pure delay + lighter filter (2 parameters), still fit on train only.
3. The gate floor (0.5) sits right under the real flies' own mean (0.56). Even a perfect integrator lands at 0.49, so a [0.5, 2] window is too tight for any data-calibrated metric; a gate relative to the perfect integrator (or to data, e.g. within its bootstrap CI) is fairer next time — decided before running.
4. CHEM and UNIFORM are statistically tied with each other and with the perfect integrator on per-fly error. CHEM's lower gain comes from its slower selected τ_n (0.05 vs 0.02 s), not its chemistry.
5. Delta7→EPG inhibition is still required: SWAPPED and SCRAMBLED have no bump (R ≈ 0–0.08) and don't track at all.

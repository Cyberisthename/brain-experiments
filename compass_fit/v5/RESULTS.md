# RESULTS: Compass v5 (target-specific Delta7 chemistry, mechanistic PEN rotation)

- Prereg sha256 `a6b8654798d61e7b6329c4487eca498d5872ed4c39209282f93013731a4229e7`; frozen: 2026-11-13 10:49:48 EST (America/New_York). Code hashes matched the freeze at run time.
- One locked shot, no post-hoc tuning, no crash fixes needed. CPU only at nice 19; live JARVIS/ngrok/watchdog untouched.
- Wall time 21.0 min.

## Real fly data (TE PEN1-EB Dark, fly means)
- Train: gain_slope 0.5172, corr_w 0.1839 (n=12)
- Held-out: gain_slope 0.5598, corr_w 0.3424 (n=7); low-pass metric gain_slope 0.8085, corr 0.6924

## Oracle (parameter-free perfect integrator, held-out) — descriptive
- Through the same calcium kernel: gain_slope **0.3154**, corr_w 0.6500, delay 0.189 s; low-pass metric gain_slope 0.7775
- Without calcium: gain_slope 1.0000

## Primary (raw ω) — OFFICIAL
| arm | chosen τ_n / p / s | cal_ok | synthetic ω-range | train gain_slope | train corr_w | **held-out gain_slope** | **held-out corr_w** | held-out R_mean | held-out low-pass gain | held-out no-Ca gain (seed 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| CHEM | 0.05 / 1 / 0.5 | True | PASS | 0.2086 | 0.5917 | 0.2508 | 0.6207 | 0.8670 | 0.6752 | 0.7719 |
| UNIFORM | 0.02 / 1 / None | True | PASS | 0.2484 | 0.6354 | 0.3098 | 0.6350 | 0.8108 | 0.7900 | 0.9664 |
| SWAPPED | 0.15 / -1 / 1.0 | False | FAIL | 0.0277 | 0.0132 | 0.0020 | 0.0012 | 0.0000 | 0.0283 | 0.0019 |
| SCRAMBLED | 0.02 / 1 / 0.5 | False | FAIL | 0.0379 | 0.1876 | 0.0210 | 0.1661 | 0.0765 | 0.0065 | -0.0026 |

CHEM synthetic (rate-PVA, no Ca): ω=0.2: gain 0.93, R 0.92; ω=0.5: gain 1.00, R 0.92; ω=1.0: gain 1.00, R 0.92; ω=2.0: gain 0.95, R 0.92; ω=4.0: gain 0.80, R 0.92
CHEM synthetic after GCaMP6f (descriptive): ω=0.2: 0.92; ω=0.5: 1.00; ω=1.0: 1.00; ω=2.0: 0.95; ω=4.0: 0.80

Control comparison (per-fly |gain_slope − data|, paired bootstrap, level 1−0.05/3; positive = CHEM closer to data):
- vs UNIFORM: mean diff -0.0489, CI [-0.0676, -0.0351] → CHEM better: **False**
- vs SWAPPED: mean diff 0.2488, CI [0.1872, 0.3027] → CHEM better: **True**
- vs SCRAMBLED: mean diff 0.2298, CI [0.1784, 0.2783] → CHEM better: **True**

**Gate (primary): FAIL** (need CHEM held-out gain_slope in [0.5, 2], corr_w > 0, synthetic pass).

## Secondary preregistered ω-noise variant (input ω Gaussian-denoised σ=0.184 s)
| arm | chosen τ_n / p / s | cal_ok | synthetic ω-range | train gain_slope | train corr_w | **held-out gain_slope** | **held-out corr_w** | held-out R_mean | held-out low-pass gain | held-out no-Ca gain (seed 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| CHEM | 0.05 / 1 / 0.5 | True | PASS | 0.1907 | 0.5526 | 0.2456 | 0.5903 | 0.8650 | 0.7171 | 0.4726 |
| UNIFORM | 0.02 / 1 / None | True | PASS | 0.2018 | 0.5648 | 0.2728 | 0.5919 | 0.8157 | 0.7716 | 0.5100 |
| SWAPPED | 0.05 / 1 / 1.0 | False | FAIL | 0.0221 | 0.0102 | -0.0067 | 0.0019 | 0.0000 | 0.0029 | -0.0069 |
| SCRAMBLED | 0.05 / 1 / 0.5 | False | FAIL | 0.0436 | 0.1758 | 0.0259 | 0.1384 | 0.0860 | 0.0247 | 0.0002 |

CHEM synthetic (rate-PVA, no Ca): ω=0.2: gain 0.93, R 0.92; ω=0.5: gain 1.00, R 0.92; ω=1.0: gain 1.00, R 0.92; ω=2.0: gain 0.95, R 0.92; ω=4.0: gain 0.80, R 0.92
CHEM synthetic after GCaMP6f (descriptive): ω=0.2: 0.92; ω=0.5: 1.00; ω=1.0: 1.00; ω=2.0: 0.95; ω=4.0: 0.80

Control comparison (per-fly |gain_slope − data|, paired bootstrap, level 1−0.05/3; positive = CHEM closer to data):
- vs UNIFORM: mean diff -0.0243, CI [-0.0382, -0.0124] → CHEM better: **False**
- vs SWAPPED: mean diff 0.2523, CI [0.1811, 0.3072] → CHEM better: **True**
- vs SCRAMBLED: mean diff 0.2197, CI [0.1554, 0.2824] → CHEM better: **True**

**Gate (secondary_smooth_in): FAIL** (need CHEM held-out gain_slope in [0.5, 2], corr_w > 0, synthetic pass).

## Verdict

**FAIL (Stage 1). Stage 2 was not run.** CHEM held-out gain_slope 0.2508 (need ≥ 0.5), corr_w +0.6207. H1 is not supported.

## What this shows (interpretation locked in PREREG §4)

1. **The scoring path is the bottleneck, not Delta7.** A parameter-free *perfect* integrator pushed through the same calcium kernel scores held-out gain_slope **0.3154** — below the 0.5 gate. v4 (0.3211) was already at that ceiling. So no circuit that integrates at gain ≈ 1 can pass this gate as currently scored, whatever its chemistry.
2. **With both signals low-passed (σ 0.46 s, descriptive), everything lines up:** data 0.81, oracle 0.78, UNIFORM 0.79, CHEM 0.68. The real fluorescence bump has fast frame-to-frame motion that correlates with walking more than a 0.58 s first-order calcium filter allows (real raw delay 0.09 s vs oracle 0.19 s). Likely culprits: the model calcium kernel is too slow/too simple for PVA phase, or real bump jitter/lead. Next test should target the kernel, not the wiring.
3. **Target-specific Delta7 signs did not help tracking.** CHEM was significantly *further* from the per-fly data gains than the old UNIFORM prior (diff −0.049, CI [−0.068, −0.035]). Caveat: train selection picked different τ_n (CHEM 0.05 s, UNIFORM 0.02 s), and CHEM's no-Ca held-out gain was 0.77 vs UNIFORM 0.97, so this is mostly a speed/pinning difference, not proof the chemistry is wrong. In this model, Delta7→PEN sign barely matters; Delta7→EPG must be inhibitory.
4. **Sign controls:** SWAPPED and SCRAMBLED destroy the bump (R ≈ 0; any excitatory Delta7→EPG removes ring inhibition) and are far worse than CHEM (CIs well above 0). That confirms Delta7→EPG inhibition is required for a compass at all — a structural result, already visible on synthetics before the freeze (disclosed in PREREG).
5. **ω-noise:** denoising the input ω (σ 0.184 s) did not help (CHEM 0.2456 vs 0.2508). Ball-ω noise is not the cause.
6. τ_n in the physiological 20–150 ms range works fine on synthetics (gain 0.80–1.00 over 0.2–4 rad/s); v4's 0.6 s pick was not needed.

# RESULTS: Compass v4 (ωΔt rotator + cleanup)

Official one-shot run after freezing `v4/PREREG.md`.
- Freeze: `sha256 16a9ebc47d0744fe9e50ed408c1217f6cc3ec1d16355471a41c1113744ef84f8`
- `sha256 16a9ebc47d0744fe9e50ed408c1217f6cc3ec1d16355471a41c1113744ef84f8
frozen: 2026-11-13 08:17:17 EST`
- Exploratory STUDY.md / v3-undertrack numbers were not official and were not used as held-out scores.
- All numbers below follow the frozen plan. No post-hoc retune.
- Honesty: the imposed ωΔt rotation partly hard-codes integration. Stage 2, if run, does not take credit for tracking.

## Stage 1 — rotator ring (official gate = held-out Dark EB + synthetic ω range)
- Selected (train only): τ_n=0.6 s, j_scale=0.5, p=1
- Train Dark EB fly-mean: gain_slope=0.2639, corr_w=0.6651, n_flies=12
- Synthetic constant-ω (no Ca, rate-PVA, burn-in 3 s):
  - ω=0.2 rad/s: gain_slope=0.9503, R_mean=0.7001, PASS
  - ω=0.5 rad/s: gain_slope=0.9731, R_mean=0.7174, PASS
  - ω=1.0 rad/s: gain_slope=0.9859, R_mean=0.7312, PASS
  - ω=2.0 rad/s: gain_slope=0.9989, R_mean=0.7396, PASS
  - ω=4.0 rad/s: gain_slope=1.0027, R_mean=0.7056, PASS
- Synthetic ω-range check (all of 0.2–4 rad/s): PASS
- Descriptive GCaMP6f synthetic (not a gate):
  - ω=0.2 rad/s: gain_slope=0.9511, R_mean=0.6963
  - ω=0.5 rad/s: gain_slope=0.9717, R_mean=0.6911
  - ω=1.0 rad/s: gain_slope=0.9852, R_mean=0.6363
  - ω=2.0 rad/s: gain_slope=0.9988, R_mean=0.4858
  - ω=4.0 rad/s: gain_slope=1.0028, R_mean=0.2817
- Held-out Dark EB fly-mean: gain_slope=0.3211, corr_w=0.6543, n_flies=7
- Descriptive held-out: ratio-gain=0.4093, rms_w=1.5500, delay_s=0.1859, R_mean=0.6574, drift_dark=0.2469
- Official Stage 1 gate: **FAIL** (need gain_slope in [0.5, 2] and corr_w > 0 on held-out; synthetic ω-range must also pass).
- Descriptive Stage 1 noise probe (σ=0.25): ω=0 R=0.6772, rms_w=1.1914; ω=1 R=0.7416, rms_w=1.3307

## Verdict
**MODEL BUG.** Stage 1 failed the locked held-out gate and/or the synthetic ω-range check. Stage 2 was not run. This is not a connectome / wiring result.


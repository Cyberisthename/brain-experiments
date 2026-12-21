# RESULTS: Compass v3 (EB-only)

Official one-shot run after freezing `v3/PREREG.md`.
- Freeze: `sha256 a2ac54c71e8029b22da4c5fd9ab58135f826380cf3aa0baf94e607b65cc10750`
- `sha256 a2ac54c71e8029b22da4c5fd9ab58135f826380cf3aa0baf94e607b65cc10750
frozen: 2026-11-13 07:55:14 EST`
- Exploratory STUDY.md numbers were not official and were not used as held-out scores.
- All numbers below follow the frozen plan. No post-hoc retune.

## Stage 1 — hand-built ring (official gate = held-out Dark EB)
- Selected (train only): ψ=15.0°, τ_n=0.05 s, g_ω=8.0, p=1
- Train Dark EB fly-mean: gain_slope=0.1578, corr_w=0.5633, n_flies=12
- Synthetic ω=+1 (selected params, no Ca): gain_slope=1.0250, R_mean=0.4481, passed=True
- Held-out Dark EB fly-mean: gain_slope=0.1512, corr_w=0.5367, n_flies=7
- Descriptive held-out: ratio-gain=0.2370, rms_w=1.7707, delay_s=0.1964
- Official Stage 1 gate: **FAIL** (need gain_slope in [0.5, 2] and corr_w > 0 on held-out; synthetic must also pass).

## Verdict
**MODEL BUG.** Stage 1 failed the locked held-out gate. Stage 2 was not run. This is not a connectome / wiring result.

# Diagnosis of v1 frozen bump (prereg sha256 692892d8…)

Read-only inspection of the P-EN shift pathway. No parameters were refit
and no official v1 files were changed. Logs: `diagnosis.log`, `diagnosis_sim.log`.

## What failed

Held-out male bump gain was ~0.008 vs data ~1–5. All five arms tied at
E(RMS_ω) ≈ 3.32. The train grid already showed the smoking gun: raising
`g_ω` from 0.5 to 4.0 left train RMS_ω stuck near 1.8–2.2, i.e. the
angular-velocity input did not move the bump.

## Pathway findings

1. **Omega does reach EPG, but as a nearly uniform current.**
   Left/right PEN masks are complete (21/21). PEN signs are excitatory
   (mean expected sign +0.79 to +0.84, ACh); Delta7 is inhibitory. A unit
   left-PEN drive at official `g_ω=1`, `τ_n=0.15` produces a one-step
   current into EPG with mean 0.10 and std 0.03. 95% of that current is
   DC (uniform/rms = 0.956). The first Fourier mode of the left-PEN and
   right-PEN currents points at almost the same angle (−140° vs −142°),
   so L vs R does not push the bump in opposite directions.

2. **Anatomy, as seen through Laplacian φ, does not implement a ±1
   glomerulus offset.** Circ-mean PEN→EPG `Δφ` is −7° (left) and +2°
   (right), not ±45° (one EB column) or ±22.5°. EPG→PEN→EPG cosine-mode
   loop gain is only 0.21, with L and R phase shifts of +7.7° and +7.3°.
   Part of this is a bookkeeping artifact: φ comes from an *undirected*
   Laplacian, which plants each PEN at the center of its partners. The
   residual L/R difference is still far too small and not opposite.

3. **Spectral-radius scaling shrinks PEN→EPG weights ~660×**
   (`RHO/r_raw = 0.001515`). Raw PEN→EPG row-sum ≈ 395; after scaling
   ≈ 0.60. Recurrence cannot shape a traveling bump at this gain.

4. **No bump is sustained in darkness.** The official simulator starts
   at `x=0` with no cue. A hand-initialized cosine bump collapses to the
   same fixed pattern as zero-init within a few seconds (R mid/end
   identical, 0.623/0.625). On a 35 s Dark trial, official zero-init
   gain = 0.007, total phase travel 18° vs the fly's 1244°. Initializing
   a bump raises gain only to 0.16 (collapse transient). Raising `g_ω`
   to 50 saturates PEN (`|h|` up to 305, 44% of PEN frames with `|h|>2`)
   while EPG stays unsaturated (`|h|` max 1.06) and the bump still does
   not track. Gating ω onto all left or right PENs uniformly cannot
   help once those units saturate.

5. **Time constants and the GCaMP kernel are not the cause.**
   `α = 1−exp(−Δt/τ_n)` is 0.46 at the chosen `τ_n=0.15`, dt=0.092 s.
   A synthetic bump moving at 1 rad/s keeps gain 0.995 after the
   GCaMP6f kernel (`τ_Ca=0.577` s); the kernel adds ~0.48 s of lag,
   not a 100-fold gain collapse.

## Implication

v1 tested “does connectome wiring implement the P-EN shift?” and
answered with a frozen bump in every arm, so the wiring contrast was
uninterpretable. A working test needs (i) an initial bump, (ii) a
hand-built left/right P-EN→EPG one-column offset whose gain is fit on
train, and (iii) a hand-built ring attractor used as a sanity gate.

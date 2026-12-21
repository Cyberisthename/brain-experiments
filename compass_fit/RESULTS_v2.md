# RESULTS_v2: Compass bump update (hand-built P-EN→EPG one-column offset)

One-shot run after freezing `PREREG_AMENDMENT_v2.md`. v1 RESULTS.md was not changed.
- Freeze: `sha256 d0f00407d0dd6ee5e7126c51bcf09896c7f922fb5339304cb841c6df794922ce
frozen: 2026-11-12 14:23:40 EST`.
- Wall time: 718.1 s. No parameters were changed after looking at test numbers.

## Sanity gate (hand-built ring attractor)
- Synthetic const ω=+1 gain=1.2164, R_mean=0.5327, passed=True
- TE train Dark fly-mean gain=0.2892 (required [0.5, 2]), n_flies=21, passed=False
- TE train companions: RMS_ω=1.4975, drift_dark=0.2184, delay=0.1739, tau_amp=1.5238
- TE test Dark fly-mean gain=0.3177 (descriptive, not the gate)
- Gate passed: False

**Verdict, in plain language:** MODEL BUG, not a wiring result: the hand-built ring attractor failed the locked sanity gate (gain 0.5–2 on train Dark and/or the synthetic check). Arm rankings below are reported but cannot support a connectome claim.

## Data (held-out TE Dark fly means)
 region    fly     rms_w    corr_w     gain  delay_s  tau_amp  drift_dark  align_R
PEN1-EB  Fly 1  2.870800  0.447847 1.177667 0.091673 2.012875    1.796990 0.700546
PEN1-EB Fly 16  9.231815  0.085726 4.134792 0.311441 1.979470    6.071285 0.616141
PEN1-EB Fly 17  5.423083  0.157239 2.223964 0.109864 2.393153    5.127587 0.275886
PEN1-EB Fly 18  1.506824  0.577652 1.045675 0.000000 3.304857    0.936562 0.861861
PEN1-EB Fly 19  3.794575  0.358418 1.779335 0.036624 2.805633    2.342538 0.842334
PEN1-EB  Fly 2  2.869850  0.445833 0.931994 0.018335 2.934947    2.024795 0.112332
PEN1-EB  Fly 3  3.344449  0.324142 0.979751 0.073342 2.230984    1.996966 0.815950
PEN1-PB Fly 10  8.402276 -0.076482 3.188710 0.732892 1.115954    6.457231 0.399656
PEN1-PB Fly 11  4.927123 -0.399926 1.714825 0.632978 1.835232    3.292710 0.306777
PEN1-PB Fly 12  4.915640 -0.247197 2.699241 0.599660 0.725316    3.841718 0.243908
PEN1-PB Fly 14  4.588160 -0.617899 1.625206 0.832812 1.849340    1.855532 0.368161
PEN1-PB  Fly 9 11.121369  0.172059 5.283569 0.366479 1.019542    9.326361 0.133463

## 000289 data τ_amp
subject split  tau_amp  censored  pb_resultant
      1 train 2.830396     False      0.854101
      2 train 4.436137     False      0.982513
      3 train 5.000000      True      0.975031
      5  test 1.315901     False      0.622111
      6  test 5.000000      True      0.985745

## Chosen train parameters (seed 0)
- male/REAL_SIGNED: τ_n=0.15 s, g_ω=2.0, p=1, train L=4.676383791116822
- male/REAL_UNSIGNED: τ_n=0.15 s, g_ω=8.0, p=1, train L=4.747878323678591
- male/DEG: τ_n=0.6 s, g_ω=1.0, p=1, train L=5.203273436116248
- male/ER: τ_n=0.6 s, g_ω=8.0, p=-1, train L=4.985913265522856
- male/RANDSIGN: τ_n=0.3 s, g_ω=4.0, p=1, train L=4.767038850209062
- female/REAL_SIGNED: τ_n=0.6 s, g_ω=6.0, p=1, train L=5.499935553504828
- female/REAL_UNSIGNED: τ_n=0.6 s, g_ω=8.0, p=1, train L=5.918740862058324
- female/DEG: τ_n=0.05 s, g_ω=8.0, p=-1, train L=5.5449044770436196
- female/ER: τ_n=0.3 s, g_ω=4.0, p=1, train L=5.396351011259134
- female/RANDSIGN: τ_n=0.6 s, g_ω=8.0, p=1, train L=5.078692715552691

## Primary endpoint (male, seed-mean |RMS_ω,model − RMS_ω,data| on held-out flies)
- REAL_SIGNED: E = 3.3091876025927838
- REAL_UNSIGNED: E = 3.3084856093826125
- DEG: E = 3.3308963499037056
- ER: E = 3.3306145526756996
- RANDSIGN: E = 3.2920568206815712
- E(REAL_UNSIGNED) − E(REAL_SIGNED): -0.0007 (95% CI -0.0038 to 0.0027, n=12)
- E(DEG) − E(REAL_SIGNED): 0.0217 (95% CI 0.0014 to 0.0499, n=12)
- E(ER) − E(REAL_SIGNED): 0.0214 (95% CI 0.0017 to 0.0492, n=12)
- E(RANDSIGN) − E(REAL_SIGNED): -0.0171 (95% CI -0.0320 to -0.0022, n=12)
- Official win: False (gate=False, primary all-control CI test and not 10× off; frozenish/off-by-10×=True)
- Data test-mean RMS_ω=5.2496637510923945, model REAL signed mean RMS_ω=1.9404761484996105

## Secondary (male E)
### delay_s
- REAL_SIGNED: E = 0.28406529270833597
- REAL_UNSIGNED: E = 0.2703098520833345
- DEG: E = 0.2726581979166675
- ER: E = 0.34188459270833355
- RANDSIGN: E = 0.2931091343750008
### tau_amp
- REAL_SIGNED: E = 0.6312768924370759
- REAL_UNSIGNED: E = 0.6070518213030865
- DEG: E = 0.6620373551396125
- ER: E = 0.6554687479504978
- RANDSIGN: E = 0.5565321752509594

## Model held-out fly means (male, seed-mean over seeds 0–7, official g_ω)
                  rms_w    corr_w      gain   delay_s   tau_amp  drift_dark
arm                                                                        
DEG            1.918767  0.072273  0.016499  0.358722  2.367292    0.014882
ER             1.919049 -0.007876  0.003833  0.502210  2.188163    0.005839
RANDSIGN       1.957607  0.020268  0.054995  0.468009  1.775434    0.050964
REAL_SIGNED    1.940476  0.097427  0.033320  0.262558  1.863775    0.022394
REAL_UNSIGNED  1.941178  0.014605  0.013327  0.484077  1.677060    0.011135

## Files
See `out_v2/` in this folder: `summary.json`, `train_grid.csv`, `test_fly_metrics.csv`, `te_data_fly_metrics.csv`, `ring_metrics.csv`, `run.log`.

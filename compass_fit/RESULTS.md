# RESULTS: Compass bump update in darkness (P-EN ω drive + NT-probability signs)

One-shot run after freezing `PREREG.md`.
- Freeze: `sha256 692892d81f4222730a3af96b0a8cf722fb1f6fe6f5a7abe786ffe87e6aa0d761
frozen: 2026-11-12 13:37:07 EST`.
- Wall time: 532.1 s. No parameters were changed after looking at test numbers.

**Verdict, in plain language:** We cannot claim that probability-weighted REAL wiring plus P-EN ω input fixes the frozen-bump problem on the official held-out test. See the primary endpoint and the caveats in the prereg (§6).

## Data (held-out TE Dark fly means)
 region    fly     rms_w    corr_w     gain  delay_s  tau_amp  align_R
PEN1-EB  Fly 1  2.870800  0.447847 1.177667 0.091673 2.012875 0.700546
PEN1-EB Fly 16  9.231815  0.085726 4.134792 0.311441 1.979470 0.616141
PEN1-EB Fly 17  5.423083  0.157239 2.223964 0.109864 2.393153 0.275886
PEN1-EB Fly 18  1.506824  0.577652 1.045675 0.000000 3.304857 0.861861
PEN1-EB Fly 19  3.794575  0.358418 1.779335 0.036624 2.805633 0.842334
PEN1-EB  Fly 2  2.869850  0.445833 0.931994 0.018335 2.934947 0.112332
PEN1-EB  Fly 3  3.344449  0.324142 0.979751 0.073342 2.230984 0.815950
PEN1-PB Fly 10  8.402276 -0.076482 3.188710 0.732892 1.115954 0.399656
PEN1-PB Fly 11  4.927123 -0.399926 1.714825 0.632978 1.835232 0.306777
PEN1-PB Fly 12  4.915640 -0.247197 2.699241 0.599660 0.725316 0.243908
PEN1-PB Fly 14  4.588160 -0.617899 1.625206 0.832812 1.849340 0.368161
PEN1-PB  Fly 9 11.121369  0.172059 5.283569 0.366479 1.019542 0.133463

## 000289 data τ_amp
subject split  tau_amp  censored  pb_resultant
      1 train 2.830396     False      0.854101
      2 train 4.436137     False      0.982513
      3 train 5.000000      True      0.975031
      5  test 1.315901     False      0.622111
      6  test 5.000000      True      0.985745

## Chosen train parameters (seed 0)
- male/REAL_SIGNED: τ_n=0.15 s, g_ω=1.0, p=1, train L=4.791996774230022
- male/REAL_UNSIGNED: τ_n=0.15 s, g_ω=1.0, p=1, train L=4.51782290908176
- male/DEG: τ_n=0.05 s, g_ω=0.5, p=1, train L=5.934468293657655
- male/ER: τ_n=0.3 s, g_ω=4.0, p=1, train L=5.144055314283055
- male/RANDSIGN: τ_n=0.3 s, g_ω=4.0, p=1, train L=4.61211451639021
- female/REAL_SIGNED: τ_n=0.6 s, g_ω=4.0, p=-1, train L=6.0760500234337025
- female/REAL_UNSIGNED: τ_n=0.6 s, g_ω=4.0, p=1, train L=5.93342132822107
- female/DEG: τ_n=0.6 s, g_ω=4.0, p=1, train L=6.539877592385959
- female/ER: τ_n=0.3 s, g_ω=2.0, p=-1, train L=5.323880444399094
- female/RANDSIGN: τ_n=0.3 s, g_ω=2.0, p=-1, train L=4.852735331651928

## Primary endpoint (male, seed-mean |RMS_ω,model − RMS_ω,data| on held-out flies)
- REAL_SIGNED: E = 3.325461846583669
- REAL_UNSIGNED: E = 3.3233448062276927
- DEG: E = 3.3272072077473
- ER: E = 3.3287841549615984
- RANDSIGN: E = 3.322926155918013
- E(REAL_UNSIGNED) − E(REAL_SIGNED): -0.0021 (95% CI -0.0043 to -0.0003, n=12)
- E(DEG) − E(REAL_SIGNED): 0.0017 (95% CI -0.0042 to 0.0104, n=12)
- E(ER) − E(REAL_SIGNED): 0.0033 (95% CI -0.0023 to 0.0119, n=12)
- E(RANDSIGN) − E(REAL_SIGNED): -0.0025 (95% CI -0.0100 to 0.0057, n=12)
- Official win: False (primary all-control CI test and not 10× off; frozenish/off-by-10×=False)
- Data test-mean RMS_ω=5.2496637510923945, model REAL signed mean RMS_ω=1.924201904508725

## Secondary (male E)
### delay_s
- REAL_SIGNED: E = 0.2688373468750006
- REAL_UNSIGNED: E = 0.25940432916666784
- DEG: E = 0.26056755729166775
- ER: E = 0.39588887395833333
- RANDSIGN: E = 0.35231882500000006
### tau_amp
- REAL_SIGNED: E = 0.6360536279132614
- REAL_UNSIGNED: E = 0.5806183462086241
- DEG: E = 0.7052700947623015
- ER: E = 0.6830636456423683
- RANDSIGN: E = 0.8017411519588538

## Model held-out fly means (male, seed-mean over seeds 0–7, official g_ω)
                  rms_w    corr_w      gain   delay_s   tau_amp
arm                                                            
DEG            1.922457 -0.007012  0.033082  0.367453  1.475615
ER             1.920880 -0.134000  0.005208  0.690160  2.149031
RANDSIGN       1.926738 -0.039884  0.031105  0.607030  2.186357
REAL_SIGNED    1.924202  0.059345  0.008151  0.332695  2.143921
REAL_UNSIGNED  1.926319  0.074411  0.007533  0.336440  1.727718

## Files
See `out/` in this folder: `summary.json`, `train_grid.csv`, `test_fly_metrics.csv`, `te_data_fly_metrics.csv`, `run.log`.

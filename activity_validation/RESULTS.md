# RESULTS: EPG bump persistence, fly CX reservoir vs Basnak et al. (DANDI:000289)

One-shot run after freezing `PREREG.md`.
- Freeze: sha256 `c2a719190748f17aa3ea7d2c013604cbdb136c5595a6a42af6bbd03bea5ab24b`, 2026-11-12 09:12:43 EST (`PREREG.freeze`).
- Current `PREREG.md` still matches that hash.
- Analysis wall time: 406 s. No parameters were changed after looking at model-vs-data numbers.

**Verdict, in plain language:** We cannot say that the real fly wiring’s “echo” is closer to the real EPG recordings than shuffled or random wiring. The pre-registered primary number — how long the bump’s *direction* keeps a memory after the visual cue is turned off — hit a 5-second ceiling in almost every fly and in every model (real, shuffled, and random). On that official test, all three wirings are tied. Other, secondary numbers also do not support a win for the real wiring: the model bump barely drifts and its amplitude dies in under a second, while the data bump jitters a lot and its amplitude lasts several seconds (including the calcium dye’s own slow glow). The data bump also did not lock tightly to the recorded cue under the pre-registered lag test, so this is not a clean “heading memory” comparison. Calcium fluorescence is a filtered proxy for spikes; the time mapping was not fitted to these sessions and is too crude for a claim in absolute seconds.

## 1. Data used

DANDI:000289 v0.240801.1040, OpenAccess, CC BY 4.0
(Basnak, Melanie Ailin; Wilson, Rachel, 2024; https://doi.org/10.48324/dandi.000289/0.240801.1040).
All flies female, genotype 60D05/GCaMP7f, EPG imaging in the protocerebral bridge, ΔF/F along the PB midline, 0.1 s median frame interval. License and access were checked against the DANDI API (not just the review PDF).

DANDI:000727 (Brezovec et al. 2024) is also CC BY 4.0 / OpenAccess; it was not used, because 000289 already had an explicit zero-contrast (cue-off) protocol.

Raw two-photon movies were **not** downloaded. Only processed traces, timestamps, cue angle, trial tables, and ROI masks were streamed with `remfile` (~3 MB of derived `.npz` per session). Archive file sizes below are the full NWB objects on DANDI, mostly movie data we never pulled.

Locked contrast-variation sessions (five lowest complete subject IDs, ~1200 s each):

| subject | session path | archive size | frames | ROIs | cue_contrast trial order (1=zero, 2=low, 3=high) | local traces |
|--------:|--------------|-------------:|-------:|-----:|---------------------------------------------------|--------------|
| 1 | `sub-1/sub-1_ses-20201019T000000_behavior+ophys.nwb` | 8.675 GB | 11020 | 37 | 2,1,3,1,2,3 | `data/sub-1__...npz` (3.1 MB) |
| 2 | `sub-2/sub-2_ses-20201020T000000_behavior+ophys.nwb` | 8.675 GB | 11020 | 38 | 3,1,2,1,2 (five trials only) | 3.2 MB |
| 3 | `sub-3/sub-3_ses-20201020T000000_behavior+ophys.nwb` | 8.676 GB | 11020 | 39 | 1,2,1,3,2,3 | 3.3 MB |
| 5 | `sub-5/sub-5_ses-20201110T000000_behavior+ophys.nwb` | 8.676 GB | 11020 | 42 | 3,1,2,1,2,3 | 3.5 MB |
| 6 | `sub-6/sub-6_ses-20201111T000000_behavior+ophys.nwb` | 8.676 GB | 11020 | 43 | 2,1,3,1,2,3 | 3.6 MB |

Subject 4 was skipped before any metrics, because it had only 9446 frames (completeness rule in the prereg). Subject 2 was kept; it simply has one fewer trial in the NWB table. No session was dropped for quality (all halves had ≥18 ROIs, no NaNs). Left/right PB alignment concentrations were 0.84, 0.98, 0.97, 0.62, 0.98 — the two sides usually agreed, which is evidence that a bump-like pattern is present.

## 2. Data persistence numbers (zero contrast = cue off)

Time constants are the first lag where the autocorrelation falls to 1/e, capped at 5.0 s (50 frames) as pre-registered. Censored means it never crossed 1/e by 5 s.

| fly | τ_phase (s) | frames | censored? | τ_amp (s) | censored? | drift (rad/s) | high-contrast lag (s) | lag peak corr (pre-registered, no offset) |
|----:|------------:|-------:|:----------|----------:|:----------|--------------:|----------------------:|------------------------------------------:|
| 1 | 5.00 | 50 | yes | 2.79 | no | 3.42 | −1.4 | −0.052 |
| 2 | 5.00 | 50 | yes | 4.44 | no | 2.84 | 0.2 | −0.370 |
| 3 | 5.00 | 50 | yes | 5.00 | yes | 3.14 | 0.2 | −0.322 |
| 5 | 3.81 | 38.1 | no | 1.32 | no | 6.11 | 2.0 | 0.008 |
| 6 | 5.00 | 50 | yes | 5.00 | yes | 1.38 | 0.2 | −0.052 |

- Session-mean zero-contrast **τ_phase**: **4.76 s**. Session bootstrap (1000): 4.29–5.00 s.
- Session-mean zero-contrast **τ_amp**: **3.71 s**.
- Session-mean zero-contrast **drift**: **3.38 rad/s** (this is large; much of it is frame-to-frame jitter around a slower heading, not a smooth compass drift).
- Session-mean high-contrast lag correlation: **−0.16**, which is below the pre-registered “decoder is tracking the cue” check of 0.3. See §5.

High-contrast τ_phase was also censored at 5 s in all five flies. That is not surprising if heading itself changes slowly: phase autocorrelation then stays high whether or not the circuit is “remembering.”

## 3. Model numbers (female FlyWire CX and male MaleCNS CX)

Female: N=2875 neurons, 300234 edges, 51 EPG+EPGt units, all kept in the compass spectral embedding.
Male: N=2950, 439492 edges, 50 EPG+EPGt units, all kept.
Controls: DEG and ER, 8 seeds, existing `LEAK=0.5`, `RHO=0.95`. One model step = 0.1 s, then a causal calcium filter with τ_Ca = 0.750 s (jGCaMP7f 10-AP half-decay 520 ms / ln 2; Dana et al. 2019 Supp. Table 1).

Seed-mean values, then average across the five sessions:

| net | wiring | zero τ_phase (s) | fraction censored | zero τ_amp (s) | zero drift (rad/s) | high-contrast lag (s) | high-contrast lag corr |
|-----|--------|-----------------:|------------------:|---------------:|-------------------:|----------------------:|-----------------------:|
| female | REAL | 5.00 | 1.00 | 0.60 | 0.013 | 0.56 | 0.83 |
| female | DEG | 5.00 | 1.00 | 1.19 | 0.005 | 0.59 | 0.77 |
| female | ER | 5.00 | 1.00 | 1.21 | 0.006 | 0.58 | 0.80 |
| male | REAL | 5.00 | 1.00 | 0.61 | 0.033 | 0.62 | 0.88 |
| male | DEG | 5.00 | 1.00 | 0.77 | 0.009 | 0.59 | 0.85 |
| male | ER | 5.00 | 1.00 | 1.37 | 0.010 | 0.59 | 0.87 |

The models *do* follow their own cue while it is on (lag correlations 0.77–0.88, bump trailing by about half a second, consistent with the 0.75 s calcium filter). When the cue is removed they almost freeze in place (drift two orders of magnitude below the data) and their bump *amplitude* decays in ~0.6–1.4 s, faster than the data.

## 4. Primary question (pre-registered)

Endpoint: session-level zero-contrast τ_phase. Closeness `E = mean_s |τ_model,s − τ_data,s|`.

For every wiring of both sexes, seed-mean τ_phase is 5.00 s in every session, so
`E_REAL = E_DEG = E_ER = 0.238 s`
(the only mismatch is fly 5’s 3.81 s vs the 5 s ceiling). Bootstrap CIs on `E_DEG − E_REAL` and `E_ER − E_REAL` are identically 0.

**No: REAL wiring is not closer than DEG or ER on the primary endpoint. It is a complete tie, caused by metric saturation.**

This is one of the pre-registered “too arbitrary / do not conclude” cases: the official clock cannot tell the wirings apart, and the §7 cue-locking check in the data fails.

## 5. Secondary endpoints (same error recipe; not used to change the verdict)

- **Zero-contrast τ_amp.** Data mean 3.71 s. Female E: REAL 3.11, DEG 2.54, ER 2.50. Male E: REAL 3.10, DEG 2.94, ER 2.42. DEG and ER are *closer* to the data than REAL, only because REAL’s amplitude dies even faster. Absolute values still differ by a factor of two or more from the data. This does not rescue REAL.
- **Zero-contrast drift.** Data mean 3.38 rad/s vs model 0.005–0.033 rad/s. The numerical “REAL is closer” flag is a tiny difference between numbers that are all wrong by about 100×. Not a real win.
- **High-contrast lag.** Models cluster around +0.5–0.6 s. Data lags under the pre-registered formula (no circular offset allowed) are unreliable because the correlation itself is weak or negative. Female E slightly favors REAL; male E does not. We do not treat this as evidence.

**About the weak data–cue correlation (descriptive, not a new confirmatory test).** The pre-registered lag score does not allow a constant phase offset, and this experiment is explicitly about cue remapping, so offsets can change from trial to trial. Even so, a within-trial offset-invariant resultant length (computed only to understand the failed check; not used for the verdict) was only modest, about 0.06–0.49 depending on the trial. The two PB halves usually agree with each other, but they do not faithfully track the stored `SpatialSeries` cue under our decoder. That is a serious limit on interpreting “echo versus cue memory” in this particular comparison.

## 6. Why we are not claiming a discovery, or even a clear mismatch of “memory”

1. The primary τ_phase cap of 5 s was too short: phase autocorrelations in the data plateau around ~0.65–0.70, so the 1/e time is often longer than we allowed, in both cue-off *and* cue-on periods.
2. The model’s leak, 0.1 s step, and 0.75 s calcium filter were frozen a priori and were not fitted to these sessions. They produce a bump that holds *direction* almost forever after cue-off and loses *amplitude* too fast. That may be a bad observation model, a bad input gain, or a real difference in the reservoir. This run cannot separate those.
3. Calcium is not spikes. GCaMP7f’s own decay is already on the order of half a second to a second. Some of the data “persistence” is the dye.
4. All recordings are female; the male connectome comparison is about wiring motifs only.
5. We did not retune anything after seeing these numbers. A longer ACF window, a per-trial cue offset, or a fitted timescale might be worth a *new*, separately preregistered experiment. They are not results of this one.

## 7. File paths

| path | what |
|------|------|
| `/workspace/flybrain/activity_validation/PREREG.md` | locked plan |
| `/workspace/flybrain/activity_validation/PREREG.freeze` | sha256 + 2026-11-12 09:12:43 EST |
| `/workspace/flybrain/activity_validation/PREREG.frozen.md` | bit-for-bit copy of the frozen text |
| `/workspace/flybrain/activity_validation/scripts/extract_sessions.py` | remfile trace extraction |
| `/workspace/flybrain/activity_validation/scripts/run_analysis.py` | one-shot analysis |
| `/workspace/flybrain/activity_validation/data/` | five session `.npz` + `sessions_meta.json` |
| `/workspace/flybrain/activity_validation/dandi000289_manifest.json` | 221-asset compact manifest |
| `/workspace/flybrain/activity_validation/connectome_snapshots/` | read-only copy of male CX graph (did not write to `malecns/`) |
| `/workspace/flybrain/activity_validation/out/data_metrics.csv` | per-session data metrics |
| `/workspace/flybrain/activity_validation/out/model_metrics.csv` | per sex / wiring / seed / session |
| `/workspace/flybrain/activity_validation/out/summary.json` | primary/secondary CIs |
| `/workspace/flybrain/activity_validation/out/net_info.json` | connectome sizes, embedding info |
| `/workspace/flybrain/activity_validation/out/data_quality.json` | ROI splits and alignment |
| `/workspace/flybrain/activity_validation/out/run.log` | full run log |
| `/workspace/flybrain/activity_validation/RESULTS.md` | this file |

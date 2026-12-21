# COMBINED-1 — whole-fly-brain chemistry interaction

**Plan only.** Written 18 November 2026 (America/New_York). This is not a preregistration, not a freeze, and not a result. Nothing here was fit or run. Do not treat any number below as a locked gate.

Do **not** touch `/workspace/flybrain/compass_fit/noorman1` (another process is running it). Do not read its outputs to choose arms, splits, or hyperparameters. Do not rewrite frozen CHEMFLY / v8 / state1 / state2 code; wrap it. Live JARVIS and ngrok stay untouched.

---

## 0. Why this plan exists

Every locked CX-only chemistry test so far has failed the thing we actually care about:

- Compass v8 (`compass_fit/v8/RESULTS.md`): metric valid, but CHEMFLY beat SCRAMBLED_RECEPTORS and lost to, or tied, OLD_LABELS and PARAM_NUISANCE. Only the mAChR-B brake had a large knockout effect. DA, octopamine, and glia acted as near-static gains on short Turner-Evans dark trials. Visual drive did nothing (CHEMFLY = NO_VISUAL).
- CHEMFLY-STATE-1 and STATE-2 (`compass_fit/state1/RESULTS.md`, `state2/RESULTS.md`): 20-minute Basnak cue-reliability sessions, already a place modulators should vary. Both failed P1 and P2. STATE-1 also had a broken delay estimator and only two held-out flies; STATE-2 fixed the delay and added per-fly gain, and chemistry still did not beat the required controls. On the well-behaved held-out fly, CHEMFLY was close to the data and the no-chemistry controls were slightly closer.
- `regions/neuromod_real`: turning real DA/5-HT/OA cells into a slow gain dial on abstract reservoir tasks was also not supported.

The remaining scientific bet, which the user asked to plan next, is that this is not just “we need longer trials,” but that **neuromodulator chemistry only helps when the pieces interact**: compass, mushroom-body learning, the actual DA/OA/5-HT cells, and sensory drive, all coupled by shared chemicals. Isolated CX (or isolated MB, or a chemistry-free full wiring) would then understate the benefit.

That bet can be true, and the public data we have may still be too thin to show it. This plan is built to test the interaction honestly, and to say so if the data cannot.

---

## 1. Hypothesis and the interaction test

**Hypothesis (H).** On behaviors where modulator state actually changes, a combined circuit with shared, receptor-masked chemistry fits held-out fly data better than the same circuit without chemistry, *and* that chemistry benefit is larger than the benefit measured in isolated pieces with the same chemistry rules and the same parameter budget.

Define, on a locked held-out set, using the same error (see §6):

- `Δ_full = err(NO-CHEM or OLD_LABELS, full system) − err(CHEM, full system)`
- `Δ_iso  = err(NO-CHEM or OLD_LABELS, isolated piece) − err(CHEM, isolated piece)`
- **Interaction** `I = Δ_full − Δ_iso`

`I > 0` means chemistry helped more when the pieces were together than when they were tested alone. Support for H needs all of:

1. The measurement / sanity gates pass on held-out data (same spirit as v8 S1–S4).
2. CHEM-full beats the required chemistry-off controls on the full system (OLD_LABELS **and** PARAM_NUISANCE, not only SCRAMBLED_RECEPTORS).
3. `I > 0` on the pre-declared comparison, with a pre-declared rule for uncertainty (bootstrap over held-out flies, Holm across the planned contrasts).

A miss is also a result: if CHEM-full ties the nuisance model, or `I ≈ 0`, then “it only works when everything is together” is not supported by the datasets we can actually score. Do not add extra regions after seeing that.

Primary isolated piece for `Δ_iso` is the **CX compass core** (the existing CHEMFLY wrap). A mushroom-body-only `Δ_iso` is run only if a scoreable MB dataset is on disk at freeze time (today: it is not; see §4). Until then, do not invent an MB learning score from paper means and call it confirmatory.

---

## 2. Which regions and circuits to combine

Do not simulate the whole FlyWire brain (139,255 proofread neurons; optic lobe alone is ~77k). Wrap a **combined core** cut from wiring we already have: FlyWire v783 connection tables + annotations (`data_sources/flywire_v783/`, `data/ann.tsv`), MaleCNS v1.0 as a sex/wiring robustness source (`data_sources/malecns_v1/`, `malecns/INSPECTION.md`), and the frozen CHEMFLY CX network (`compass_fit/v8` and `state2` wrappers, `N = 450`, 14,392 edges). Hemibrain / neuPrint remains a type-name cross-check, not a second default connectome.

Default wiring for the walking EPG datasets (Noorman, Basnak, Turner-Evans) is **female FlyWire v783**. MaleCNS is a pre-declared robustness arm (same type-level recipe, male CX + MB types), not the default, and not a way to peek after a failed female run.

### 2.1 Include (the “all the pieces”)

| Piece | What to take | Why it is in | FlyWire v783 counts (annotations, not a result) |
|---|---|---|---|
| **CX compass core** | Existing CHEMFLY families: EPG, PEN_a/PEN_b, PEG, Δ7, ER, EL | The ring attractor we can already score against EPG bumps | 51 + 42 + 20 + 42 + 278 + 17 = 450 |
| **CX partners that close loops** | ExR (esp. ExR2 DA, ExR3 5-HT), PFL outputs, a PFN / FB subset if type-mapped at freeze | These are the anatomical sources and sinks of compass modulation and action | ExR 26, PFL 50, PFN 443 (PFN may be type-compressed; see §8) |
| **Mushroom body learning** | Kenyon cells, MBONs, DANs (PAM, PPL1, PPL2) | The fly’s associative learning circuit; DA/OA/5-HT plasticity is actually specified here (Handler 2019 and related), unlike short dark EPG trials | Kenyon_Cell 5,177; MBON 96; DAN 331 (PAM 307, PPL1 16, PPL2 8) |
| **Modulatory source neurons** | Typed DA / OA / 5-HT cells, not a raw `top_nt` dump | Shared volume-transmission sources. FlyWire `top_nt` calls 5,909 cells “dopamine”; that is an EM prediction pile, not 5,909 real DANs. Use cell types + literature / MaleCNS ground truth where it exists | Typed: DAN 331, OA- 43, 5-HT/DPM-like 18. Also CX: EL (OA, MaleCNS ground truth), ExR2 (DA), ExR3 (5-HT) |
| **Sensory inputs, reduced** | Visual: already in ER / ring input, driven by the experiment’s cue when present. Olfactory: a reduced uniglomerular PN set, not 2,282 ORNs. Walking / angular velocity: existing PEN drive | Needed so chemistry has something to gate. The optic lobe (77k) and full ORN population stay out | ALPN 685 (compress to type or glomerulus). Visual class 11,391 — **do not import** |

Envelope, if KCs stay at full count: roughly **6,000–7,000** units. That is Super Fly 2 scale (`regions/superfly2`, N = 8,765), not whole-brain scale.

### 2.2 Leave out, on purpose

- Optic-lobe columns, ventral nerve cord, and the rest of the 139k network.
- Male-specific / fru+ courtship add-ons as a memory trick (`malecns/INSPECTION.md` already says those are untested as a reservoir hack). Include later only if the behavior is male courtship, which these datasets are not.
- A new maze / XOR / NARMA agent. Super Fly 2 and `neuromod_real` already showed that abstract reservoir scores are the wrong place to prove fly chemistry. This test is against real fly recordings.

### 2.3 Two resolutions, same recipe

- **Compressed core** (develop and, if it is what we freeze, the official run): keep the 450-cell CHEMFLY CX; type-compress PFN and PNs; represent KCs as a few hundred units (clone- or type-averaged, or a declared subsample), plus all MBONs / typed modulator sources. Target N ≈ 1,000–1,500.
- **Full-KC robustness arm** (Kaggle, optional, frozen or not-used, never tuned after the official run): the same edges and chemistry with all annotated KCs.

The official prereg must pick one as primary before any held-out score is opened.

---

## 3. How chemistry couples the pieces

Reuse `data_sources/neurochem/CHEM_MODEL_SPEC.md` and `CHEMISTRY.md`. Do not invent a second chemistry. The whole point of “together” is that **one set of modulator fields is shared**, not that each region gets its own private DA/OA/5-HT with extra free gains.

State, per the spec:

- Fast rates `r_i` with connectome weights `W_ij` and receptor masks `ρ` (TE 2020 / Davis 2020 tables already on disk).
- Slow metabotropic gates (mAChR-B, GABA-B, mGluR).
- Volume-transmission fields: `DA(t)` (global EB / MB lobes as declared compartments), `OA_w(t)` (local per EB wedge from EL, plus a global OA arousal pool from typed OA cells), `5HT(t)`, peptide pools, and a slow glia/adenosine state `A(t)`.
- Plastic weights: ER→EPG (OA-gated, DA-timed; Plitt 2025 / Fisher 2022 rules in the spec) and KC→MBON (Dop1R1 / Dop1R2-style, Handler 2019 window), both using the **same** DA/OA traces.

Coupling that can make the full system differ from isolated pieces:

1. **Shared DA.** Walking and |ω| drive ExR2 (Fisher 2022; Aimon 2023 EB-DA / PB-DA track walking). PAM/PPL1 can add to, or sit in a linked compartment of, the same DA field. DA changes PEN/EPG gain and ER→EPG learning rate *and* KC→MBON plasticity.
2. **Shared / split OA.** EL releases OA locally per wedge and gates visual tethering (Plitt 2025). Typed OA cells supply a slower global arousal term. Isolated CX can keep EL-only OA; the full system cannot pretend those pools are independent unless a control arm says so.
3. **5-HT.** ExR3 mainly onto ring neurons (cue pathway); DPM-like cells onto MB. Weak in EB/PB vs walking (Aimon 2023). Include, but do not expect it to rescue dark-integrator gain by itself.
4. **Slow A(t).** Ensheathing-glia / adenosine sleep-pressure, τ ≈ 1–3 min (Flores-Valle 2025; spec §4.5). This is the one term that can drift across a 20-minute trial even with no drug arm. Isolated short TE trials correctly left it off; a long-session combined test should turn it on, with CONSTANT_MOD / early-vs-late controls.
5. **Anatomical bridges.** Keep real MBON / DAN → CX/FB and CX → MB edges from the connectome. Isolated CX zeros those edges; isolated MB zeros them the other way. If those synapses are few or unused in dark walking, `I` will be near zero — that is allowed.

Default kinetics, signs, and receptor tables stay as in the spec (including the EL = octopamine correction, Δ7 = glutamate via GluClα, EPG-only mAChR-B brake). Unresolved labels (P1-9, LPsP) stay as the existing alternative arms, not as new knobs after seeing data.

Important modeling constraint, already learned the hard way: keep the free-parameter count small (one scale per receptor class, one per modulator, the indicator kernel, maybe a single chemistry strength `c`). Extra gains on the full system must be matched by PARAM_NUISANCE. Otherwise “together” just means “more parameters.”

---

## 4. Which real data and behaviors can score this — and which cannot

Prefer datasets where modulator state varies: long sessions, changing arousal / walking, visual reliability or remapping, hunger, or pharmacology. Then be honest about what is actually on disk.

### 4.1 Can be used (on disk today)

| Dataset | What it is | What it can test | What it cannot test |
|---|---|---|---|
| **Noorman 2024** (`data_sources/noorman2024/`, compact traces; 10 female flies × 5 × 20 min dark EPG, 10 Hz, CC BY-NC 4.0) | Best long dark integrator set we have | Early vs late bump–walk gain / corr_ω; slow DA, OA, A(t); CONSTANT_MOD and TIME_SHUFFLED_MOD; fly-to-fly spread that STATE-1/2 lacked | No visual cue, no drug, no MB or DA imaging, no hunger. A combined model only wins here if shared fields or MB↔CX edges change the **EPG** prediction. If MB is a silent add-on, this is still an isolated-compass test in disguise |
| **Basnak DANDI:000289** (traces already used in STATE-1/2: contrast flies 1,2,3 / 5,6; also sub-18 varying gain, sub-30 closed loop) | 20-min EPG + walking + cue contrast / reliability | Visual tethering vs cue reliability (OA/DA visual gate); long-session drift in zero-contrast epochs | Still EPG-only. STATE-1/2 already failed on the contrast split. A combined re-test must not quietly reuse those held-out flies after seeing those results (see §7) |
| **Turner-Evans 2017/2020 dark + closed loop** (already in v5–v8) | Short dark EPG trials; closed-loop visual | Negative control: chemistry should **not** suddenly “work” on the short dark set where v8 already failed. Closed-loop remains a weak visual-drive check | Too short for slow A(t) or map remapping. v8 already showed P2 = NO_VISUAL |
| **Aimon 2023 tables** (`data_sources/aimon_2023_dryad/`) | Walk-regression coefficients for TH / Tdc2 / Trh in EB, PB, FB, LAL | Motivates, and can *constrain*, locked DA/OA/5-HT drive vs walking. Exploratory medians already noted: EB-DA / PB-DA R²Walk ≈ 0.49 / 0.46; OA weaker in EB, stronger in LAL; 5-HT weak | **Not** a bump test. Coefficient tables alone cannot score gain_slope. Raw regional time series (~963 MB, CC0) were blocked from this box (Dryad 401 / Anubis). Pull later on Kaggle if we want a real DA(t) vs walk fit, in a **new** prereg, not sneaked into this one |

CRCNS fly-1 TDGSB2 remains descriptive only (mixed DA+5-HT, n=1, no identified EPG bump).

### 4.2 Would be better, but are not usable now

These would outrank the table above for “chemistry only when pieces interact,” and we should not pretend the on-disk sets replace them.

| Dataset | Why it would be the right test | Access as of the last hunt (17 Nov 2026) |
|---|---|---|
| **Plitt & Turner-Evans 2025** OA head-direction plasticity | GRAB-OA vs heading; TβH RNAi; OA pairing vs EPG map | DANDI:001684 still empty |
| **Fisher 2022** ExR2 / DA plasticity | DA vs rotational speed; cue influence after DA or ExR2 perturbations | Author request; Zenodo code was 403 |
| **Kim 2019** ring / EPG remapping | Classic visual learning, minutes-long map shift | Preprocessed 10.75 GB; Figshare 403 from this box. Kaggle-only if revisited |
| **Flores-Valle 2025** EB/FB glia over days | Best sleep-pressure / feeding / rest test for A(t) | Request only; no public repository |
| **Hunger / starvation** EPG or MB imaging | The user’s “hunger + learning + compass at once” case | **Nothing like this is on disk.** Do not claim we can test hunger |
| **Classic MB olfactory conditioning** (KC / MBON / DAN time series, CS+ vs shock or sugar) | The actual MB learning piece, isolated and combined | **No trial-level MB learning set is on disk.** A later hunt can look; do not score confirmatory MB learning from published bar plots |

Fisher 2019 remapping and Frighetto 2022 DA pharmacology are in the same “not public / not behavioral heading” bin (`MODULATOR_DATA_HUNT.md`).

### 4.3 What this means for H

The honest version of H we can test *today* is narrower than “the whole fly”:

> On long EPG sessions (Noorman dark, and/or Basnak cue reliability), does adding MB, typed modulator sources, and shared DA/OA/5-HT/A(t) fields make chemistry beat OLD_LABELS and PARAM_NUISANCE, in a way that isolated CHEMFLY on the same EPG data does not?

That is a real interaction test, but it is scored only on compass calcium and walking. It cannot prove MB learning, hunger, or drug-gated remapping. If `I ≤ 0` on those EPG sets, the right next step is to get Plitt / Fisher / an MB conditioning set, not to enlarge the model.

---

## 5. Controls (all pre-declared; same seeds, same budget)

Carry forward the CHEMFLY / spec controls, plus controls that are specifically about “together.”

**Chemistry identity (required):**

1. **CHEM-full** — combined core, shared fields, spec chemistry.
2. **OLD_LABELS** — same combined wiring; single sign per presynaptic transmitter; EL = GABA, etc., as in v8. Tests whether the literature corrections matter once pieces are together.
3. **SCRAMBLED_RECEPTORS** — permute ρ across cell types, keep each gene’s distribution.
4. **PARAM_NUISANCE** — same number of extra free gains, attached to random types / random bridges. Required so a bigger model cannot win by parameter count.
5. **EM_LABELS** — optional but cheap: EM NT calls as-is.

**Together vs apart (required for I):**

6. **CHEM-CX** — isolated compass core + the same chemistry rules (wrap frozen CHEMFLY). This is `Δ_iso`.
7. **NOCHEM-CX** — isolated compass, OLD_LABELS or uniform signs, matched budget.
8. **CHEM-full, UNCOUPLED fields** — chemistry on, but CX and MB get independent DA/OA/5-HT traces (no shared pool, bridge edges zeroed or replaced by a degree-matched shuffle). If CHEM-full only wins because of extra cells, not because of coupling, this arm should match CHEM-full.
9. **CHEM-MB isolated** — only if an MB dataset exists at freeze time; otherwise omit, do not stub.

**Structure and timing:**

10. **RANDOM_WIRING** — degree-preserving shuffle of W, chemistry masks kept. A random-wired twin of the *full* system, plus the existing CX random-wired twin.
11. **CONSTANT_MOD** and **TIME_SHUFFLED_MOD** (≥10 s circular shift) — if slow or timed modulators matter, these should lose on late-session / tethering metrics.
12. **KNOCKOUT-k** — one at a time, descriptive or secondary: KO_DA, KO_OA, KO_mAChRB, KO_GLIA, and a bridge knockout (zero MB↔CX edges, keep shared fields).
13. **SIGN_FLIP** of Δ7→EPG — positive-control harness check, as in v8; not a chemistry result.

No post-hoc arm after seeing held-out scores. Train-only choices (kernel, `c`, polarity, any compression seeds) freeze before the held-out pass.

---

## 6. Draft metrics (for a later freeze, not for a run today)

Reuse the v8 / STATE-2 measurement idea, including the lessons we already paid for:

- Indicator kernel family must include **identity and pure delay**. Fit on train flies only. Train-only feasibility must show the oracle can reach the data before a freeze.
- Delay is estimated on the continuous series, then the turning mask is applied at lagged times. Do not repeat the STATE-1 irregular-subset bug.
- Per-fly drive scale is allowed, but the calibration rule must be robust to a bad first trial (STATE-2 fly 5). Declare the rule, and a fallback, on train flies only.
- Primary compass metrics: `gain_slope` and `corr_ω` vs walking in the dark / zero-cue; early vs late split on 20-min trials (first vs last half, rule locked on train). Visual metric, when cues exist: bump–cue resultant length in low vs high reliability, compared also to NO_VISUAL.
- Interaction `I` is computed on the same primary error as the CHEM vs OLD_LABELS / PARAM_NUISANCE contrast, per-fly, then averaged.
- Sanity: shuffled ω, stationary ω, negated ω (v8 S2–S4). If the oracle cannot match held-out gain within a pre-declared tolerance, the metric is invalid and chemistry is not interpreted (v8 S1).

Secondary, not used to pick winners: late-minus-early bump amplitude; Aimon coefficient comparison only if a later prereg freezes an empirical kernel.

Success is **not** “the combined brain looks more complete.” It is the gates in §1.

---

## 7. Relation to noorman1, STATE-1/2, and leakage

- `/workspace/flybrain/compass_fit/noorman1` is off limits. This plan does not depend on it finishing, and must not be rewritten to match its unofficial numbers.
- If noorman1 later publishes an official isolated-CX result on these 10 flies, COMBINED-1 may *cite* that official result as the CX `Δ_iso` only if the split, metric, and kernel were frozen before either held-out opening, or if COMBINED-1 re-runs the isolated CX wrap under its *own* frozen split without using noorman1’s held-out outcomes to choose anything. Prefer a **fresh pre-declared split** of the 10 Noorman flies (e.g. 5 train / 5 held-out, or a fly-blocked scheme written down before scores), and treat noorman1 as a separate CX-only paper.
- STATE-1/2 already opened Basnak flies 5 and 6. Those two flies are burned for any confirmatory combined test of the same contrast / tethering metrics. If Basnak is reused, hold out other sessions (for example sub-18 / sub-30 as descriptive only, or a newly declared split that does not include 5 and 6 as the sole test set), or use Basnak only as a secondary, clearly exploratory check.
- v8 held-out TE flies stay a short-trial negative control, not a place to retune.

---

## 8. Compute estimate and whether this needs Kaggle

Known runtimes on this box (nice 19, about 5 workers, CPU):

- CHEMFLY CX, N = 450, STATE-1: ~13.5 min wall, ~1–1.5 h CPU, 5 Basnak sessions.
- STATE-2: ~15 min wall.
- v8 (more TE trials, more arms): ~51 min wall.
- Super Fly 2 maze, N = 8,765: ~7 min per seed; 8 eval seeds ~1 hour. Different code path, but a scale check.

Noorman is ~10× more frame-steps than STATE-1 (50 trials × 12,000 samples). A 1,000–1,500 unit compressed core is a few times slower per step than N = 450. A full official grid (CHEM-full, isolated CX, OLD_LABELS, PARAM_NUISANCE, SCRAMBLED_RECEPTORS, UNCOUPLED, RANDOM_WIRING, CONSTANT_MOD, TIME_SHUFFLED_MOD, plus knockouts and a small `c` grid on train) is therefore:

- **Compressed core, Noorman + sanity:** likely **a few hours on this box**, maybe half a day if the train grid is wide. Feasible to *implement and smoke-test* here. Official run is borderline; Kaggle is safer so the job is not killed mid-freeze.
- **Full-KC combined (~6–7k units) × 50 × 12,000 steps × the arm set:** **Kaggle**, on the order of several hours to a day, not a casual box run. Do not attempt 139k neurons.

Recommendation: implement the wrap and a train-only smoke test on this box; package the frozen official job for Kaggle. No QPU is involved; none should be. Noorman compact data is already local (~98 MB); it can be copied into a Kaggle dataset. Do not re-download from Figshare on this box (previously HTTP 403). License is CC BY-NC 4.0 — keep the official run non-commercial.

Aimon Dryad time series, if pulled, are <1 GB and can ride along on the same Kaggle session as a *separate* optional download, not as part of this confirmatory score unless a later amendment says so.

---

## 9. What this plan will not do

- No freeze and no run from this document.
- No rewrite of frozen CHEMFLY models; wrap `chemfly_model.py` / network builders.
- No use of noorman1 files, no peeking, no post-hoc gates.
- No promotion of anything into live JARVIS.
- No claim that browser connectome viewers added new chemical data (FlyWire tables are already here; MICrONS and related viewers are mouse).
- No hunger, MB conditioning, or Plitt/Fisher claim until those data exist.
- No “the full brain will work because the pieces should work together” write-up without the interaction contrast and the required controls.

---

## 10. Next step after review

If this plan is accepted, the following work is still in the future and needs its own freeze:

1. Write `PREREG.md` with the chosen primary circuit resolution, Noorman fly split, kernel family, arm list, I definition, budgets, and hashes of wrappers and network extracts.
2. Train-only feasibility (oracle reaches train data; one fake/smoke pass that never opens held-out flies).
3. Freeze, run once, write `RESULTS.md`, stop.

Until then, this file is only a plan.

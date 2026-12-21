# Project EUREKA — PREREGISTRATION (OFFLINE PHASE)

**Locked before any equation search:** 2026-11-03 ~1:35 PM America/New_York  
**Project dir:** `/workspace/ibmq/eureka/`  
**QPU:** **NONE** this phase. Account remaining (post-AUTOCARTOGRAPHY): **412 s**. Reserve floor **≥90 s**.

## Goal

Search for **compact equations** that predict **unseen** IBM QPU measurements better than established models, using only existing hardware data. The AI hypothesis generator must be scored on measurements it has not fitted.

Not a claim of discovering new physics until a held-out win survives complexity penalty **and** (later) a fresh QPU validation that is only proposed here, not run.

## Data sources (read-only)

| Source | Role |
| --- | --- |
| `/workspace/ibmq/qdr` | Primary: Ramsey/echo q45, Bloch process maps, ZZ neighbor probe |
| `/workspace/ibmq/autocarto` | Null pulse-response control (should not invent directed K) |
| `/workspace/ibmq/qec_map` | Correlated errors via **frozen** reanalysis artifacts only |
| `/workspace/ibmq/qce_v1` | Secondary context only (not primary win metric) |

### QDR version reconciliation (locked first)

Two prior analyses of the **same raw counts** disagree:

| Quantity | `analyze_A_ramsey` / `A_ramsey.json` | `analyze_qdr` / `analysis.json` |
| --- | ---: | ---: |
| Ramsey \(T_2^*\) | **80.50 µs** (joint XY) | **75.64 µs** (X-only / different θ) |
| ZZ η | **−0.0575 rad/µs ≈ −9.15 kHz** (`C_zz.json`) | **−0.0533 rad/µs** (`zz_eta.json`) |

**Canonical freeze for EUREKA:**
1. Load only raw `counts_*.json` + bit `.npy` via `load_data.py`.
2. Refit once with **joint XY** Ramsey (same residual as `analyze_A_ramsey.fit_ramsey_train`).
3. Refit ZZ η once with the same joint XY convention, neighbor-conditioned.
4. Write reconciled params to `models/qdr_reconciled.json` + `audit/RECONCILIATION.md`.
5. All search/baselines use **only** this freeze. Prior RESULTS numbers are historical, not inputs.

## Splits (whole conditions; never random shots)

### Task R — Ramsey / echo dynamics (PRIMARY)

| Split | Delays (µs) | Use |
| --- | --- | --- |
| **Train** | `{0, 2, 5, 10, 20, 40, 80}` | Fit / search / propose-critique |
| **Validation** | `{7, 30}` | Model selection, early stop, BIC gate |
| **Test** | `{60, 100}` | **Touched once** at end for final scoreboard |

Echo uses the same delay split. X and Y bases stay paired within a delay (a delay is the atomic unit).

### Task B — Bloch process maps

| Split | Delays (µs) | Prep states |
| --- | --- | --- |
| Train | `{0, 2, 5, 10, 20, 40}` | `{0,1,+,i}` |
| Validation | `{7}` | `{0,1,+,i}` |
| Test | `{30, 60}` | `{0,1,+,i}` + held prep `−` at `{5,20}` scored as secondary only |

### Task Z — ZZ conditional phase

| Split | Delays (µs) |
| --- | --- |
| Train | `{0, 5, 10, 20, 40}` |
| Validation | `{7}` |
| Test | `{30}` |

### Task ACTRL — AUTOCARTOGRAPHY null control

Use the same held timings as autocarto PREREG (validation/test = held `{8,20}` µs). Success for EUREKA here means **not** claiming a directed kernel when hardware was null; report independent/static vs any discovered K.

### Task E — qec_map CET (secondary)

Reuse frozen depth-8 holdout from `analyze_qec_frozen.py` artifacts. Equation search may propose alternate sparse interaction graphs; primary win is **not** declared on this task alone.

## Metrics (locked)

1. **Held-out NLL** in **bits** (not nats): binomial / multinomial bit-string likelihood averaged per shot, summed over held conditions. Lower better.
2. **TVD** between predicted and empirical outcome distributions (mean over held conditions). Lower better.
3. **BIC / MDL:** \(\mathrm{BIC} = k\ln N - 2\ln\hat L\) on **train** (nats internally OK if labeled; report bits×ln2 consistently). Prefer lower BIC when NLL ties within noise.
4. Complexity \(k\) = number of free continuous parameters after structure is fixed. Discrete structure choices count toward search budget, not toward \(k\), but are disclosed.

## Statistics (locked)

- **Paired bootstrap** over held conditions (resample conditions with replacement), \(n_{\mathrm{boot}}=2000\), seed `20261103`.
- **Permutation tests** ≥2000 shuffles where a null is defined (e.g. no-effect / shuffle neighbor labels).
- Multiple comparisons across candidate families: **Holm–Bonferroni** on family-wise tests.
- Win rule for a discovered equation vs a baseline on test:
  1. Test NLL point estimate better **and**
  2. 95% bootstrap CI on ΔNLL excludes 0 **and**
  3. Train BIC not worse by more than the prereg margin (discovered BIC ≤ baseline BIC), **or** explicit note that win is predictive-only without BIC.

Test set is scored **once** after all selection is frozen on train+val.

## Candidates

### AI equation generator

1. **Symbolic regression** — try `pysr` if installable; else **custom grammar GP** over physically sensible ops: `{+,−,×,/,exp,cos,sin,pow}` with terminals `{t, const}` and optional products of Pauli expectations for multi-obs tasks.
2. **Template library + mutate** — seeded envelopes (exp, stretched, Gaussian, chirp/drift, product).
3. **Propose–fit–critique loop** — propose structure → MLE/LS fit on train → critique on val NLL/BIC → mutate or reject.

Equal **evaluation budget** (max structure+fit trials) for:
- AI search
- **Random equation search** baseline (same grammar, uniform proposes)

### Fixed baselines (always reported)

| ID | Model |
| --- | --- |
| B0 | Ideal / no noise |
| B1 | Cal Lindblad/Bloch with calibration \(T_1,T_2\) (no free decay fit) |
| B2 | Fitted Lindblad/Ramsey (joint XY; reconciled freeze) |
| B3 | Classical black-box of **same \(k\)** (e.g. unconstrained polynomial / MLP-lite or free RBF on \(t\)) |
| B4 | Random equation search (equal budget) |
| B5 | **Drift model** — slowly varying detuning \(\omega(t)=\omega_0+\alpha t\) (or piecewise-constant ω per epoch) to test whether drift explains QDR semigroup failure |

## Leakage & novelty checks (mandatory)

1. No test delays in any fit, mutation acceptance, or hyperparameter choice.
2. No reading of prior held metrics from `qdr/results/*.json` into the search objective (reconcile params from **train only**).
3. If a “discovered” expression is algebraically a reparameterization of B1/B2 (e.g. \(e^{-t/T}\) rewrite), label **KNOWN FORM** — credit only if it matches B2 quality, not as a new law.
4. Autocarto control must not yield a Holm-significant directed kernel claim.

## Synthetic sanity (before real search scores)

Plant \(P_0(t)=\tfrac12(1+V_0 e^{-t/T}\cos(\omega t+\phi))\) with known params + binomial noise matching shot counts. Search must recover the planted structure (or equivalent) on val; null plant (constant 1/2) must not invent a significant oscillatory win under Holm.

## Proposed QPU validation (NOT RUN)

If offline test produces a non-known-form win vs B2 with CI+BIC:

- ≤ **40 s** QPU on `ibm_fez`, qubit 45
- Brand-new delays / circuits **outside** `{0,2,5,7,10,20,30,40,60,80,100}` (e.g. `{3,12,25,45,70,90}` µs Ramsey XY)
- Pre-register predictions from the frozen winning equation before submit
- Keep monthly remaining ≥ **90 s** after job (412−40=372 ≥90)

Details in RESULTS after offline phase; **no jobs submitted in this phase**.

## Hypotheses (offline)

| ID | Claim |
| --- | --- |
| H1 | AI/search finds an equation with test NLL < B2 and CI(Δ) excludes 0 |
| H2 | That equation is **not** a reparameterized known Lindblad/Ramsey form |
| H3 | Drift model B5 reduces semigroup residual vs static B2 enough that CI excludes 0 (mechanism for QDR semigroup fail) |
| H4 | Autocarto control: no false discovery of directed response |

## Seeds & determinism

`SEED = 20261103`. Fingerprint scripts + key outputs in `audit/`.

## Honest prior art

Symbolic regression for dynamics, Hamiltonian/Lindblad learning, and active experiment design are established. EUREKA’s bar is a **compact held-out win on this chip’s archived measurements**, not a claim of global novelty without literature depth.

---

# AMENDMENT A1 — QPU validation (user-approved despite false offline trigger)

**Locked before any QPU submit:** 2026-11-03 ~1:44 PM America/New_York  
**Authority:** user explicit approval to run EUREKA QPU validation even though offline `H1∧H2` was false (`pt464u`).  
**This amendment supersedes** §“Proposed QPU validation (NOT RUN)” for the job defined below only.

## Budget & abort

| Rule | Value |
| --- | --- |
| Hard cap this job | **≤ 40 s** QPU charge |
| Abort if post-job remaining would be **< 300 s** | measured from fresh `svc.usage()` before submit |
| Shots | **1024** |
| Backend / qubit | `ibm_fez` / **q45** |
| Randomization | circuit order shuffled with `SEED=20261103` (fixed before submit) |

## Circuits (Ramsey XY only)

| Role | Delays (µs) |
| --- | --- |
| **Brand-new (scoring primary)** | `{3, 12, 25, 45, 70, 90}` |
| **Identity / drift controls (anchors)** | `{0}` (identity) and `{40}` (repeat of a **training** delay) |

Each delay: measure **X** and **Y** → 8 delays × 2 = **16** pubs. Order randomized; meta records original delay/basis.

Primary scoreboard uses **only** the six brand-new delays. Anchors `{0,40}` are logged for identity/drift diagnostics and **not** counted in the primary Holm suite (reported separately).

## Frozen models (predictions locked before submit)

Params taken from offline `results/eureka_full.json` / `models/qdr_reconciled.json` — **no refit**.

| ID | Model |
| --- | --- |
| B0 | Ideal |
| B1 | Calibration \(T_2\) |
| B2 | Fitted Ramsey (joint XY) |
| AI | Val-winner `template:product` |
| RAND | Random-search winner `random:cos(sq(c1))` |
| B5c | Drift **continues** (see below) |
| B5r | Drift **frequency re-centered** (see below) |

Predictions \(P_{0X}(t), P_{0Y}(t)\) for every delay above are written to `models/qpu_val_predictions_frozen.json` with SHA-256 and timestamps **before** job submit. Scoring script hashes that file and refuses to run if the hash drifts.

## Drift α extrapolation (preregistered)

Training Ramsey job A completed **2026-11-03T10:49:35.980788-05:00**. Wall-clock gap \(\Delta T_{\mathrm{wall}}\) = (validation submit ET) − (that timestamp), recorded in seconds in the freeze file.

Fitted B5 (delay-domain chirp): \(\omega(t)=\omega_0+\alpha t\) with \(t\) in **µs of free evolution**, \(\alpha\sim-1.84\times10^{-5}\,\mathrm{rad/\mu s}^2\). **Do not** multiply \(\alpha\) by wall-clock µs (units are delay-domain; that product is physically meaningless at hour scales).

| Variant | Phase law on delay \(t\) | Meaning |
| --- | --- | --- |
| **B5c drift continues** | \((\omega_0+\alpha t)\,t+\phi\) with offline B5 params unchanged | Same chirp law still applies to brand-new delays at a later wall-clock epoch (no frame re-center). |
| **B5r frequency re-centered** | \((\omega_{\mathrm{B2}}+\alpha t)\,t+\phi_{\mathrm{B2}}\) with \(\alpha\) from B5, \((\omega,\phi)\) from B2 | Assume LO/frame re-locked to the static Ramsey fit; keep only the quadratic chirp \(\alpha t^2\). |

Both variants are scored. “Does drift beat B2 on brand-new delays?” uses **B5c** as the primary drift claim; B5r is a sensitivity control.

## Metrics (one-shot; frozen script)

- Held-out **NLL in bits** (binomial, X+Y per delay) on the six new delays only.
- Per-condition NLL vector → **paired bootstrap** \(\Delta\) vs B2, \(n_{\mathrm{boot}}=2000\), seed `20261103`.
- Pairwise model comparisons vs B2: two-sided bootstrap p (fraction of boots with Δ≥0 or ≤0 as appropriate) → **Holm–Bonferroni** across the non-B2 models in the primary set `{B0,B1,AI,RAND,B5c,B5r}`.
- Score **once** with `score_qpu_val.py` after counts land; no peeking / no refit.

## Artifacts

`share/job_*.json`, `share/counts/`, `share/calibration_qpu_val.json`, `share/usage_*.json`, `models/qpu_val_predictions_frozen.json`, `results/qpu_val_score.json`, updated `RESULTS.md`.


---

# AMENDMENT A2 — Recalibration drift follow-up (user-approved)

**Locked before any A2 QPU submit:** 2026-11-05 ~7:34 AM America/New_York  
**Authority:** user message t468u ("sure") approving the ≤25 s follow-up proposed in RESULTS §9.  
**Question:** Does q45's Ramsey equation (detuning / T2*) shift across IBM recalibrations, and does anchor-only re-fit restore held-out TVD?

## Budget & abort

| Rule | Value |
| --- | --- |
| Hard cap (both blocks combined) | **≤ 25 s** QPU charge |
| Monthly remaining floor after jobs | **≥ 90 s** |
| Abort if `remaining − est < 90` before any submit | measured from fresh `svc.usage()` |
| Shots | **1024** |
| Backend / qubit | `ibm_fez` / **q45** |
| Blocks | **2** (A then B). Prefer spanning one `properties().last_update_date` change. If no recalibration within a **≤20 min** wall-clock wait after Block A completes, run Block B anyway and **report honestly** that no recalibration boundary was crossed (time-separated same-epoch controls). |
| Randomization | circuit order shuffled per block with `SEED_A=20261105`, `SEED_B=20261105+1` |

## Circuits (Ramsey XY only; identical set both blocks)

| Role | Delays (µs) |
| --- | --- |
| **Anchors** (fit detuning+phase; optionally T2*) | `{0, 20, 40, 60}` |
| **Held-out** (score once; never used to fit within-block) | `{8, 15, 35, 50, 75, 95}` |

These held-out delays are outside all prior EUREKA/QDR grids  
`{0,2,3,5,7,10,12,20,25,30,40,45,60,70,80,90,100}`.  
10 delays × 2 bases = **20** pubs per block. Target ~6–10 s/block from prior fez rates; combined must stay ≤25 s.

## Hypotheses (A2)

| ID | Claim | Pass rule |
| --- | --- | --- |
| **H-A2.1** | Detuning differs between Block A and Block B by more than combined 2σ (joint-XY fit on all 10 delays) | \|ω_A − ω_B\| > 2√(σε_A²+σε_B²) |
| **H-A2.2** | Anchor-only re-anchoring (fit ω,φ on anchors; keep Block-A V0,T2* when scoring B, and vice-versa cross-check) restores held-out TVD vs frozen cross-block params | TVD_held(re-anchored) < 0.5 × TVD_held(frozen cross-block) **and** TVD_held(re-anchored) ≤ 0.06 |
| **H-A2.3** | If no recalibration boundary is crossed, H-A2.1 is expected **null** (same-epoch stability); a significant ω shift without a `last_update` change is reported as unexpected drift |

Primary contrast is **within this amendment's two blocks**. Prior QDR vs QPU-val drift (RESULTS §9) is background, not re-tested as a pass/fail here.

## Analysis (one frozen script)

Script: `analyze_recal_followup.py` — written and hashed **before** Block A submit; no peeking edits after counts land.

Per block:
1. Joint-XY Ramsey fit on all 10 delays → V0, T2*, ω, φ (+ SE from LS Jacobian).
2. Anchor-only fit of (ω, φ) on `{0,20,40,60}` keeping that block's V0,T2* from (1); also a cross-block variant keeping the **other** block's V0,T2*.
3. Held-out TVD and NLL (bits) on `{8,15,35,50,75,95}` for: (a) frozen other-block full params, (b) same-block full fit (ceiling), (c) anchor re-anchored.

Report: detuning (kHz) and T2* per block, H-A2.1/2/3 pass/fail, seconds used, seconds remaining, whether `last_update` changed between blocks.

## Artifacts

`data/calibration_recal_A.json`, `data/calibration_recal_B.json`,  
`data/counts_recal_A.json`, `data/counts_recal_B.json`,  
`data/job_recal_A.json`, `data/job_recal_B.json`,  
`data/usage_*_recal*.json`,  
`results/recal_followup.json`, updated `RESULTS.md` §10,  
`collect_recal_followup.py`, `analyze_recal_followup.py`.

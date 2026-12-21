# PREREGISTRATION: Compass v8 (measurement fix 2) + CHEMFLY (same model and controls as v7, two disclosed structural fixes)

v8 is a new locked experiment, and v1–v7 files are left untouched. It is built from v7 (`../v7/PREREG.frozen.md`, `../v7/RESULTS.md`), and everything not stated here is identical to v7 PREREG §§1–6. This file and the hashes of `run_v8.py`, `chemfly_model.py`, `build_network.py` and `data/chemfly_net_v783.npz` are recorded with an America/New_York timestamp in `PREREG.freeze` before any v8 model is run on TE data.

Run rules:
- One shot, with no post-hoc tuning. One crash-only fix is allowed, and it must be logged.
- CPU only, nice 19, 5 workers.
- Live JARVIS (8099/8107), ngrok and the watchdog are not touched.

## 0. Disclosures (everything seen or decided before this freeze)

- **All v7 results have been seen, including held-out.** That covers the CHEMFLY and control held-out gain slopes, the P2 R_off values, the v7 kernel fit, and the oracle held-out gs of 0.373 under the v7 kernel.
- v8's changes are justified only by v7's failure modes and by checks run on synthetic inputs or training flies (below). No v8 configuration was chosen by looking at held-out numbers. The v7 held-out results are prior knowledge and cannot be un-seen.
- **Pre-freeze feasibility check (TRAINING flies only, `dev/feasibility_train.py`, output `dev/feasibility_train.{csv,json}`).** The perfect integrator was run under all 189 v8 kernels on the 64 train dark trials. Test-split trials were dropped before any metric.
  - Train data: gs 0.517, delay 0.163 s.
  - Best kernel by the locked loss: pure delay d = 0.08 s with no filter. It gives oracle train gs 0.565 (|Δ| = 0.048 ≤ 0.15), corr 0.65 and delay 0.092 s.
  - Two settings are within tolerance: d = 0.08 and d = 0.12 (0.392), both pure delay.
  - Every v7-style rise/decay kernel stays ≤ 0.30. This confirms that v7's S1 failure came from the kernel family.
  - Unfiltered with zero delay, the oracle gs is 1.00. The data's sub-unity gain is mostly a timing (lag) effect of the 0.09 s frames.
  - The integrator's reported delay (0.092 s) undershoots the data's (0.163 s) because the delay estimate is quantised to frames. This is reported, not gating.
- **Pre-freeze synthetic diagnosis of v7's high-speed failure (`dev/hs_diag*.py`, constant-ω, data-free).**
  - v7 CHEMFLY at c = 1 had gain 0.73 at ω = 2, 0.21 at ω = 3 and 0.04 at ω = 4.
  - The causes interact:
    - the linear gate max(0, 1 + side·k·ω) silences one PEN side completely once k·ω > 1;
    - DA gain grows with |ω| and saturates PEN;
    - the strength of the chemistry (c) matters.
  - Removing the PEN cap, restricting DA to PEN, or knocking out DA or mAChR-B alone did not fix it. Without mAChR-B the bump cannot be calibrated at all.
  - With a bounded gate 1 + side·tanh(k·pol·ω), synthetic gains at ω = 0.2/0.5/2/3/4 were:
    - CHEMFLY c = 0.5: 0.72/0.90/0.91/0.71/0.55. This passes the synthetic range [0.5, 2].
    - CHEMFLY c = 0.25: 0.79/0.95/0.88/0.71/0.58.
    - OLD_LABELS: 0.95/1.01/0.93/0.84/0.74.
    - CHEMFLY c = 1 still fails at ω ≥ 3 (0.40, 0.25).
- Still not run: MaleCNS replication, 2x trials, Dh31 and 5-HT (same reasons as in v7).

## 1. Changes from v7 (complete list)

1. **Measurement kernel grid (Stage A).** d ∈ {0, 0.04, …, 0.32} s (9 values) × filter ∈ {**none** (pure delay, F(t) = r(t − d))} ∪ {v7 rise/decay τ_on × τ_off grid (20)}, giving 189 kernels.
   - The loss, tie-break and train-only fit are unchanged. Ties go to the smaller (d, τ_on, τ_off), so "none" (τ = 0) wins ties.
   - Following the feasibility check, the fit is expected to choose d = 0.08 s with no filter. The harness refits it from scratch and records the choice.
2. **Bounded velocity gate (all arms).** PEN input × (1 + side·tanh(k·pol·ω)) replaces max(0, 1 + side·k·pol·ω).
   - It keeps both PEN populations active and bounded (gate ∈ (0, 2)), as in real PEN tuning curves. It removes v7's hard cut-off at k·ω > 1.
   - It is identical for every arm, so it gives CHEMFLY no specific advantage. Its synthetic effect on OLD_LABELS is slightly negative (ω = 4: 0.86 → 0.74).
3. **Chemistry-scale grid c ∈ {0.25, 0.5, 1, 2}** (0.25 added) for every arm that uses c, including PARAM_NUISANCE, whose static gains are scaled by c.
   - v7 showed that strong spec-default chemistry de-linearises the integrator. A weaker option lets the train selection (synthetic check first) pick a regime that tracks at high speed.
   - This adds the same flexibility to the nuisance control, keeping the parameter comparison fair.
- Nothing else changes: wiring, compartment rule, coarse-graining, receptor tables, all chemical constants, arms, ablations, seeds, selection keys, bootstrap, Holm family, P2 protocol and success criteria are the same as v7.
- The synthetic range check stays reported and is the first selection key, not part of the gate.

## 2. Sanity checks, gate and success (same rules as v7, under the v8 kernel)

- **S1:** held-out perfect integrator |gs − gs_data| ≤ 0.15 and corr > 0.
- **S2:** shuffled-ω (8 seeds): |mean gs| < 0.2 and every seed < 0.5·oracle gs.
- **S3:** stationary bump |gs| < 0.2.
- **S4:** negated gs < 0.
- **Metric valid** = S1 ∧ S2 ∧ S3 ∧ S4.
- **P1 gate** = metric valid ∧ CHEMFLY held-out gs ∈ [0.85, 1.15] × oracle held-out gs ∧ corr_w > 0.
- **CHEMFLY SUCCESS** = P1 gate ∧ CHEMFLY beats **OLD_LABELS**, **SCRAMBLED_RECEPTORS** and **PARAM_NUISANCE**.
  - Each comparison is a paired bootstrap over the 7 held-out flies on per-fly |gs_model − gs_data|, with 10,000 resamples and seed 20261116.
  - p values are Holm-corrected across all 15 controls (v7 list), α = 0.05.
- **P2 (secondary):** held-out 1x R_off. P2 success means CHEMFLY beats NO_VISUAL and KO_OA (Holm over the 4 comparisons).

## 3. Files

| path | contents |
|---|---|
| `v8/PREREG.md`, `PREREG.freeze`, `PREREG.frozen.md` | the plan, the hashes, the freeze time |
| `v8/run_v8.py`, `chemfly_model.py`, `build_network.py`, `data/chemfly_net_v783.npz` | frozen code; the network is byte-identical to v7 |
| `v8/dev/feasibility_train.*`, `dev/hs_diag*.py`, `dev/fake.log` (fake-data crash test, passed) | pre-freeze checks (train flies only / synthetic only) |
| `v8/out/` | run outputs |
| `v8/RESULTS.md` | written after the run |

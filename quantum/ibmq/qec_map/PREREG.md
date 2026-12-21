# Quantum Error Cartography — PREREGISTRATION

**Locked before QPU submit:** 2026-11-03 ~10:28 AM America/New_York  
**Project dir:** `/workspace/ibmq/qec_map/`  
**Goal (honest framing):** Learn a **reusable mathematical representation of interacting errors** (Correlated Error Tensor / sparse interaction graph or MPS Born-machine over error events) that may transfer to classical distributed systems and JARVIS — **not** to imitate a quantum computer. Crosstalk and correlated readout/gate errors are **known** phenomena (IBM docs; Hyyppä et al. crosstalk mitigation preprint; Minev / Zlatko noise-learning line of work). Novelty is claimed **only** if the higher-order representation beats stated baselines on held-out NLL with a model-size penalty.

## Usage gates (hard)

| Gate | Value |
| --- | ---: |
| Monthly remaining at start (queried via `QiskitRuntimeService.usage()`) | **584 s** (16/600 used) |
| Project hard cap | **480 s** QPU |
| Mandatory reserve (never spend into) | **≥ 90 s** remaining |
| Effective max spend this project | **min(480, 584−90) = 480 s** |
| Stop rule | After each job, re-query usage; abort further submits if remaining ≤ 90 or project spend ≥ 480 |

### Planning targets (adjust to measured job deltas)

| Block | User target | Planned (shrunk by reuse) |
| --- | ---: | ---: |
| Exp1 fingerprint / joint readout | 70 s | **~35 s** (cal reused; only joint readout is new) |
| Exp2 simultaneous vs isolated | 150 s | **~100 s** |
| Exp3 correlated-error mirrors | 180 s | **~120 s** |
| Exp4 drift repeat | 90 s | **~60 s** |
| Reserve | 94 s | **≥ 90 s** monthly + unused project budget |

## Backend and patch

- **Backend:** `ibm_fez` (pending=0 at selection; least busy vs `ibm_marrakesh` pending=10). Prefer fez because prior QCE-v1 data already lives there.
- **Patch (8 connected qubits):** see `data/patch.json` (selected for lowest mean readout+2Q error among BFS patches). Recorded at submit time; do not change mid-run.
- Mode: `SamplerV2(mode=backend)` job mode (Open Plan; no Session assumed). Batch many circuits per job. Use `dry_run=True` once to sanity-check estimate before paying.

## Reused vs new measurements

### REUSED (no QPU) — Exp1 mostly

| Asset | Source | Use |
| --- | --- | --- |
| Per-qubit T1, T2, readout_error, `prob_meas0_prep1` / `prob_meas1_prep0` | `/workspace/ibmq/qce_v1/data/calibration.json` + **fresh** `backend.properties()` snapshot `data/calibration_current_fez.json` ($0) | Exp1 fingerprint baselines |
| Gate errors / lengths on patch | same current properties | Exp1; Aer `NoiseModel.from_backend` |
| Prior HEA/QAOA bitstrings 8q & 12q (7×4096) | `qce_v1/data/bits_*.npy`, `hw_counts.json` | **Secondary** outcome-correlation analysis only (not flip-vs-ideal). Held out from primary CET win test. |
| Marrakesh Bell/GHZ counts + cal | `/workspace/ibmq/results/` | Not primary (different backend); cited only for cross-device context |

### NEW (QPU) — must measure

| Exp | What | Why not reusable |
| --- | --- | --- |
| **1b** Joint readout | Prep {00,01,10,11} on each patch edge; measure both qubits; assignment matrices | Prior cal only has **marginal** readout; joint/correlated readout needs hardware |
| **2** Crosstalk | Isolated vs simultaneous short mirror/Clifford sequences on target edges (± neighbor drive) | No prior simultaneous-vs-isolated RB on this account |
| **3** Correlated errors | Randomized **mirror** circuits (known ideal = all-zero after U†U) at depths {2,4,8,16} on full patch; full bitstrings → error events \(e_i\) | Prior QAOA/HEA lack a single ideal bitstring; cannot define flip-vs-ideal |
| **4** Drift | Rerun a fixed subset of Exp3 circuits later in the same session window | Temporal stability |

### SKIPPED / SHRUNK

- Full IRB / qiskit-experiments RB suites (not installed; budget). Replace with calibration gate_error + cheap mirror fidelity estimates from Exp2/3.
- Separate single-qubit RB for every qubit — use properties + mirror marginals.
- Entangled “physics” demos — out of scope.

## Hypotheses (pre-registered)

**H1 (crosstalk):** Simultaneous neighbor drive increases target-pair error rate vs isolated by a relative amount \(\Delta > 0\). Win if bootstrap 95% CI for \(\Delta\) excludes 0.

**H2 (correlated errors):** On Exp3 error-event vectors, mean pairwise mutual information \(\overline{\mathrm{MI}}_{ij}\) (adjacent pairs) exceeds that of independent multinomial with same marginals; permutation-test \(p < 0.01\) (two-sided, 2000 shuffles). MI may grow with depth.

**H3 (representation / primary win):** On **held-out** Exp3 bitstrings from **unseen circuit seeds and at least one unseen depth**, model **(4) Correlated Error Tensor** (sparse pairwise+selected-triplet Ising **or** MPS Born-machine over \(e\), chosen by train BIC) achieves lower held-out NLL than (1) independent, and beats (2) pairwise Ising **or** (3) Aer `NoiseModel.from_backend` simulation likelihood by a margin whose bootstrap CI excludes 0 **and** BIC does not prefer the smaller model.  
If (4) fails BIC/NLL, we report that simpler models explain the hardware — still a useful negative result.

## Held-out split

- Exp3 circuits: stratified by depth; **70% train / 30% test** by **circuit seed** (not by shot within circuit).
- At least one full depth held entirely to test (prereg: depth **8** held out for generalization; depths 2,4,16 for train; if shot-starved, fall back to 70/30 seeds within each depth and note the change in RESULTS).
- Exp4 used only for drift metrics, not for fitting CET.
- Prior QCE-v1 bits: exploratory appendix only; **not** in the H3 win test.

## Competing models (fit train, score test NLL)

1. Independent Bernoulli / categorical per qubit (error event)
2. Pairwise Ising (pseudolikelihood → normalized via enumeration on n=8 or AIS)
3. IBM calibration Aer `NoiseModel.from_backend` → simulated outcome distribution for the same mirror circuits
4. **Correlated Error Tensor:** sparse interaction graph (pairwise + greedy triplets under BIC) **or** bond-dim ≤4 MPS Born-machine over error bits — pick the better train-BIC variant before looking at test

Report: held-out NLL/shot, ΔNLL vs independent with bootstrap CI, BIC, parameter count.

## Analysis details

- Error event \(e_i = 1\) iff measured bit ≠ ideal bit (ideal = 0 for mirrors after inverse).
- MI: plugin estimator with Miller–Madow bias correction; bootstrap CIs over circuits.
- Crosstalk effect size: \((p_{\mathrm{sim}} - p_{\mathrm{iso}}) / p_{\mathrm{iso}}\) with Wilson or bootstrap CIs on rates.
- Drift: TVD / Hamming between Exp3 vs Exp4 matched circuits.

## What we will not claim

- Quantum advantage.
- Certified QRNG.
- That matching quantum formulas implies a physical QPU.
- Novelty of “discovering crosstalk” (known). Novelty only if CET wins H3.

## Success / failure

| Outcome | Verdict language |
| --- | --- |
| H3 win | “CET improves held-out prediction of interacting errors vs baselines; candidate reusable representation — check prior art before invention claims.” |
| H1/H2 yes, H3 no | “Hardware shows crosstalk/correlations; higher-order tensor does not beat pairwise/calibration on this patch.” |
| All null | “Under this budget/patch, independent + calibration suffice; remaining QPU should not chase the same design.” |

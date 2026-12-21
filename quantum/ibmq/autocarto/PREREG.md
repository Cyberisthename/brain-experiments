# Project AUTOCARTOGRAPHY — PREREGISTRATION

**Locked before any QPU submit:** 2026-11-03 ~11:10 AM America/New_York  
**Project dir:** `/workspace/ibmq/autocarto/`  
**Status:** RUN APPROVED (user) — submit gated by budget; amendment A1 locked before data.  
**Frozen analysis:** `analyze_autocarto.py` (must pass synthetic recovery before any real data scoring).

## Scientific question

Can we discover a compact, intervention-derived equation for how microwave disturbances propagate across an 8-qubit `ibm_fez` patch—including direction, timing (memory), phase response, and multi-source interactions—and use it to predict **unseen** pulse timings and combinations?

Not a claim that the chip is conscious or “maps itself.” The adaptive loop means the **model** chooses the next experiment; the hardware is the system under study.

## Prior art (narrow contribution)

We do **not** claim to be first at noise / memory mapping on IBM hardware:

- **Process-tensor tomography** has characterized non-Markovian dynamics on IBM processors (e.g. White et al. and follow-ons; PMC reviews).
- **Spatiotemporal noise cross-correlations** have been reconstructed in two-qubit IBM experiments (MIT / related theses and papers).
- **Active Hamiltonian learning** has been demonstrated on multiple IBM devices (Phys. Rev. Research).
- **Resource-efficient noise spectroscopy** via sequential weak measurements (Phys. Rev. A, 2026-11-02).

**Claimed contribution (narrow):** an adaptive, **intervention-derived**, multi-source **Causal Memory Tensor** (directed \(K(\tau)\) + interaction \(L\)) on this fixed 8-qubit patch, scored on held-out combinations with complexity penalty. Global novelty needs a deeper literature review before any strong wording.

## Honest framing

- Crosstalk, ZZ, spectator effects, and non-Markovian kernels are known.
- A win requires held-out improvement **and** BIC / complexity discipline.
- Null result is useful: additive / static models may suffice.
- Reuses QDR Ramsey on q45 (\(T_2^\star \approx 80.5\,\mu\mathrm{s}\)) and qec_map patch geometry; does **not** treat provisional CET H3 as established fact (see qec_map audit).


## Amendment A1 — held τ = {8, 20} µs (locked before data)

**Amended:** 2026-11-03 1:11 PM EST America/New_York — **before any AUTOCARTOGRAPHY QPU submit.**

| Item | Was | Now (A1) |
| --- | --- | --- |
| Fit \(K\) on singles τ | {2, 8, 20, 48} | **{2, 48}** (+ adaptive non-held only) |
| Held singles for H2 | {5, 12, 32} | **{5, 8, 12, 20, 32}** |
| L train timings | {2, 20} | **{2, 48}** |
| L held timings (H3) | {8} | **{8, 20}** |
| H1 cells | 7×4=28 on train τ | **7×4=28** on screening τ {2,8,20,48} (detection; not used to fit H2/H3 kernels) |
| Adaptive pool | train τ × 4-phase | **fit τ {2,48} × 4-phase** only (never held τ) |
| Adaptive cap | ≤48 | **≤36** (budget: validation grew with 2 held pair τ) |

Screening still **acquires** τ∈{2,8,20,48}; analysis marks τ∈{8,20} as `split=held` so they never enter \(K\)/\(L\) fits. Validation acquires extra held singles {5,12,32} and held pairs at {8,20}.

Synthetic recovery + null must be re-run on the frozen script after this amendment and must pass before submit.

## Hardware / patch (locked)

| Role | Physical qubits |
| --- | --- |
| Backend | `ibm_fez` |
| Patch | `[25, 37, 44, 45, 46, 47, 48, 57]` |
| Sensor | **45** |
| Direct neighbors (sources) | **37, 44, 46** |
| Additional sources | **25, 47, 48, 57** |
| All sources \(j\) | `[25, 37, 44, 46, 47, 48, 57]` |

Calibration / topology: read-only via `IBM_QUANTUM_TOKEN` (never printed, logged, or committed).

## Timing (locked)

| Symbol | Value | Rationale |
| --- | ---: | --- |
| \(T_2^\star\) (q45, QDR) | 80.5 µs | `/workspace/ibmq/qdr/results/A_ramsey.json` |
| Fixed total duration \(T\) | **56 µs** | Fits \(\tau=48\) with margin; \(\approx 0.70\,T_2^\star\) |
| Screening \(\tau\) (µs) | **{2, 8, 20, 48}** | All acquired in pass 0 |
| Fit \(K\) \(\tau\) (µs) | **{2, 48}** | **A1:** never fit on 8 or 20 |
| **Held \(\tau\) (µs)** | **{5, 8, 12, 20, 32}** | **A1:** 8 & 20 held; 5/12/32 validation-only |
| dt | 4 ns (`ibm_fez`) | |

Every circuit uses the **same** wall duration \(T\): prep \(|+\rangle\) on sensor → delay \(T-\tau\) → optional source pulse(s) → delay \(\tau\) → measure sensor in X or Y.

## Interventions (locked)

- **Pulse:** phase-cycled \(\pi\) rotation on source \(j\):  
  \(R_\phi(\pi) = R_z(\phi)\,R_x(\pi)\,R_z(-\phi)\).
- **Screening phases:** \(\phi \in \{0, \pi\}\) (2-cycle).
- **Adaptive / validation phases:** \(\phi \in \{0, \pi/2, \pi, 3\pi/2\}\) (4-cycle) on selected cells.
- **Identity / no-pulse control:** identical schedule, no source rotation (delay only); interleaved for drift.
- **Pairs:** simultaneous pulses on \((j,k)\) at the same \(\tau\).  
  \(\eta_{jk} = \Delta z_{jk} - \Delta z_j - \Delta z_k\), \(z=\langle X\rangle + i\langle Y\rangle\), \(\Delta z = z - z_{\mathrm{ctrl}}\).

## Causal Memory Tensor (model)

General form:

\[
\Delta z_i
=
\sum_{j,\ell} K_{ij}(\tau_\ell)\, u_{j,\ell}
+
\sum_{j<k} L_{i,jk}(\tau)\, u_j u_k
+
\epsilon_i
\]

**Locked parametric layers (frozen in `analyze_autocarto.py`):**

- \(u = e^{i\phi}\) for a fired source pulse (phase-cycled).
- **K (memory):** per source \(K_j(t)=(a_j+ib_j)e^{-t/\tau_j}\) — **3 params × 7 sources = 21**.
- **L (interaction):** per measured pair \(L_{jk}(t)=c_{jk}\,e^{-t/\tau_L}\) with **shared** \(\tau_L\) — \(2\times n_{\mathrm{pairs}}+1\) params.
- Demodulation: \(\hat K=\mathbb{E}[z\,\overline{u}]\).
- Fit on train only; score held-out.

### Comparators (held-out NLL, prediction MSE, BIC)

| # | Model |
| --- | --- |
| 1 | Independent / baseline-only (no source effect) |
| 2 | Static pairwise (per-source complex mean, **no** \(\tau\) dependence; 14 params) |
| 3 | Calibration-derived **Aer patch** NoiseModel (8q remap only — see Aer note) |
| 4 | **K-only** exponential memory (additive) |
| 5 | **K+L** (full CMT) |

**Aer note (from qec_map):** full-backend transpile made Aer “too wide”; patch-restricted 8q NoiseModel scored **worse** than independent (test NLL 6.37 vs 4.80). Before treating Aer as a serious baseline here, verify patch remap on logical 8q indices. If Aer still loses to independent on a synthetic null, flag misspecification rather than claiming hardware beats calibration.

## Hypotheses (locked)

| ID | Claim | Pass rule |
| --- | --- | --- |
| **H1** Directed response | Pulse on \(j\) yields demodulated \(\|K_j(\tau)\|>0\) | Identity-calibrated Rayleigh \(p\) on \(\|\hat K\|\); **Holm–Bonferroni** over 7×4=28 cells; \(n_{\mathrm{boot}}=2000\). Pass if ≥2 neighbor cells reject **or** ≥3 cells total. |
| **H2** Memory equation | Exp-kernel \(K(t)\) beats static on **held \(\tau\)** | Bootstrap CI on \(\Delta\mathrm{MSE}=\mathrm{MSE}_{static}-\mathrm{MSE}_K\) excludes 0 (lower>0); train BIC prefers K. |
| **H3** Higher-order | Parametric \(L\) beats additive K on **held pair timings** | On `L_PAIRS` with train \(\tau\in\{2,48\}\), held \(\tau\in\{8,20\}\) (**A1**): bootstrap \(\Delta\mathrm{MSE}\) CI excludes 0; train BIC prefers K+L; residual sign-flip perm \(p<0.05\) with \(n_{\mathrm{perm}}=2000\). |

If CI passes but BIC fails → report **provisional / complexity-failed** (do not claim full pass).

## Held-out locks (before data)

- **Held taus (singles, H2):** `{5, 8, 12, 20, 32}` µs (**A1**) — never fit K; 8/20 acquired in screening as held; 5/12/32 validation-only.
- **L pair set:** `L_PAIRS = {(37,44),(44,46),(37,46),(25,48)}`.
- **L train timings:** `{2, 48}` µs; **L held timings (H3):** `{8, 20}` µs (**A1**) — same pairs; pair-specific \(L\) cannot transfer to never-seen pairs without a spatial prior.
- **Exploratory η** on any extra adaptive pairs: report only; not in H3 gate.
- **Circuit order:** seed `20261103`; identity controls interleaved (~every 8).
- **Repeats:** identity blocks at start/end of each job for drift TVD.

## Adaptive acquisition (locked rule)

After screening:

1. Fit Gaussian posterior on complex \(K_{ij}(\tau)\) / kernel params (diagonal prior from screening residual).
2. Candidate pool: unmeasured `(j, τ, φ)` in **fit τ {2,48}** × 4-phase only (**A1**), plus `L_PAIRS` at L-train τ.
3. Choose next batch maximizing **expected information gain** ≈ log det reduction on the \(K\) (and, after pairs unlocked, \(L\)) Fisher block — D-optimal greedy on the design matrix.
4. Neighbor sources `{37,44,46}` win ties.
5. Stop adaptive when projected remaining budget < validation reserve or EIG < threshold `ε_eig = 1e-3` nats/param.

## Passes & budget (hard)

| Gate | Value |
| --- | ---: |
| Project hard cap | **120 s** QPU |
| Mandatory monthly reserve | **≥ 90 s** remaining after project |
| Fresh usage check | Required before every submit |
| Shots screening | **512** |
| Shots adaptive / pairs / val | 512 default (1024 only if residual budget ≫ estimate) |

| Pass | Intent | Nominal circuits (meta) |
| --- | --- | ---: |
| 0 Screening | 7 sources × 4 τ × 2 φ × 2 bases + identity controls | ~128 |
| 1 Adaptive | EIG-chosen τ/φ/source on fit τ only | ≤ **36** (**A1**) |
| 2 Pairs | `L_PAIRS` at L-train τ {2,48} | ≤ 40 |
| 3 Validation | Held singles {5,12,32} + held pairs {8,20} + ids | ~118 |

**Stop:** after each job re-query usage; abort if remaining ≤ 90 or project spend ≥ 120.  
**Submit:** user-approved 2026-11-03; QDR collect finished. Re-check usage between passes; abort validation if remaining < ~300 s; abort any submit if remaining−estimate < 90 or project spend ≥ 120.

### Heuristic calibration (from QDR A_ramsey)

See `USAGE_RECONCILIATION.md`. Planning uses **conservative usage-API factor**:

\[
\hat t_{\mathrm{s}} = 0.70 \times N_{\mathrm{circuits}} \times (\mathrm{shots}/1024)
\]

with secondary **metrics factor** \(0.35\) for lower bound. Old QDR heuristic \(0.22\) **underpredicted** A_ramsey.

## Synthetic gate (before trusting analysis on hardware)

`analyze_autocarto.py --synthetic` must:

1. **Recovery:** data from known sparse \(K^\star, L^\star\) → recover neighbor support and relative Frobenius error on K; H1–H3 pass.
2. **Null:** \(K=L=0\) → H1/H2/H3 do **not** pass (false-positive check).

## Artifacts

- `PREREG.md` (this file)
- `circuits_autocarto.py`, exported OpenQASM under `share/circuits/`
- `analyze_autocarto.py` (frozen)
- `dry_run_budget.py` (transpile only)
- `results/synthetic_recovery.json`, `results/budget_table.json`
- `USAGE_RECONCILIATION.md`

Token: `IBM_QUANTUM_TOKEN` env only — never print, log, or commit.

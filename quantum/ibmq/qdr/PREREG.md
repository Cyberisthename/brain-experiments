# Quantum Dynamics Reconstruction (QDR) — PREREGISTRATION

**Locked before QPU submit:** 2026-11-03 ~10:42 AM America/New_York  
**Project dir:** `/workspace/ibmq/qdr/`  
**Shareable artifact folder:** `/workspace/ibmq/qdr/share/` (raw counts, circuit QASM/JSON, job IDs+timestamps, calibration snapshot)  
**Choice:** **C** — reconstruct hardware dynamics first, then a layered adaptive compact representation.

## Honest framing

Lindblad / master-equation fitting, Hamiltonian learning, process tomography (QPT), gate-set tomography (GST), and process tensors are **established**. Novelty only if held-out wins remain after a model-size penalty. A fit on `ibm_fez` may not transfer. **Semigroup failure** \(M(t+s)\neq M(t)M(s)\) is **not** automatic proof of non-Markovianity (SPAM, gauge, finite shots, time-dependent Markovian noise can break it).

## Usage gates (hard)

| Gate | Value |
| --- | ---: |
| Monthly remaining at query | **547 s** (consumed 53 / limit 600) |
| Project hard cap | **240 s** QPU |
| Mandatory reserve | **≥ 150 s** remaining |
| Effective max spend | **min(240, 547−150) = 240 s** |
| Stop rule | Re-query after each job; abort if remaining ≤ 150 or project spend ≥ 240 |

**Submit order (adaptive budget):**
1. **Job A** — Ramsey phase reconstruction (priority)
2. **Job B** — Single-qubit process / Bloch map (priority)
3. **Job C** — Two-qubit conditional-phase probe — **ONLY if** remaining project budget and monthly remaining allow after A+B (keep ≥150 s monthly)
4. **Job D** — Held-out repeats / validation shots — only if budget remains

Backend: **`ibm_fez`**. `SamplerV2` job mode. **`dry_run` before pay.**

## Patch (locked)

| Role | Qubit |
| --- | ---: |
| Primary | **45** |
| Neighbor (conditional phase) | **46** |
| Pair partner (only if Job C runs) | **44** |

## Reused (no QPU)

- `qec_map/data/calibration_current_fez.json` + fresh properties snapshot → `share/calibration_snapshot.json`
- qec_map readout / crosstalk / mirrors → priors & secondary depth checks only
- qce_v1 bits → secondary only; not in primary win metric

## Experiments

### A — Ramsey phase reconstruction (FIRST)

- Prep `|+⟩` on q45; idle delay \(t\); measure in **X and Y** (two circuits per \(t\)).
- Optional small virtual-Z / Rz phase grid on a subset for φ identifiability.
- Fit \(P_0(t)=\frac{1+V(t)\cos(\omega t+\phi)}{2}\) with \(V(t)=V_0 e^{-t/T_2^*}\) (Ramsey).
- Hahn echo subset for \(T_2\).
- **Train delays (µs):** `{0, 2, 5, 10, 20, 40, 80}`  
- **Held delays:** `{7, 30, 60, 100}`  
- Win signal: held-out NLL/TVD of fitted Ramsey model vs ideal (no decay) and vs cal T2 exponential.

### B — Single-qubit process reconstruction (SECOND)

- **4 linearly independent inputs** (Bloch spanning): `{|0⟩, |1⟩, |+⟩, |i⟩}`.
- Idle / identity evolution for durations / “depths” \(t \in\) train `{0, 2, 5, 10, 20, 40}` µs; held `{7, 30, 60}`.
- Full **X/Y/Z tomography** each → estimate Bloch \(r_\mathrm{in}, r_\mathrm{out}\).
- Fit **affine Bloch map** \(r_\mathrm{out} = M(t)\, r_\mathrm{in} + c(t)\).
- Fit **continuous-time** \(\dot r = A r + b\) with \(M(t)=e^{At}\) (and affine particular solution for \(c\)).
- **Semigroup test:** for pairs \((t,s)\) with \(t,s,t+s\) measured, check \(M(t+s) \stackrel{?}{=} M(t)M(s)\) with bootstrap CIs on \(\|M(t+s)-M(t)M(s)\|\). Failure ≠ automatic non-Markovianity (note in RESULTS).
- Compare to **standard QPT** at selected \(t\) (χ / Pauli-transfer) and a **GST-lite** check (same tomographic data; report PTM vs affine Bloch agreement).

### C — Two-qubit conditional-phase probe (OPTIONAL, if budget)

- Ramsey on q45 with neighbor q46 in `|0⟩` vs `|1⟩` → estimate ZZ / conditional phase \(\eta\).
- Only after A+B spend known; shrink delay grid if needed.

### D — Held-out validation & repeats

- All held delays/states above scored only after fits locked on train.
- If budget: repeat a short Ramsey subset for drift CI.

## Layered adaptive representation (compact model)

Add a layer **only when held-out error requires it** (prereg rule: add layer if held-out mean TVD improves by more than bootstrap noise **and** train BIC improves):

1. **Coherent** — detuning ω / over-rotation only  
2. **+ Dissipation** — T1, Tφ (Lindblad / Bloch A)  
3. **+ Interaction** — ZZ η (only if Job C data exist)  
4. **+ Memory** — time-dependent δ(t) or short kernel; only if semigroup residual / held-out demands it  

Report **storage cost** (bytes / param count) vs: statevector, density matrix (2^n), Aer noise model dump, and process-tomography χ/PTM at one \(t\).

## Models scored on held-out

| # | Model |
| --- | --- |
| 1 | Ideal unitary |
| 2 | Ideal + `NoiseModel.from_backend` |
| 3 | Learned H + Lindblad / Bloch \(A,b\) (layers 1–2, +3 if C) |
| 4 | Layer 4 memory (only if adaptive rule fires) |
| Surrogate | Compact layered generator of probs / Bloch maps without full ρ |

Primary metrics: held-out **TVD**, **NLL**, bootstrap 95% CIs, param count, BIC. Semigroup residual with CIs.

## Shareable folder contents (`share/`)

- `calibration_snapshot.json`
- `circuits/` source (builders + exported OpenQASM / Qiskit JSON)
- `counts/*.json` raw normalized counts
- `jobs.json` job IDs, backend, timestamps (America/New_York + UTC), shots, circuit counts
- `usage.json` before/after seconds
- `PREREG.md` copy + `RESULTS.md` copy when done

Token: `IBM_QUANTUM_TOKEN` env only — never print, log, or commit.

# IBM Quantum vs user simulator — RESULTS

**Date:** Tuesday Nov 3, 2026 (~10:01 AM America/New_York)  
**Backend:** `ibm_marrakesh` (job `dbkva79kdqps739394r0`)  
**QPU charge time:** **6 seconds** (circuit execution ~3.8 s) — well under the 2-minute budget  
**Shots:** Bell/GHZ/Hadamard 2048; CHSH settings & RY angles 1024 each  
**Bit labels:** qubit 0 = leftmost character (Qiskit little-endian counts reversed)  
**Artifacts:** `results/metrics.json`, `calibration.json`, `noise_model.json`, `hw_counts.json`, `random_bits.txt`

**No quantum advantage is claimed.** This is a distribution / correlation comparison.

---

## Plain-language summary (<200 words)

Small circuits on **ibm_marrakesh** (~**6 s** QPU). Four predictors vs hardware TVD with bootstrap 95% CIs: (1) user **quantacap** statevector sim, (2) ideal Qiskit statevector, (3) Aer **NoiseModel.from_backend**, (4) **same-shot ideal sampling** baseline.

Bell/GHZ: user ≈ ideal ≈ sampling baseline (TVD ~0.029). Noise model helped GHZ, overshot Bell. Hardware CHSH **S ≈ 2.70** (CI ~2.61–2.79), above classical 2. User plain `run_chsh` matches the **quantum formula** (analytic S = 2√2 ≈ 2.828)—classical code evaluating Born-rule correlations, **not** a physical quantum computer. **YBit CHSH** drops S to ~**2.40** via classical blending and does **not** beat plain quantum formulas vs hardware. ~2000 Hadamard bits saved as **exploratory, uncertified** (monobit/runs OK; not QRNG cert).

**Verdict:** User circuit sim tracks ideal quantum predictions (and hardware ≈ ideal + shot noise). **Y/Z/G do not match hardware better than ordinary quantum formulas**; this run shows no useful edge beyond classical methods.

---

## Mapping honesty

| Piece | What it actually is |
| --- | --- |
| `quantacap.quantum.Circuit` | Classical **statevector** simulator (H, CNOT, RY, …). Can express Bell, GHZ-3, RY sweep, CHSH faithfully. |
| `run_chsh` | Quantum formulas on a classical machine: Bell statevector → measurement rotations → Born-rule probs → S. |
| `run_chsh_y` / YBit | Starts from that **same entangled statevector**, then applies classical ZBit phase nudges, GGraph angle shifts, and a blend toward a **product** distribution. **Not** a genuinely local hidden-variable model of the raw Bell experiment; **not** a general circuit simulator. |
| ZBit / GGraph alone | Scalar / graph primitives — cannot express multi-qubit circuits by themselves. |

---

## Question A — Do Y/Z/G (or the user’s sim) reproduce quantum distributions?

### CHSH S (classical bound 2, Tsirelson 2√2 ≈ 2.828)

| Source | S | Notes |
| --- | ---: | --- |
| Hardware (ibm_marrakesh) | **2.701** | 95% CI **[2.613, 2.787]** |
| Ideal statevector | 2.828 | Exact quantum prediction |
| User plain `run_chsh` (analytic) | **2.828** | From quantum formulas (classical evaluation) |
| User plain (1024 shots/setting) | 2.865 | Finite-shot fluctuation above Tsirelson |
| User **YBit** `run_chsh_y` (analytic) | **2.402** | Classical modulation away from ideal |
| Noisy Aer (from backend cal) | 2.320 | Underestimates hardware S here |
| Same-shot ideal sampling | 2.811 | |

**Interpretation (important):** An experimental **S > 2** rules out local hidden variables only under the usual CHSH assumptions (locality, realism/outcome definiteness, fair sampling, free choice, etc.). A classical program that computes quantum correlations can also output S > 2; that does **not** make it a physical quantum computer and does **not** demonstrate an experimental Bell violation. The user’s plain S comes from **quantum formulas**, not from a genuinely local model.

### TVD vs hardware (lower = closer; bootstrap 95% CIs in `metrics.json`)

**Bell (2q, 2048 shots)**

| Predictor | TVD vs HW | 95% CI |
| --- | ---: | --- |
| User sim | 0.029 | [0.022, 0.050] |
| Ideal statevector | 0.029 | [0.022, 0.041] |
| Sampling-noise baseline | 0.029 | [0.022, 0.052] |
| Noisy Aer | 0.064 | [0.050, 0.081] |

**GHZ-3 (2048 shots)**

| Predictor | TVD vs HW | 95% CI |
| --- | ---: | --- |
| User sim | 0.028 | [0.022, 0.049] |
| Ideal statevector | 0.028 | [0.022, 0.046] |
| Sampling-noise baseline | 0.028 | [0.023, 0.057] |
| Noisy Aer | 0.007 | [0.008, 0.043]* |

\*Percentile bootstrap; point can sit slightly outside CI on discrete sparse outcomes.

**RY sweep mean TVD** (θ = 0, π/4, π/2, 3π/4; 1024 shots): user 0.012, ideal 0.004, sampling baseline 0.008, noisy Aer 0.007.

**CHSH mean TVD across 4 settings**

| Predictor | Mean TVD vs HW |
| --- | ---: |
| Ideal statevector | 0.033 |
| Sampling-noise baseline | 0.037 |
| User plain quantacap | 0.038 |
| User YBit | 0.042 |
| Noisy Aer | 0.052 |

**Answer to A:** The user’s **statevector circuit sim** reproduces ideal quantum distributions (within shot noise) and therefore matches hardware about as well as ideal theory + sampling noise. **YBit/ZBit/GGraph modulation does not improve hardware match**; it moves CHSH **away** from the quantum prediction (S ~ 2.40 vs 2.83) by classical blending. Y/Z/G alone are not a drop-in quantum circuit model.

---

## Question B — Do Y/Z/G do anything useful beyond classical methods?

**Not tested in this IBM run.** Matching Born-rule histograms is expected for any correct statevector code; it is not evidence of advantage.

**Proposed follow-up (classical, no QPU needed):**

1. Head-to-head on a task with a clear classical baseline (e.g. adapter/pack routing or a fixed reasoning set): plain softmax / BM25 / graph routing vs Y/Z/G router, same data, paired stats.  
2. Ablate: quantum-formula CHSH features vs YBit-modulated features vs plain random features as inputs to a tiny classifier — does YBit add predictive value?  
3. Only if (1)–(2) win: revisit richer GGraph state (current 2-number compression is a known limit).

(Earlier Cognitive Router bench already found Y/Z/G routing behind the existing JARVIS router; treat that as a prior, not as this QPU result.)

---

## Random bits (`results/random_bits.txt`)

**Status: exploratory, uncertified.**

- Source: 1-qubit Hadamard + measure on Marrakesh; counts expanded and shuffled into a 2000-bit pool (not a certified QRNG protocol).  
- Ones fraction: **0.515** (expected 0.5)  
- Serial corr lag-1: **−0.033**; lag-2: see `metrics.json`  
- NIST SP 800-22 **monobit**: p ≈ 0.18 (pass at 0.01)  
- NIST SP 800-22 **runs**: p ≈ 0.13 (pass at 0.01)  

Passing monobit/runs is a minimal sanity check only. Real certification needs a proper entropy-source protocol. Do **not** treat these bits as trusted randomness.

---

## Noise-data deliverable

- `results/calibration.json` — snapshot of backend properties around the job (T1/T2/readout/frequency sample + gate parameter sample).  
- `results/noise_model.json` — `NoiseModel.from_backend(ibm_marrakesh)` dump for later classical noise-aware sims.  

On this small suite the noise model **sometimes** explained hardware better than ideal (GHZ, some RY) and **sometimes** worse (Bell, CHSH S and mean TVD). Useful as a starting noise prior; not a perfect account of these shots.

---

## Files

| Path | Role |
| --- | --- |
| `results/metrics.json` | Full numbers, CIs, mapping notes |
| `results/hw_counts.json` | Hardware counts |
| `results/calibration.json` | Device snapshot |
| `results/noise_model.json` | Aer noise model |
| `results/random_bits.txt` | 2000 exploratory bits |
| `analyze_job.py` / `run_compare.py` | Repro scripts (token via env only) |

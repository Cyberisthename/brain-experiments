# Quantum Dynamics Reconstruction (QDR) — RESULTS

**Date:** Tuesday Nov 3, 2026 (~10:44 AM–11:16 AM America/New_York)  
**Backend:** `ibm_fez`  
**Jobs:** `dbl02it6p51s73cngg0g` (A), `dbl054t6p51s73cnglsg` (B), `dbl0h0l6p51s73cnhh20` (C)  
**QPU project spend:** **73 s** (hard cap 240 s) · **monthly remaining 474 s** (reserve floor 150 s)  
**Shots:** 1024 · Primary qubit **45** · Neighbor **46**  
**Artifacts:** `share/` (counts, circuits, job IDs+timestamps, calibration), `results/analysis.json`, `figs/`  
**Prereg:** `PREREG.md` (option C; priority A→B→C-if-budget)

**Honest framing:** Lindblad / Hamiltonian learning, process tomography, and GST are established. Semigroup failure is **not** automatic non-Markovianity. Novelty only if held-out wins survive a model-size penalty. A fez-only fit may not transfer.

**Audit note:** A pre-patch `--dry-run` accidentally submitted job `dbl01vlgg49c73djp40g` (~14 s). Logged in `share/jobs_audit_extra.json`. Primary A dataset is `dbl02it6p51s73cngg0g`.

---

## Plain-language summary (<250 words)

We used **73 s** of IBM `ibm_fez` time (cap 240; **474 s** left). Three jobs: Ramsey/echo on qubit 45; idle process tomography for an affine Bloch map; conditional-phase Ramsey with neighbor 46 in 0 vs 1.

**Fitted physics (q45):** Ramsey \(T_2^*\approx 76\,\mu\mathrm{s}\), Hahn-echo \(T_2\approx 84\,\mu\mathrm{s}\), detuning \(\omega\approx 0\) in the software frame, cal \(T_1\approx 148\,\mu\mathrm{s}\), cal \(T_2\approx 136\,\mu\mathrm{s}\). Neighbor-conditioned phase shift \(\eta\approx -0.053\,\mathrm{rad}/\mu\mathrm{s}\) (and faster decay when neighbor is |1⟩).

**Held-out Ramsey TVD** (lower better): ideal 0.233 · cal-\(T_2\) 0.072 · Aer noise model 0.075 · **learned Ramsey 0.011**. Dissipation layer accepted; memory layer **rejected**. Bloch generator \(e^{At}\) held TVD **0.025** vs ideal idle **0.106**. Semigroup residual \(\|M(t+s)-M(t)M(s)\|_F\approx 0.20\) [0.16,0.24] — nonzero but **not** treated as proof of non-Markovianity.

**Verdict:** Dynamics reconstruction **works** on held delays/states: a small coherent+dissipation (+weak ZZ) model beats ideal and calibration/Aer baselines. Compact layered storage (~5 params) is far smaller than a full Aer noise-model dump; it is not a new invention beyond standard Bloch/Lindblad learning, but it is a useful hardware-specific equation for this chip/day.

---

## Usage

| Item | Seconds |
| --- | ---: |
| Monthly remaining at start | 547 |
| Accidental dry-run submit (audit) | ~14 (included in spend vs start) |
| Job A charge (metrics) | 14 |
| Job B charge | 35 |
| Job C charge | ~10 |
| **Project spent (usage delta)** | **73** |
| Monthly remaining at end | **474** |
| Hard cap / reserve | 240 / ≥150 |

Dry-run estimates before pay: A≈8.8 s, B≈25 s, C≈6 s (underestimates lock time; still within cap).

---

## A — Ramsey phase reconstruction

Model: \(P_0(t)=\frac{1+V_0 e^{-t/T_2^*}\cos(\omega t+\phi)}{2}\), measured in **X and Y**.

| Parameter | Value |
| --- | ---: |
| \(V_0\) | 0.988 |
| \(T_2^*\) (µs) | **75.6** |
| Echo \(T_2\) (µs) | **84.3** |
| \(\omega\) (rad/µs) | ~0 (frame-compensated) |
| \(\phi\) | −0.34 |
| Cal \(T_1\) / \(T_2\) (µs) | 148.1 / 135.9 |

Held delays `{7,30,60,100}` µs never used in the fit.

![Ramsey](figs/A_ramsey.png)

---

## B — Single-qubit process / Bloch map

Inputs `{|0⟩,|1⟩,|+⟩,|i⟩}` · tomo X/Y/Z · idle times train `{0,2,5,10,20,40}` · held `{7,30,60}` (+ held prep `|−⟩`).

Affine map \(r_\mathrm{out}=M(t)r_\mathrm{in}+c(t)\); generator fit \(\dot r=Ar+b\), \(M(t)=e^{At}\).

| Metric | Value |
| --- | ---: |
| Held TVD (expm generator) | **0.025** [0.019, 0.031] |
| Held TVD (ideal idle) | 0.106 [0.066, 0.150] |
| Semigroup mean \(\|M(t+s)-M(t)M(s)\|_F\) | **0.20** [0.16, 0.24] |

GST-lite / QPT-lite: Pauli-transfer matrices at \(t=0\) and \(t=10\,\mu\mathrm{s}\) in `analysis.json` (`qpt_gst_lite_PTM`).

![M(t)](figs/B_process_M.png)
![Semigroup](figs/B_semigroup.png)

---

## C — Conditional-phase probe (budget remained)

Ramsey on 45 with neighbor 46 in `|0⟩` vs `|1⟩`.

| Neighbor | \(T_2^*\) (µs) | \(\omega\) (rad/µs) |
| --- | ---: | ---: |
| 0 | 74.0 | ~0 |
| 1 | 42.7 | −0.053 |
| **η = ω₁−ω₀** | | **−0.053 rad/µs** |

![ZZ](figs/C_zz_ramsey.png)

---

## Layered adaptive representation

| Layer | Held TVD / decision |
| --- | --- |
| 1 Coherent only | TVD 0.205 — insufficient |
| 2 + Dissipation | TVD **0.011**, BIC improves — **accepted** |
| 3 + Interaction (η) | \|η\|>0.01 — **accepted** (proxy rule) |
| 4 + Memory | Semigroup residual modest — **rejected** |

### Storage cost (1 qubit)

| Representation | Approx. size |
| --- | ---: |
| Statevector | 32 B |
| Density matrix | 64 B |
| PTM / χ | 128–256 B |
| **Layered accepted (5 params)** | **~40 B** |
| Aer `NoiseModel` JSON (fez) | ~8.5 MB |

![Storage](figs/storage_cost.png)
![Models](figs/models_held_tvd.png)

The compact layer predicts held Ramsey/process statistics without storing a full ρ or the giant device noise dump. That is expected for 1-qubit Bloch learning — **not** claimed as a new mathematical invention.

---

## Model scoreboard (held-out)

| Model | Held mean TVD (Ramsey P0X unless noted) |
| --- | ---: |
| 1 Ideal unitary | 0.233 |
| 2 Cal \(T_2\) exponential | 0.072 |
| 2 Aer `NoiseModel.from_backend` | 0.075 |
| **3 Learned Ramsey (H+Lindblad/Bloch)** | **0.011** |
| 3 Bloch \(e^{At}\) (process observables) | **0.025** |
| 4 Memory | not accepted |

**Win (dynamics):** Model 3 beats 1 and 2 on held Ramsey TVD (CIs disjoint from ideal; learned 0.011 vs Aer 0.075).  
**Win (memory):** **No.**  
**Transfer:** Not tested on another chip; `qec_map` mirrors reused only as secondary depth context (no new mirrors).

---

## Reused vs new

**Reused:** fez calibration / qec_map priors; no re-measurement of readout RB or mirrors for primary scores.  
**New:** Ramsey/echo XY, process tomo delays, ZZ neighbor Ramsey.

---

## Files

| Path | Role |
| --- | --- |
| `PREREG.md` | Locked plan |
| `share/` | Shareable counts, QASM, jobs, calibration |
| `results/analysis.json` | Full numbers |
| `figs/*.png` | Figures |
| `circuits_qdr.py` / `collect_qdr.py` / `analyze_qdr.py` | Repro (token via env only) |

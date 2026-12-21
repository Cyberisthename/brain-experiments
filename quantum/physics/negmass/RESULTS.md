# NEGATIVE MASS LAB — Phase 1 RESULTS
**Finished:** Thu Nov 5, 2026 ~1:26 PM America/New_York  
**Scope:** Classical only. **No QPU seconds spent.**  
**Prereg:** `PREREG.md` (written first). Hashes in `results/SHA256SUMS.txt`.

## Bottom line (plain words)
1. **Derived:** Under Bondi/WEP signed mass, ++ attract, −− repel, and ± pairs run away together. Momentum P=Σ m_i v_i and formal energy are conserved. Negative-M Schwarzschild has no horizon (naked singularity) and is repulsive; ρ<0 violates WEC/NEC/SEC/DEC.
2. **Stable mixed-sign configs:** **None found** that beat the all-positive control. H0 supported. N=2 ± pairs runaway in **15/15** seeds (Bondi reproduced). 50/50 mixes: 0% bound, ~55% clear runaway flag.
3. **“New” signature:** **Nothing genuinely new and unexcluded.** Runaway, lensing sign-flip, and cosmologically bulk runaway are already in the literature; Alpha-g (2023) excludes antimatter-as-negative-g; galactic-scale runaway is excluded by Hubble flow (Socas-Navarro 2019).
4. **Phase 2 (QPU):** **Not justified for physics discovery.** A QPU run would only simulate a model we already solve classically. Optional tiny Hamiltonian below is for algorithm benchmarking only — **not** evidence negative mass exists. **Do not submit.**

---

## 1. Derivations — label: derived (+ literature where noted)

### Newtonian WEP (m_inertial = m_passive = m_active = m signed)
Acceleration of body i:
\[
\mathbf{a}_i = -\sum_{j\neq i} G\, m_j\, \frac{\mathbf{x}_i-\mathbf{x}_j}{(r_{ij}^2+\varepsilon^2)^{3/2}}
\]
Own mass cancels (Galileo), including sign. Bondi rule: **positive active mass attracts all; negative active mass repels all.**

| m1 | m2 | behaviour (unit separation) | 
| -- | -- | --------------------------- |
| + | + | attract (closing) |
| − | − | repel (separating) |
| + | − | **Bondi runaway** (both accelerate same way) |
| − | + | **Bondi runaway** |

**Conservation (derived):** F_ij = −F_ji still, so P=Σ m_i v_i conserved.  
E = Σ ½ m_i v_i² − Σ_{i<j} G m_i m_j / r_ij formally conserved; T can be negative when m_i<0.

**Non-WEP splits:** break action–reaction unless carefully paired. This lab’s N-body uses WEP only. Alpha-g constrains antimatter’s *passive* response to Earth as positive (falls down).

### GR / energy conditions — label: literature / derived
- Newtonian limit: ∇²Φ = 4πGρ with signed ρ.
- ρ<0: **violates WEC**; dust also violates NEC/SEC/DEC.
- Schwarzschild M<0: f=1+2G|M|/(c²r)>1 ∀r>0 → **no horizon, naked singularity, repulsive** for + test particles.

Artifacts: `results/derivation.json`, `code/derive_signed_mass.py`.

---

## 2. N-body search — label: numerical

**Setup (disclosed deviations from PREREG):** T_DYN_MULT=50 (prereg 200); SEEDS=15 (prereg 20); virialized ICs when M_tot>0 and W<0; vectorized forces; EPS=0.08; runaway = +/− group co-acceleration metric. Partial slower v1 kept as `nbody_raw_partial_v1.jsonl`.

**Integrator checks:** N=2 median energy error tiny (~1e-6 for ±); momentum conserved to machine noise on P_norm. Larger-N close encounters inflate e_rel_max — disclosed limitation, does not flip the qualitative null.

### Headline rates (75 runs per mix; N∈{2,4,8,16,32})

| Mix | frac bound | frac “stable” (bound∧lyap) | frac runaway flag |
| --- | ---------- | --------------------------- | ----------------- |
| all_pos | **0.20** | 0.013 | 0.00 |
| half_half | **0.00** | 0.00 | **0.55** |
| one_neg | 0.013 | 0.00 | 0.19 |
| pair_in_sea | 0.013 | 0.00 | 0.19 |

**Bondi N=2 half_half:** runaway **15/15**, bound 0/15, 〈|v₊|〉≈12 code units.  
**all_pos N=2:** bound **15/15** (control works for Kepler pairs).  
Higher-N all_pos often evaporates from random virialized Plummer-like ICs (chaos; lyap rarely “ok”) — so “stable” bar is strict; **even on the looser “bound” metric, mixed-sign never beats all_pos.**

**H0 vs H1:** **H0 supported.** No Lyapunov-stable mixed-sign advantage. Connections to Farnes: bulk ± mixtures do not form long-lived bound structures here; consistent with critique literature, not a new claim.

Artifacts: `results/nbody_raw.jsonl`, `results/nbody_summary.json`, `code/nbody_signed.py`.

---

## 3. Signature hunt — honesty table

| Candidate | Verdict | Label |
| --------- | ------- | ----- |
| ± runaway acceleration | **Already known** (Bondi 1957); reproduced numerically here | literature + numerical |
| Negative-mass lensing (divergence / demagnification) | **Already known** theoretically; no detection; populations constrained by surveys | literature / speculation (bounds) |
| Cosmological bulk runaway of galaxies | **Already excluded** (Hubble–Lemaître; Socas-Navarro 2019) | literature |
| Antimatter falls up | **Excluded** by Alpha-g 2023 (a≈0.75±0.13±0.16 g, DOWN) | literature (experiment) |
| Stable mixed-sign N-body islands | **Not found** in this search | numerical (null) |

**No measurable signature found that is simultaneously derived, not already known, and not already excluded.**

---

## 4. Phase 2 (QPU) — recommendation: **skip for discovery**

Honest framing: any quantum simulation of signed-mass dynamics tests **whether the hardware approximates the model**, not whether negative mass exists in nature. Classical N-body and analytic Bondi already cover Phase 1’s questions. **No IBM job submitted.**

If someone still wants a tiny algorithm-benchmark (optional, not recommended for science claims):

- **Model:** 1D two-site “Bondi toy” — discretize relative coordinate of a ±m pair with truncated harmonic soft-core; map to a spin/boson Hamiltonian, or a 2-qubit effective model of runaway vs bound amplitude.
- **Concrete few-qubit sketch (toy, not gravity):**  
  H = ω Z₁ + ω Z₂ + J (X₁X₂) with J chosen so classical equations match a linearized ± interaction; or a 4-level truncation of the relative-motion Schrödinger equation for V(x)=+G m²/√(x²+ε²) (repulsive channel).  
- **Qubits:** 2–4.  
- **Shots/depth:** ~2–5 s QPU estimated on ibm_brisbane-class (1–2 circuits × a few thousand shots × small depth), **well under** any 90 s reserve — but **still not worth it** for physics.
- **What a nonzero result would mean:** “hardware reproduced the toy model within error bars,” **not** “negative mass is real.”

---

## 5. What we did *not* claim
- We did not claim a breakthrough, a lab recipe for negative mass, or a dark-fluid vindication of Farnes 2018.
- We did not spend QPU time.
- We did not treat antimatter as negative gravitational mass (Alpha-g forbids that story).

## Files
```
/workspace/physics/negmass/
  PREREG.md
  RESULTS.md
  lit_notes/BASELINE.md
  code/derive_signed_mass.py
  code/nbody_signed.py
  results/derivation.json
  results/nbody_raw.jsonl
  results/nbody_raw_partial_v1.jsonl
  results/nbody_summary.json
  results/phase1_results.json
  results/SHA256SUMS.txt
```

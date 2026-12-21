# Honest test of the nitrogenase / 'nitrogenous' claim

**When:** 2026-11-05 ~7:49 AM America/New_York  
**QPU used for this test:** **0 s** (local PySCF + Aer only — no QPU submitted)

## Where it lives
- **No dedicated GitHub repo** under `Cyberisthename` named nitrogen / nitrogenous / nitrogenase (API search: 0 hits).
- Artifacts are in the chatbot tree:  
  `chatbot/New folder/nitrogenase_qudit_simulator.py` + `NITROGENASE_QUDIT_REPORT.md` (+ JSON seeds).

## Core claim
Ququart (d=4) FBSC “simulation” of FeMo-co finds an energy barrier **~97 kJ/mol** and a synthetic **V-Fe-S** catalyst at **~78 kJ/mol** that is **ambient-viable** at 298 K / 1 atm.

## What the code actually does
Builds a small complex array via `FractalBraidSeedCompressor`, defines “coherence”, “braid protection”, and a **41.02 Hz bio-resonance** as numpy heuristics, then maps those scalars through algebraic formulas into kJ/mol.  
Hilbert-dimension banners (e.g. 4^(16)) are labels, not spaces that were diagonalized.  
**No molecular Hamiltonian, no DFT, no VQE, no lab validation.**

## Does the claim look plausible?
| Lens | Verdict |
| --- | --- |
| Chemistry / catalyst discovery | **No** — kJ/mol figures are surrogates, not electronic-structure energies |
| Creative coding / seed-compression demo | **Yes** — runs, reproducible from the 3-seed |

Real N≡N bond dissociation is **~941 kJ/mol**. Biological nitrogenase is an ATP-driven multi-step PESs; a single ~78 kJ/mol “ambient V-Fe-S” number from a seed compressor is not a computed reaction barrier.

## What this honest simulation shows
### Classical PySCF (N2, STO-3G dissociation grid)
| Method | rough De (E(r=2.5Å)−Emin) |
| --- | ---: |
| HF | ~2309 kJ/mol |
| CCSD | ~1647 kJ/mol |
| CASCI (6e,6o) | ~553 kJ/mol |
| Experiment (anchor) | **~941 kJ/mol** |

STO-3G is crude (numbers disagree with experiment); still, none of this reproduces or supports the FBSC 78 kJ/mol catalyst claim.

### Aer quantum pipeline
| System | Result |
| --- | --- |
| **H2** STO-3G, parity map, **2 qubits**, UCCSD VQE vs exact | Δ ≈ **4.5×10⁻¹⁰ Ha** (~10⁻⁶ kJ/mol) — **PASS** |
| **N2** freeze-core + tiny (4e,4o) active space | Exact NumPy ground state on **6 qubits**; VQE skipped (too slow / not needed for claim test) |
| FeMoco-scale | Literature active spaces ~(54e,54o) → **O(100) qubits** — not open-plan feasible |

Artifacts: `honest` scripts + `vqe_fast_results.json` under `/workspace/ibmq/nitrogenase_honest/`.

## Proposed QPU plan (NOT submitted)
- **Do not** burn QPU time to “validate nitrogenase” — local Aer already matches exact on the Hamiltonians we can map; hardware would only add noise and still would not touch FeMoco.
- Optional educational H2 noise demo on `ibm_fez` (fixed ansatz energy batch): **~8–20 s**. Short hardware VQE loop: **~60–150 s** (not recommended on open plan).
- **Needs your explicit go** before any submit.
- A real claim-level test would need a published FeMoco / V-Fe-S active-space Hamiltonian + classical CASSCF/DMRG baseline first — research-lab scale.

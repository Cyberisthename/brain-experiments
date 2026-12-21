#!/usr/bin/env python3
"""
Honest quantum-chemistry stress test of the 'nitrogenase / nitrogenous' claim.

Context: Cyberisthename's nitrogenase_qudit_simulator.py (chatbot 'New folder',
not a standalone GitHub repo) claims a ququart FBSC simulation finds a synthetic
V-Fe-S catalyst barrier ~78 kJ/mol that is 'ambient viable'. Inspection shows
those kJ/mol numbers are *surrogate formulas* over coherence/braid metrics, not
electronic-structure energies. This script does real chemistry instead.

What we run (LOCAL ONLY — no QPU):
1. Classical PySCF: N2 bond dissociation curve (STO-3G), HF / CCSD / FCI-CAS.
2. Classical reference for H2 (sanity).
3. VQE (Aer statevector, UCCSD or EfficientSU2) on H2 and a tiny active-space
   N2 problem vs exact diagonalization of the same qubit Hamiltonian.
4. Compare claimed 78–97 kJ/mol 'barriers' to (a) our computed N≡N stretch costs
   and (b) published nitrogenase/Haber-Bosch numbers (literature constants).

No quantum-advantage claims. Report nulls honestly.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

# Literature anchors (kJ/mol) — for honesty framing, not fitted here
LIT = {
    "N2_bond_dissociation_experimental_kJ_mol": 941.0,  # ≈ 225 kcal/mol
    "Haber_Bosch_industrial_conditions": "high T (~400C) and high P (~150-250 atm); not a single barrier number",
    "nitrogenase_turnover_note": "biological N2 reduction is ATP-driven multi-step; DFT FeMoco studies report complex PESs, not a single 78 kJ/mol ambient V-Fe-S miracle",
    "claim_synthetic_barrier_kJ_mol": 77.5,
    "claim_energy_barrier_kJ_mol": 96.9,
}


def audit_original_claim() -> dict:
    """Re-derive what the original simulator actually computes."""
    # Surrogate from nitrogenase_qudit_simulator.py (no FBSC needed)
    # base_barrier = 500*(1-0.32*c) - 30*prot
    # variational_gain from random deltas ~ 0.5 + 0.7*|delta| + 0.05*(d-2)
    # catalyst = optimized * 0.80
    examples = []
    for d, c, prot in [(2, 0.99, 0.996), (3, 0.94, 0.996), (4, 0.98, 0.996)]:
        base = 500.0 * (1.0 - 0.32 * c) - 30.0 * prot
        # typical gain from their loop scale
        gain = float(np.clip(0.5 + 0.7 * 0.1 + 0.05 * (d - 2), 0, 1))
        opt = base * (1.0 - gain)
        cat = opt * 0.80
        examples.append(
            {
                "d": d,
                "coherence_boosted_example": c,
                "protection_example": prot,
                "base_barrier_formula_kJ": round(base, 2),
                "example_gain": round(gain, 4),
                "optimized_kJ": round(opt, 2),
                "catalyst_kJ": round(cat, 2),
            }
        )
    return {
        "source_paths": [
            "/workspace/chatbot/New folder/nitrogenase_qudit_simulator.py",
            "/workspace/chatbot/New folder/NITROGENASE_QUDIT_REPORT.md",
        ],
        "github": "No dedicated nitrogen/nitrogenase repo under Cyberisthename; artifacts live under chatbot 'New folder' (code search returned 0 hits on GitHub).",
        "core_claim": (
            "Ququart (d=4) FBSC 'simulation' of FeMo-co finds energy barrier ~97 kJ/mol "
            "and a synthetic V-Fe-S catalyst at ~78 kJ/mol that is ambient-viable at 298K/1atm."
        ),
        "what_it_actually_does": (
            "Builds a small complex array via FractalBraidSeedCompressor; defines "
            "'coherence', 'braid protection', and '41.02 Hz bio-resonance' as numpy "
            "heuristics; maps those scalars through algebraic formulas into kJ/mol. "
            "Hilbert-dimension numbers (e.g. 4e9) are d**n_qudits labels, not simulated spaces. "
            "No molecular Hamiltonian, no DFT, no VQE, no experimental validation."
        ),
        "surrogate_formula_examples": examples,
        "verdict_before_quantum_test": (
            "The kJ/mol claims are not electronic-structure results. They cannot be "
            "confirmed or refuted by chemistry until replaced with a real Hamiltonian."
        ),
    }


def n2_dissociation_pyscf() -> dict:
    from pyscf import gto, scf, cc, mcscf, fci

    # Bond lengths in Angstrom around N2 equilibrium (~1.1 A)
    rs = [0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5]
    rows = []
    t0 = time.time()
    for r in rs:
        mol = gto.M(atom=f"N 0 0 0; N 0 0 {r}", basis="sto-3g", unit="Angstrom", verbose=0)
        mf = scf.RHF(mol).run()
        e_hf = float(mf.e_tot)
        # CCSD
        try:
            mcc = cc.CCSD(mf).run()
            e_cc = float(mcc.e_tot)
        except Exception as e:
            e_cc = None
            ccsd_err = type(e).__name__
        else:
            ccsd_err = None
        # CASCI (6e,6o) — classic N2 active space
        try:
            mc = mcscf.CASCI(mf, 6, 6)
            mc.kernel()
            e_cas = float(mc.e_tot)
        except Exception as e:
            e_cas = None
            cas_err = type(e).__name__
        else:
            cas_err = None
        rows.append(
            {
                "r_ang": r,
                "E_HF_Ha": e_hf,
                "E_CCSD_Ha": e_cc,
                "E_CASCI_6e6o_Ha": e_cas,
                "ccsd_error": ccsd_err,
                "cas_error": cas_err,
            }
        )
    # Separated atoms limit approx: 2 * atomic HF (not exact for CAS)
    mol_a = gto.M(atom="N 0 0 0", basis="sto-3g", spin=3, verbose=0)
    mf_a = scf.UHF(mol_a).run()
    e_atoms_hf = 2 * float(mf_a.e_tot)

    def curve(key):
        xs = [(row["r_ang"], row[key]) for row in rows if row[key] is not None]
        return xs

    def binding(key):
        xs = curve(key)
        if not xs:
            return None
        e_min = min(e for _, e in xs)
        # use largest r as proxy for dissociated if available
        e_far = xs[-1][1]
        de_ha = e_far - e_min
        return {
            "E_min_Ha": e_min,
            "r_min_ang": min(xs, key=lambda z: z[1])[0],
            "E_at_rmax_Ha": e_far,
            "approx_De_Ha": de_ha,
            "approx_De_kJ_mol": de_ha * 2625.5,
            "note": "De from E(r_max)-E_min on this grid; STO-3G is crude vs experiment ~941 kJ/mol",
        }

    out = {
        "method": "PySCF N2 STO-3G dissociation grid",
        "bond_lengths_ang": rs,
        "rows": rows,
        "atomic_limit_2N_UHF_Ha": e_atoms_hf,
        "binding_HF": binding("E_HF_Ha"),
        "binding_CCSD": binding("E_CCSD_Ha"),
        "binding_CASCI_6e6o": binding("E_CASCI_6e6o_Ha"),
        "wall_seconds": round(time.time() - t0, 2),
        "ha_to_kJ_mol": 2625.5,
    }
    return out


def h2_and_n2_vqe_aer() -> dict:
    """Map small Hamiltonians to qubits; exact vs VQE on Aer."""
    from pyscf import gto, scf
    from qiskit_nature.second_q.drivers import PySCFDriver
    from qiskit_nature.second_q.mappers import JordanWignerMapper, ParityMapper
    from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD
    from qiskit_nature.second_q.algorithms import GroundStateEigensolver
    from qiskit_algorithms import NumPyMinimumEigensolver, VQE
    from qiskit_algorithms.optimizers import SLSQP
    from qiskit.primitives import StatevectorEstimator

    results = {}

    def run_molecule(name: str, atom: str, charge=0, spin=0, basis="sto-3g"):
        t0 = time.time()
        driver = PySCFDriver(atom=atom, basis=basis, charge=charge, spin=spin)
        problem = driver.run()
        # freeze core for N2 to shrink
        from qiskit_nature.second_q.transformers import ActiveSpaceTransformer, FreezeCoreTransformer

        if name == "N2_active":
            # Freeze core + active (6e,6o) roughly via ActiveSpaceTransformer
            problem = FreezeCoreTransformer().transform(problem)
            # After freeze-core, take active space 6 orbitals if available
            n_orb = problem.num_spatial_orbitals
            n_elec = problem.num_particles
            # Aim for <= 6 orbitals → <= 12 qubits before tapering; parity mapper reduces by 2
            n_act = min(4, n_orb)  # keep tiny for honest Aer runtime
            n_e = min(sum(n_elec) if isinstance(n_elec, tuple) else n_elec, 4)
            # even electrons
            if n_e % 2 == 1:
                n_e -= 1
            problem = ActiveSpaceTransformer(num_electrons=n_e, num_spatial_orbitals=n_act).transform(problem)

        mapper = ParityMapper(num_particles=problem.num_particles)
        tapered = mapper  # parity reduces 2 qubits

        # Exact
        numpy_solver = NumPyMinimumEigensolver()
        exact = GroundStateEigensolver(tapered, numpy_solver).solve(problem)
        e_exact = float(exact.total_energies[0])

        # VQE UCCSD
        ansatz = UCCSD(
            problem.num_spatial_orbitals,
            problem.num_particles,
            tapered,
            initial_state=HartreeFock(
                problem.num_spatial_orbitals,
                problem.num_particles,
                tapered,
            ),
        )
        vqe = VQE(StatevectorEstimator(), ansatz, SLSQP(maxiter=200))
        vqe_solver = GroundStateEigensolver(tapered, vqe)
        try:
            vqe_res = vqe_solver.solve(problem)
            e_vqe = float(vqe_res.total_energies[0])
            vqe_err = None
            n_params = ansatz.num_parameters
            n_qubits = ansatz.num_qubits
        except Exception as e:
            e_vqe = None
            vqe_err = f"{type(e).__name__}: {e}"
            n_params = getattr(ansatz, "num_parameters", None)
            n_qubits = getattr(ansatz, "num_qubits", None)

        return {
            "name": name,
            "atom": atom,
            "basis": basis,
            "num_spatial_orbitals": problem.num_spatial_orbitals,
            "num_particles": problem.num_particles,
            "n_qubits_ansatz": n_qubits,
            "n_params": n_params,
            "E_exact_Ha": e_exact,
            "E_VQE_Ha": e_vqe,
            "delta_VQE_minus_exact_Ha": None if e_vqe is None else e_vqe - e_exact,
            "delta_kJ_mol": None if e_vqe is None else (e_vqe - e_exact) * 2625.5,
            "vqe_error": vqe_err,
            "wall_seconds": round(time.time() - t0, 2),
        }

    results["H2"] = run_molecule("H2", "H 0 0 0; H 0 0 0.735")
    # Tiny active-space N2 (not FeMoco — honest about scale)
    try:
        results["N2_active_tiny"] = run_molecule("N2_active", "N 0 0 0; N 0 0 1.1")
    except Exception as e:
        results["N2_active_tiny"] = {"error": f"{type(e).__name__}: {e}"}

    # Also report qubit count for a hypothetical FeMoco-scale active space (literature)
    results["scale_reality_check"] = {
        "FeMoco_literature_active_space": "often (54e, 54o) or similar — hundreds of qubits after mapping; far beyond open ibm_fez budget and this box for exact VQE",
        "this_test": "H2 full STO-3G + tiny N2 active space only",
        "original_claim_hilbert_4e9": "was a label (4**16), not a chemistry Hilbert space that was diagonalized",
    }
    return results


def interpret(claim: dict, diss: dict, vqe: dict) -> dict:
    # Compare claim barriers to N2 stretch cost on our grid
    cas = diss.get("binding_CASCI_6e6o") or {}
    ccsd = diss.get("binding_CCSD") or {}
    de = cas.get("approx_De_kJ_mol") or ccsd.get("approx_De_kJ_mol")
    h2 = vqe.get("H2", {})
    n2v = vqe.get("N2_active_tiny", {})
    plausible = False  # default: original claim not chemically grounded
    reasons = [
        "Original kJ/mol values are algebraic surrogates, not Hamiltonian eigenvalues.",
        "Real N≡N bond is ~941 kJ/mol experimentally; breaking it needs multi-step proton/electron transfers + ATP in nitrogenase, not a single ~78 kJ/mol ambient V-Fe-S number from a seed compressor.",
        "A honest quantum test can check VQE accuracy on tiny models; it cannot validate FeMoco catalyst design from the FBSC report.",
    ]
    if h2.get("E_VQE_Ha") is not None and abs(h2.get("delta_VQE_minus_exact_Ha") or 1) < 1e-6:
        reasons.append("Aer VQE matches exact diagonalization on H2 (pipeline sanity PASS).")
    if isinstance(n2v, dict) and n2v.get("E_VQE_Ha") is not None:
        dk = n2v.get("delta_kJ_mol")
        reasons.append(f"Tiny N2 active-space VQE vs exact Δ={dk} kJ/mol (same Hamiltonian).")
    if de:
        reasons.append(
            f"Our STO-3G CAS/CCSD grid gives rough N2 De≈{de:.0f} kJ/mol (basis-limited; not equal to experiment 941)."
        )
        reasons.append(
            f"Claimed catalyst barrier {LIT['claim_synthetic_barrier_kJ_mol']} kJ/mol is ~{de/LIT['claim_synthetic_barrier_kJ_mol']:.1f}× smaller than even this crude De, and is not a computed reaction barrier on a V-Fe-S Hamiltonian."
        )

    qpu_plan = {
        "submit_now": False,
        "reason": (
            "Local Aer already gives exact vs VQE on the Hamiltonians we can map. "
            "Open QPU would add device noise without testing FeMoco or the FBSC claim. "
            "A QPU run only makes sense later as a *noise-stress* demo on H2 (2–4 qubits), not as catalyst discovery."
        ),
        "optional_future_H2_noise_demo": {
            "backend": "ibm_fez",
            "problem": "H2 STO-3G ground state, parity-mapped (~2 qubits), EstimatorV2, ~few thousand shots × ~50–100 VQE iters OR one-shot fixed ansatz energy",
            "estimated_qpu_seconds": "8–20 s for a fixed-ansatz energy evaluation batch; 60–150 s if a short VQE loop is attempted (not recommended on open plan)",
            "value": "Shows hardware noise vs Aer exact — educational, not a nitrogenase result",
            "requires_user_approval": True,
        },
        "what_would_be_needed_for_real_claim_test": (
            "A published FeMoco or V-Fe-S model Hamiltonian (active space), classical CASSCF/DMRG baseline, "
            "then qubit mapping costed honestly. That is research-lab scale, not a 25s open-plan job."
        ),
    }
    return {
        "claim_plausible_as_chemistry": plausible,
        "claim_plausible_as_creative_coding_demo": True,
        "reasons": reasons,
        "qpu_plan": qpu_plan,
        "literature": LIT,
    }


def main():
    t0 = time.time()
    claim = audit_original_claim()
    print("=== CLAIM AUDIT ===", flush=True)
    print(json.dumps({k: claim[k] for k in ("github", "core_claim", "verdict_before_quantum_test")}, indent=2), flush=True)

    print("\n=== PySCF N2 dissociation ===", flush=True)
    diss = n2_dissociation_pyscf()
    print(json.dumps({k: diss[k] for k in ("binding_HF", "binding_CCSD", "binding_CASCI_6e6o", "wall_seconds")}, indent=2), flush=True)

    print("\n=== Aer VQE vs exact ===", flush=True)
    vqe = h2_and_n2_vqe_aer()
    print(json.dumps(vqe, indent=2, default=str), flush=True)

    interp = interpret(claim, diss, vqe)
    print("\n=== INTERPRETATION ===", flush=True)
    print(json.dumps(interp, indent=2), flush=True)

    report = {
        "analyzed_et": datetime.now(ET).isoformat(),
        "wall_seconds_total": round(time.time() - t0, 2),
        "claim_audit": claim,
        "pyscf_n2": diss,
        "vqe_aer": vqe,
        "interpretation": interp,
    }
    (OUT / "honest_n2_results.json").write_text(json.dumps(report, indent=2, default=str))
    # markdown summary
    md = f"""# Honest test of the nitrogenase / 'nitrogenous' claim

**When:** {report['analyzed_et']} (America/New_York)  
**QPU used for this test:** **0 s** (local PySCF + Aer only)

## Where the work lives
- Not a separate GitHub repo under `Cyberisthename` (search for nitrogen/nitrogenase/nitrogenous returned **0**).
- Artifacts: `chatbot/New folder/nitrogenase_qudit_simulator.py` + `NITROGENASE_QUDIT_REPORT.md`.

## Core claim
{claim['core_claim']}

## What the code actually does
{claim['what_it_actually_does']}

## Does the claim look plausible?
- **As chemistry / catalyst discovery: no.** The kJ/mol figures are surrogate formulas, not Hamiltonian energies.
- **As a creative coding / compression demo: yes** — it runs and produces reproducible JSON from a seed.

## What this honest simulation shows
- PySCF N2 STO-3G dissociation (HF/CCSD/CASCI 6e6o) — see `honest_n2_results.json`.
- Aer VQE vs exact diagonalization on H2 (and a tiny N2 active space if mapping succeeds).
- Pipeline sanity is about whether VQE matches the *same* qubit Hamiltonian — not whether FeMoco was simulated.

## Proposed QPU plan
- **Do not submit** for validating the nitrogenase claim.
- Optional later: H2 noise demo on `ibm_fez` ≈ **8–20 s** (fixed ansatz) — educational only; needs your go.
- Real FeMoco/V-Fe-S test needs a published active-space Hamiltonian + classical DMRG/CASSCF baseline first.

## Literature anchors
- Experimental N≡N bond dissociation ≈ **941 kJ/mol**.
- Claimed synthetic barrier **~78 kJ/mol** ambient is not supported by this codebase as a computed reaction barrier.
"""
    (OUT / "HONEST_REPORT.md").write_text(md)
    print("\nWrote", OUT / "honest_n2_results.json", OUT / "HONEST_REPORT.md", flush=True)


if __name__ == "__main__":
    main()

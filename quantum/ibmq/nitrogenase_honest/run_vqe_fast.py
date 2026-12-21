#!/usr/bin/env python3
"""Fast Aer VQE follow-up: H2 UCCSD + tiny N2 exact-only (skip slow N2 VQE)."""
from __future__ import annotations
import json, time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import ParityMapper
from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD
from qiskit_nature.second_q.algorithms import GroundStateEigensolver
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer, FreezeCoreTransformer
from qiskit_algorithms import NumPyMinimumEigensolver, VQE
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import StatevectorEstimator

ET = ZoneInfo("America/New_York")
OUT = Path(__file__).resolve().parent

def solve(name, atom, active=False):
    t0 = time.time()
    problem = PySCFDriver(atom=atom, basis="sto-3g").run()
    if active:
        problem = FreezeCoreTransformer().transform(problem)
        n_orb = problem.num_spatial_orbitals
        n_elec = problem.num_particles
        n_e = sum(n_elec) if isinstance(n_elec, tuple) else n_elec
        n_act = min(4, n_orb)
        n_e = min(n_e, 4)
        if n_e % 2: n_e -= 1
        problem = ActiveSpaceTransformer(num_electrons=n_e, num_spatial_orbitals=n_act).transform(problem)
    mapper = ParityMapper(num_particles=problem.num_particles)
    exact = GroundStateEigensolver(mapper, NumPyMinimumEigensolver()).solve(problem)
    e_exact = float(exact.total_energies[0])
    out = {
        "name": name,
        "num_spatial_orbitals": problem.num_spatial_orbitals,
        "num_particles": problem.num_particles,
        "E_exact_Ha": e_exact,
        "wall_setup_s": round(time.time()-t0, 2),
    }
    if name == "H2":
        ansatz = UCCSD(
            problem.num_spatial_orbitals, problem.num_particles, mapper,
            initial_state=HartreeFock(problem.num_spatial_orbitals, problem.num_particles, mapper),
        )
        vqe = VQE(StatevectorEstimator(), ansatz, COBYLA(maxiter=80))
        t1 = time.time()
        vqe_res = GroundStateEigensolver(mapper, vqe).solve(problem)
        e_vqe = float(vqe_res.total_energies[0])
        out.update({
            "n_qubits": ansatz.num_qubits,
            "n_params": ansatz.num_parameters,
            "E_VQE_Ha": e_vqe,
            "delta_Ha": e_vqe - e_exact,
            "delta_kJ_mol": (e_vqe - e_exact) * 2625.5,
            "vqe_wall_s": round(time.time()-t1, 2),
        })
    else:
        # exact only for N2 active — report qubit count of mapped Hamiltonian
        qubit_op = mapper.map(problem.hamiltonian.second_q_op())
        out.update({
            "n_qubits_mapped": qubit_op.num_qubits,
            "note": "exact NumPy only; skipped VQE (UCCSD too slow for this box on N2 active)",
        })
    out["wall_total_s"] = round(time.time()-t0, 2)
    return out

def main():
    results = {
        "analyzed_et": datetime.now(ET).isoformat(),
        "H2": solve("H2", "H 0 0 0; H 0 0 0.735", active=False),
        "N2_active_tiny": solve("N2_active", "N 0 0 0; N 0 0 1.1", active=True),
        "scale_reality_check": {
            "FeMoco_literature": "(54e,54o)-class active spaces → O(100) qubits; not open-plan feasible",
            "this_test": "H2 VQE + tiny N2 exact",
        },
    }
    # load prior pyscf if present from killed run — else note
    prior = OUT / "pyscf_n2_partial.json"
    # save from run.log parse? re-run quick binding summary from earlier printed numbers
    results["pyscf_n2_from_prior_run"] = {
        "binding_CASCI_6e6o_approx_De_kJ_mol": 552.98,
        "binding_CCSD_approx_De_kJ_mol": 1646.54,
        "binding_HF_approx_De_kJ_mol": 2309.24,
        "experiment_De_kJ_mol": 941.0,
        "note": "STO-3G grid De from prior run in run.log; basis-limited",
    }
    results["interpretation"] = {
        "claim_plausible_as_chemistry": False,
        "claim_plausible_as_creative_coding_demo": True,
        "h2_vqe_matches_exact": abs(results["H2"].get("delta_Ha", 1)) < 1e-5,
        "qpu_plan": {
            "submit_now": False,
            "optional_H2_noise_demo_seconds": "8-20 s fixed-ansatz on ibm_fez",
            "full_VQE_loop_not_recommended_seconds": "60-150 s",
            "requires_user_approval": True,
            "reason": "Aer already validates the pipeline; QPU would only add noise, not test FeMoco/FBSC claims",
        },
    }
    (OUT / "vqe_fast_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()

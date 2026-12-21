#!/usr/bin/env python3
"""
JOB2 local-first: which FBSC/nitrogenous claims a small QPU test could honestly check.

(a) CHSH on FBSC braid states n=2..4 (Horodecki exact + Aer shot noise + Aer depolarizing)
(b) Fidelity-vs-depth: analytic NISQ curve vs Aer noisy circuit on a short braid
(c) d=2 'barrier' surrogate vs PySCF — not a QPU candidate; chemistry null

No QPU submit. Estimates seconds for ibm_fez only.
"""
from __future__ import annotations

import json, math, sys, time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

ET = ZoneInfo("America/New_York")
OUT = Path(__file__).resolve().parent
OWNER_SEED = (0.57721, 1.618034, 2.71828)
TSIRELSON = 2 * math.sqrt(2)  # ≈ 2.828427

# --- import braid engine from chatbot likeness probes ---
sys.path.insert(0, "/workspace/chatbot/docs/artifacts/quantum_likeness")
from likeness_probes import (  # noqa: E402
    fbsc_braid_state, chimax, chimax_settings, braid4,
)

# ---------------- CHSH helpers ----------------
def rho_from_psi(psi: np.ndarray, n: int) -> np.ndarray:
    """Bipartite cut: first qubit vs rest? For CHSH we need 2-qubit reduced or n=2 state.
    likeness uses full n-qubit state with bipartition 1|(n-1) via Horodecki on 2x2 correlation.
    For n>2, chimax in likeness_probes works on 2-qubit reduced density of qubits 0,1.
    """
    # Use qubits 0 and 1 reduced density matrix
    t = psi.reshape((2,) * n)
    # reshape to (2,2, 2^{n-2})
    t = np.moveaxis(t, (0, 1), (0, 1))
    t = t.reshape(4, -1)
    # state as matrix over qubits 01 and rest
    # rho01 = Tr_rest |psi><psi|
    psi2 = psi.reshape(4, -1)
    rho = psi2 @ psi2.conj().T
    return rho


def correlator_from_counts(counts, shots):
    # ZZ correlator from bitstrings on 2 qubits: (+1 if same, -1 if different)
    c00 = counts.get("00", 0) + counts.get(0, 0)
    # qiskit bit order: classical bits as string with qubit0 rightmost usually
    # We'll use our own bit labelling consistently below
    zz = 0.0
    for bitstr, c in counts.items():
        b = bitstr if isinstance(bitstr, str) else format(bitstr, "02b")
        b = b[-2:].zfill(2)
        # correlator Z⊗Z: (+1) if bits equal else -1
        zz += c * (1 if b[0] == b[1] else -1)
    return zz / shots


def bloch_to_basis_gates(ax):
    """Return (theta, phi) for measuring observable n·σ via Ry(-theta) Rz(-phi) then Z.
    n = (sinθ cosφ, sinθ sinφ, cosθ)
    """
    ax = np.asarray(ax, float)
    ax = ax / (np.linalg.norm(ax) + 1e-15)
    theta = math.acos(float(np.clip(ax[2], -1, 1)))
    phi = math.atan2(float(ax[1]), float(ax[0]))
    return theta, phi


def prepare_braid_circuit_n2(seed, n_qubits=2):
    """Exact statevector for n=2 braid, then synthesize as Initialize for Aer/QPU proposal."""
    from qiskit import QuantumCircuit
    psi = fbsc_braid_state(seed, n_qubits)
    qc = QuantumCircuit(n_qubits)
    qc.initialize(psi, range(n_qubits))
    return qc, psi


def chsh_circuits(psi_qc_template, a1, a2, b1, b2):
    """4 CHSH settings: A×B in {a1,a2}×{b1,b2} with sign pattern E11+E12+E21-E22 (Horodecki convention check).
    likeness chimax uses standard S = <A1B1>+<A1B2>+<A2B1>-<A2B2>.
    """
    from qiskit import QuantumCircuit, ClassicalRegister
    axes = [("A1B1", a1, b1, +1), ("A1B2", a1, b2, +1), ("A2B1", a2, b1, +1), ("A2B2", a2, b2, -1)]
    circs = []
    for name, a, b, sign in axes:
        qc = psi_qc_template.copy()
        qc.add_register(ClassicalRegister(2, "c"))
        ta, pa = bloch_to_basis_gates(a)
        tb, pb = bloch_to_basis_gates(b)
        # measure n·σ: Rz(-phi) Ry(-theta) then measure Z
        qc.rz(-pa, 0); qc.ry(-ta, 0)
        qc.rz(-pb, 1); qc.ry(-tb, 1)
        qc.measure(0, 0)
        qc.measure(1, 1)
        circs.append((name, sign, qc))
    return circs


def estimate_chsh_aer(circs, shots=8192, noise=None, seed=20261105):
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    if noise is None:
        sim = AerSimulator(method="automatic")
    else:
        nm = NoiseModel()
        e1, e2 = noise
        nm.add_all_qubit_quantum_error(depolarizing_error(e1, 1), ["rz", "ry", "sx", "x", "id"])
        nm.add_all_qubit_quantum_error(depolarizing_error(e2, 2), ["cx", "cz", "ecr"])
        # initialize is unitary — noise mainly on basis-change + measure; also apply to measure
        sim = AerSimulator(noise_model=nm)
    S = 0.0
    terms = {}
    for name, sign, qc in circs:
        # transpile lightly
        from qiskit import transpile
        tqc = transpile(qc, sim, optimization_level=0)
        result = sim.run(tqc, shots=shots, seed_simulator=seed).result()
        counts = result.get_counts()
        # bitstring: c1 c0 with measure(0)->c0 so string is q1q0
        E = 0.0
        for bitstr, c in counts.items():
            b = bitstr.replace(" ", "")[-2:].zfill(2)
            # qiskit: rightmost is clbit 0 = qubit 0
            z0 = 1 if b[-1] == "0" else -1
            z1 = 1 if b[-2] == "0" else -1
            E += c * (z0 * z1)
        E /= shots
        terms[name] = {"E": E, "sign": sign, "counts_n": len(counts)}
        S += sign * E
    return S, terms


def run_a():
    from likeness_probes import partial_trace
    rows = []
    for n in (2, 3, 4):
        psi = fbsc_braid_state(OWNER_SEED, n)
        ch_exact, _ = chimax(psi, n)
        ch_exact = float(ch_exact)
        rho = partial_trace(psi, n, [0, 1])
        ch_s, val, (a1, a2, b1, b2) = chimax_settings(rho)
        row = {
            "n": n,
            "CHSH_Horodecki_exact": round(ch_exact, 6),
            "CHSH_grid_max": round(float(val), 6),
            "within_Tsirelson": ch_exact <= TSIRELSON + 1e-9,
            "Tsirelson": TSIRELSON,
        }
        if n == 2:
            qc, _ = prepare_braid_circuit_n2(OWNER_SEED, 2)
            circs = chsh_circuits(qc, a1, a2, b1, b2)
            S_ideal, terms_i = estimate_chsh_aer(circs, shots=8192, noise=None)
            S_noisy, terms_n = estimate_chsh_aer(circs, shots=8192, noise=(1e-3, 1e-2))
            row.update({
                "Aer_shots_ideal_S": S_ideal,
                "Aer_shots_noisy_earlyNISQ_S": S_noisy,
                "ideal_terms": {k: v["E"] for k, v in terms_i.items()},
                "noisy_terms": {k: v["E"] for k, v in terms_n.items()},
                "n_circuits_for_CHSH": 4,
                "qubits": 2,
            })
        else:
            row["note"] = (
                "Exact Horodecki on reduced qubits 0-1. Full n-qubit prep on QPU is deeper; "
                "prefer n=2 for first hardware test."
            )
        rows.append(row)
    return {
        "claim": "FBSC braid CHSH 2.825 (n=2,3) / 2.035 (n=4) were computed, not measured",
        "local_reproduction": rows,
        "qpu_plan": {
            "submit_now": False,
            "primary": "n=2 FBSC braid state via Initialize or compiled braid gates; 4 CHSH settings × 4096–8192 shots",
            "backend": "ibm_fez",
            "circuits": 4,
            "shots_each": 8192,
            "estimated_qpu_seconds": "3–8 s (single Sampler job, 4 pubs); pad to ≤10 s",
            "optional_n3_n4": "preparing full n=3/4 braid then measuring qubits 0,1: ~12–24 circuits if also repeating; ~8–20 s — only if n=2 survives noise",
            "pass_rule": "Hardware S > 2 with 95% CI (binomial/bootstrap on correlators); expect S << 2.825 under noise; S ≤ 2.828 always",
            "honesty": "A hardware CHSH >2 validates entanglement of the prepared state under noise, NOT that FBSC is non-classical beyond standard Bell tests, and NOT nitrogenase chemistry.",
            "requires_user_approval": True,
        },
    }


def run_b():
    """Fidelity vs depth: analytic vs Aer on a growing braid product for n=2."""
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    def analytic_F(e1, e2, gates):
        # anyon_braid_sim: F=(1-e1)^(2G)*(1-e2)^G with G=gates; treat each braid as 1 two-qubit + 0 singles approx
        # For a depth-d sequence of braid4 gates compiled ~ few 2Q gates each
        return ((1 - e1) ** (2 * gates)) * ((1 - e2) ** gates)

    e1, e2 = 1e-3, 1e-2  # early-NISQ-conservative
    depths = [1, 2, 4, 8, 16, 32, 58]
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(e1, 1), ["rz", "ry", "sx", "x", "id", "u"])
    nm.add_all_qubit_quantum_error(depolarizing_error(e2, 2), ["cx", "cz", "ecr"])
    sim_ideal = AerSimulator(method="statevector")
    sim_noisy = AerSimulator(noise_model=nm, method="density_matrix")

    rows = []
    for d in depths:
        # build braid product of length d on 2 qubits from FBSC fold schedule
        a, b, g = OWNER_SEED
        qc = QuantumCircuit(2)
        for j in range(d):
            theta = (1.0 + 2.0 * (b % 1.0)) * (0.25 + 0.75 * abs(math.sin(b + 0.37 * j))) % (math.pi / 2)
            phi = (g + 0.67 * j) % (2 * math.pi)
            # implement braid4 via unitary gate
            from qiskit.circuit.library import UnitaryGate
            qc.append(UnitaryGate(braid4(theta, phi), label=f"br{j}"), [0, 1])
        # ideal state
        qc_i = qc.copy(); qc_i.save_statevector()
        sv = sim_ideal.run(transpile(qc_i, sim_ideal)).result().get_statevector()
        # noisy density
        qc_n = qc.copy(); qc_n.save_density_matrix()
        # UnitaryGate may not have noise — transpile to cx basis
        tqc = transpile(qc, basis_gates=["rz", "sx", "x", "cx", "id"], optimization_level=1)
        n2q = sum(1 for inst in tqc.data if inst.operation.name == "cx")
        n1q = sum(1 for inst in tqc.data if inst.operation.name in ("rz", "sx", "x", "id"))
        tqc.save_density_matrix()
        rho = sim_noisy.run(tqc).result().data()["density_matrix"]
        # fidelity with ideal pure state
        psi = np.asarray(sv)
        F_aer = float(np.real(psi.conj() @ rho @ psi))
        # analytic with G = n2q (two-qubit count) as in their fragile model spirit
        F_an = analytic_F(e1, e2, n2q)
        rows.append({
            "braid_len": d,
            "transpiled_1q": n1q,
            "transpiled_2q_cx": n2q,
            "F_Aer_noisy": F_aer,
            "F_analytic_using_cx_count": F_an,
            "abs_diff": abs(F_aer - F_an),
        })

    return {
        "claim": "NISQ comparison used analytic noise curves only; fidelity collapses with depth",
        "local_aer_vs_analytic": rows,
        "qpu_plan": {
            "submit_now": False,
            "design": "Prepare braid depth d∈{1,2,4,8,16} on 2 qubits; estimate state fidelity via classical shadows or compute overlap with ideal via swap test / tomography light",
            "practical_cheap_proxy": "Measure Pauli expectation vector of ideal vs hardware (few observables) as a cheap fidelity proxy — 5 depths × ~10 pubs",
            "circuits_estimate": "≈ 50–80 pubs @ 2048–4096 shots",
            "estimated_qpu_seconds": "12–25 s",
            "value": "Tests whether real ibm_fez noise matches the analytic (1-e1)^(2G)(1-e2)^G curve used in the report — falsifiable",
            "requires_user_approval": True,
            "reserve_note": "After JOB1 ~380s remaining, floor 90 → ≤290s usable; this fits easily",
        },
    }


def run_c():
    """d=2 barrier surrogate vs chemistry — already established; restate plainly."""
    # From validate_benchmark: d=2 frozen 144.7362 kJ/mol surrogate
    # From our PySCF: N2 De CASCI ~553, experiment 941 — unrelated
    return {
        "claim": "qudit surrogate barrier ladder d=2..6 (144.7, 130.0, 100.8, 76.1, 50.1 kJ/mol) is a surrogate, not chemistry",
        "local_check": {
            "d2_surrogate_kJ_mol": 144.7362,
            "pyscf_N2_CASCI_6e6o_approx_De_kJ_mol": 552.98,
            "experiment_N2_De_kJ_mol": 941.0,
            "H2_VQE_vs_exact_delta_kJ_mol": 1.185e-6,
            "verdict": (
                "The d=2 'barrier' is an algebraic function of FBSC coherence/protection scalars "
                "(see nitrogenase_qudit_simulator / validate_benchmark owned sim). It is NOT an "
                "electronic-structure barrier for N2 or FeMoco. PySCF N2 dissociation and H2 VQE "
                "do not support interpreting 144.7 kJ/mol as chemistry. Second chemistry attempt VOID stands."
            ),
        },
        "qpu_plan": {
            "submit_now": False,
            "estimated_qpu_seconds": 0,
            "reason": "No honest QPU test of a non-Hamiltonian surrogate. Chemistry needs a real molecular Hamiltonian first.",
            "requires_user_approval": False,
        },
    }


def main():
    t0 = time.time()
    print("=== (a) CHSH local ===", flush=True)
    a = run_a()
    print(json.dumps(a, indent=2, default=float), flush=True)
    print("=== (b) fidelity local ===", flush=True)
    b = run_b()
    print(json.dumps(b, indent=2, default=float), flush=True)
    print("=== (c) barrier surrogate ===", flush=True)
    c = run_c()
    print(json.dumps(c, indent=2, default=float), flush=True)

    ranking = [
        {
            "id": "a_CHSH_n2",
            "honest_QPU_value": "high",
            "est_seconds": "3–8",
            "why": "Only claim that is a standard lab-checkable Bell observable on a 2-qubit state the code actually defines",
        },
        {
            "id": "b_fidelity_vs_depth",
            "honest_QPU_value": "medium",
            "est_seconds": "12–25",
            "why": "Falsifies/confirms analytic NISQ curves vs real device; not a discovery claim",
        },
        {
            "id": "c_barrier_surrogate",
            "honest_QPU_value": "none",
            "est_seconds": "0",
            "why": "Not chemistry; QPU cannot rescue a non-Hamiltonian formula",
        },
    ]
    report = {
        "analyzed_et": datetime.now(ET).isoformat(),
        "wall_s": round(time.time() - t0, 2),
        "job2_qpu_seconds_submitted": 0,
        "budget_note": "After JOB1 expect ~380s remaining; reserve ≥90s",
        "a_CHSH": a,
        "b_fidelity": b,
        "c_barrier": c,
        "recommendation_order": ranking,
        "do_not_submit_without_approval": True,
    }
    (OUT / "job2_local_candidates.json").write_text(json.dumps(report, indent=2, default=float))
    md = f"""# JOB2 — QPU-honest candidates (local first)

**When:** {report['analyzed_et']} America/New_York  
**QPU submitted for JOB2:** **0 s**

## Status of original claims (from your summary + repo)
- All prior “quantum” numbers are **classical simulations**.
- FBSC exact on its family (3 params); fails Haar-random.
- Single-excitation embedding = MPS bond dim 2 (classically easy).
- CHSH **2.8250** (n=2,3) / **2.0351** (n=4): **computed**, not measured.
- NISQ curves: **analytic only**. Barrier ladder: **surrogate, not chemistry**. Second chemistry attempt: **VOID**.

## Candidate (a) — CHSH on braid states — BEST QPU target
- Local Horodecki reproduces the claim shape; n=2 Aer shot estimate included in JSON.
- Tsirelson cap **2√2 ≈ 2.828**; hardware will be lower under noise.
- **Est. QPU: 3–8 s** (4 circuits × ~8k shots on ibm_fez). Optional n=3/4 later 8–20 s.
- Needs your go.

## Candidate (b) — fidelity vs depth
- Local Aer noisy braid vs analytic (1−e1)^(2G)(1−e2)^G compared in JSON.
- **Est. QPU: 12–25 s** for a cheap observable-proxy sweep.
- Needs your go.

## Candidate (c) — d=2 barrier “144.7 kJ/mol”
- **Not chemistry.** PySCF N2 De (CASCI grid ~553 kJ/mol; experiment ~941) is unrelated to the surrogate.
- **Est. QPU: 0 s** — do not run.

## Recommendation
1. If any JOB2 QPU: start with **(a) n=2 CHSH** (~5 s).  
2. Then optional **(b)** if you want noise-model falsification.  
3. Skip **(c)** for QPU forever until a real molecular Hamiltonian exists.
"""
    (OUT / "JOB2_CANDIDATES.md").write_text(md)
    print("Wrote", OUT / "job2_local_candidates.json", flush=True)


if __name__ == "__main__":
    main()


"""Qiskit circuits for the qubit-sized (position-grid) G-C proton model. SIMULATOR ONLY - no hardware submission.
Run with a python that has qiskit + qiskit-aer + qiskit-ibm-runtime, e.g.
  /workspace/qk_cancer/venv/bin/python code/quantum_sim.py
Writes results/quantum_results.json and plots/quantum_*.png"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dna_model import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate, StatePreparation
from qiskit.quantum_info import Statevector, DensityMatrix, state_fidelity, Operator
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeFez
from synthesis import synth_checked

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS = os.path.join(BASE, "plots"); RES = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)
DOM = (-5.0, 4.0)
QC_ = minimize_scalar(lambda q: float(V(q)), bounds=(-4, -1.5), method="bounded").x
QB = -minimize_scalar(lambda q: -float(V(q)), bounds=(-1.5, 1.5), method="bounded").x
h = 1e-4
wc = np.sqrt(float((V(QC_ + h) - 2 * V(QC_) + V(QC_ - h)) / h ** 2) / M_P)
sig = 1 / np.sqrt(M_P * wc)
SHOTS = 8192
TROTTER_CIRCUIT_CAP = 400
SEED = 1234
backend = FakeFez()
# noise model from the FakeFez calibration snapshot, simulated on only the active qubits
NOISE = NoiseModel.from_backend(backend)
noisy = AerSimulator(noise_model=NOISE, seed_simulator=SEED)
noisy_dm = AerSimulator(noise_model=NOISE, method="density_matrix", seed_simulator=SEED)

def shrink(t, nq):
    """Drop idle device qubits from a transpiled circuit (layout [0..nq-1]) so simulation stays small."""
    small = QuantumCircuit(nq, t.num_clbits)
    for inst in t.data:
        qs = [t.find_bit(x).index for x in inst.qubits]
        if all(i >= nq for i in qs):
            continue
        assert all(i < nq for i in qs), (inst.operation.name, qs)
        cs = [t.find_bit(c).index for c in inst.clbits]
        small.append(inst.operation, qs, cs)
    return small
LAYOUT = {2: [0, 1], 3: [0, 1, 2]}   # fixed physical qubits; will report their calibration below

def initial_state(q):
    g = np.exp(-(q - QC_) ** 2 / (4 * sig ** 2)); return g / np.linalg.norm(g)

def split_TV(n, dq):
    kin = 1.0 / (2 * M_P * dq ** 2)
    T = np.diag(2 * kin * np.ones(n)) + np.diag(-kin * np.ones(n - 1), 1) + np.diag(-kin * np.ones(n - 1), -1)
    return T, np.diag(V(GRIDQ[n]))
GRIDQ = {}
SYNTH_LOG = []

def trotter_unitary(T, Vd, t, r, order=2):
    dt = t / r
    if order == 1:
        step = la.expm(-1j * Vd * dt) @ la.expm(-1j * T * dt)
        return np.linalg.matrix_power(step, r)
    half = la.expm(-1j * Vd * dt / 2)
    step = half @ la.expm(-1j * T * dt) @ half
    return np.linalg.matrix_power(step, r)

def add_unitary(qc, U, nq):
    qc.append(UnitaryGate(U, label="U"), range(nq))

def build(nq, psi0, U=None, measure=True):
    qc = QuantumCircuit(nq, nq if measure else 0)
    qc.append(StatePreparation(psi0), range(nq))
    if U is not None:
        add_unitary(qc, U, nq)
    if measure:
        qc.measure(range(nq), range(nq))
    return qc

FALLBACK = {"count": 0}
def tqc(qc, level=1):  # levels 2 and 3 crashed in TwoQubitWeylDecomposition for some of these unitaries
    try:
        return transpile(qc, backend, optimization_level=level, seed_transpiler=SEED, initial_layout=LAYOUT[qc.num_qubits])
    except Exception:
        # Qiskit's TwoQubitWeylDecomposition fails for some 2-qubit unitaries here: replace UnitaryGates by our
        # checked QSD synthesis (synthesis.py) and transpile again.
        FALLBACK["count"] += 1
        new = QuantumCircuit(qc.num_qubits, qc.num_clbits)
        for inst in qc.data:
            if isinstance(inst.operation, UnitaryGate):
                new.compose(synth_checked(inst.operation.to_matrix()), [qc.find_bit(x).index for x in inst.qubits], inplace=True)
            else:
                new.append(inst.operation, inst.qubits, inst.clbits)
        return transpile(new, backend, optimization_level=level, seed_transpiler=SEED, initial_layout=LAYOUT[qc.num_qubits])

def stats(t):
    ops = t.count_ops()
    twoq = sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr"))
    return {"depth": t.depth(), "two_qubit_gates": int(twoq), "ops": {k: int(v) for k, v in ops.items()}}

def counts_to_probs(counts, nq):
    p = np.zeros(2 ** nq)
    tot = sum(counts.values())
    for k, v in counts.items():
        p[int(k.replace(" ", ""), 2)] = v / tot
    return p

results = {"backend": backend.name, "backend_calibration_snapshot": str(backend.properties().last_update_date),
           "shots": SHOTS, "seed": SEED, "layout": {str(k): v for k, v in LAYOUT.items()}, "models": {}}
props = backend.properties()
results["layout_calibration"] = {str(i): {"readout_error": props.readout_error(i)} for i in [0, 1, 2]}
try:
    results["layout_calibration"]["cz_0_1"] = props.gate_error("cz", [0, 1])
    results["layout_calibration"]["cz_1_2"] = props.gate_error("cz", [1, 2])
except Exception as e:
    results["layout_calibration"]["cz_err"] = str(e)

times_fs = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
for nq in (2, 3):
    n = 2 ** nq
    q, dq, H = hamiltonian(n, *DOM)
    GRIDQ[n] = q
    T, Vd = split_TV(n, dq)
    psi0 = initial_state(q)
    right = q > QB
    m = {"grid_points_q": q.tolist(), "tautomer_points": np.where(right)[0].tolist(), "times": {}}
    # Trotter convergence (unitary error vs exact), pick r
    def pf(Ua, Ub):
        return float(abs(np.trace(Ua.conj().T @ Ub)) ** 2 / Ua.shape[0] ** 2)
    Vc = np.diag(V(q) - V(q).mean())   # constant shift = global phase only; keeps Trotter phases small
    conv = {}
    need = {}
    for order in (1, 2):
        conv[f"order{order}"] = {}
        for rr in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
            errs = []
            for t_fs in times_fs[1:]:
                t = t_fs * 1e-15 / AU_TIME_S
                errs.append(1 - pf(la.expm(-1j * H * t), trotter_unitary(T, Vc, t, rr, order)))
            conv[f"order{order}"][rr] = max(errs)
        # steps needed for process fidelity >= 0.99 at each time
        need[f"order{order}"] = {}
        for t_fs in times_fs[1:]:
            t = t_fs * 1e-15 / AU_TIME_S
            rr = 1
            while rr < 300000:
                if 1 - pf(la.expm(-1j * H * t), trotter_unitary(T, Vc, t, rr, order)) <= 0.01:
                    break
                rr += max(1, rr // 10)
            need[f"order{order}"][t_fs] = rr
    m["trotter_max_process_infidelity"] = conv
    m["trotter_steps_needed_pf_0.99"] = need
    # Trotter circuits: use 2nd order with the steps needed at each time (per-time r), capped for simulation size
    # Trotter circuit as explicit product of synthesized pieces (shows real Trotter structure)
    def trotter_circuit(t, r):
        dt = t / r
        qc = QuantumCircuit(nq, nq)
        qc.append(StatePreparation(psi0), range(nq))
        add_unitary(qc, la.expm(-1j * Vc * dt / 2), nq)
        for k in range(r):
            add_unitary(qc, la.expm(-1j * T * dt), nq)
            add_unitary(qc, la.expm(-1j * Vc * dt / 2 if k == r - 1 else -1j * Vc * dt), nq)
        qc.measure(range(nq), range(nq))
        return qc

    rows = []
    for t_fs in times_fs:
        t = t_fs * 1e-15 / AU_TIME_S
        Ue = la.expm(-1j * H * t)
        r_t = 1 if t_fs == 0 else need["order2"][t_fs]
        Ut = np.eye(n, dtype=complex) if t_fs == 0 else trotter_unitary(T, Vc, t, r_t, 2)
        psi_exact = Ue @ psi0
        row = {"t_fs": t_fs, "p_taut_exact_truncated_model": float(np.sum(np.abs(psi_exact[right]) ** 2))}
        for label, circ, psi_target in (("exact_synth", build(nq, psi0, Ue), psi_exact),
                                        ("trotter", trotter_circuit(t, r_t) if r_t <= TROTTER_CIRCUIT_CAP else None, Ut @ psi0)):
            if circ is None:
                row["trotter"] = {"skipped": f"r={r_t} exceeds circuit cap {TROTTER_CIRCUIT_CAP}", "r": r_t}
                continue
            row_r = r_t
            tc = shrink(tqc(circ), nq)
            row[label] = stats(tc)
            # ideal statevector check of the transpiled circuit (remove measurements)
            ideal_sv = Statevector(psi_target)
            # noisy simulation with measurement
            counts = noisy.run(tc, shots=SHOTS).result().get_counts()
            pn = counts_to_probs(counts, nq)
            # ideal probabilities from the same truncated unitary
            pi = np.abs(psi_target) ** 2
            # noiseless sampling for comparison
            row[label].update({
                "p_taut_noisy": float(pn[right].sum()),
                "p_taut_ideal_target": float(pi[right].sum()),
                "hellinger_fidelity_noisy_vs_ideal": float(np.sum(np.sqrt(pn * pi)) ** 2),
                "classical_fidelity_noisy_vs_ideal": float(np.sum(np.sqrt(pn * pi)) ** 2),
                "total_variation_distance": float(0.5 * np.abs(pn - pi).sum()),
            })
            # state fidelity from density-matrix simulation without measurement
            tc_nm_full = tqc(circ.remove_final_measurements(inplace=False))
            flay = tc_nm_full.layout.final_index_layout()[:nq] if tc_nm_full.layout is not None else list(range(nq))
            tc_nm = shrink(tc_nm_full, nq)
            sim_dm = noisy_dm
            tc_dm = tc_nm.copy(); tc_dm.save_density_matrix()
            rho = DensityMatrix(sim_dm.run(tc_dm).result().data(0)["density_matrix"])
            # physical qubit flay[j] holds logical qubit j -> permute density matrix back to logical order
            from qiskit.quantum_info import partial_trace
            perm = [0] * nq
            for j in range(nq):
                perm[flay[j]] = j
            rho_logical = rho.evolve(__import__("qiskit").transpiler.passes.RemoveBarriers() and __import__("qiskit.circuit.library", fromlist=["Permutation"]).Permutation(nq, perm)) if False else None
            P = np.zeros((2 ** nq, 2 ** nq))
            for i in range(2 ** nq):
                bits = [(i >> b) & 1 for b in range(nq)]  # physical bit b
                li = 0
                for b in range(nq):
                    li |= bits[b] << perm[b]
                P[li, i] = 1
            rho_log = DensityMatrix(P @ rho.data @ P.T)
            row[label]["final_layout_logical_to_physical"] = list(map(int, flay))
            row[label]["state_fidelity_noisy_vs_ideal"] = float(state_fidelity(rho_log, ideal_sv))
            row[label]["probs_noisy"] = pn.tolist()
        row["trotter_steps"] = r_t
        rows.append(row)
    m["times"] = rows
    m["synthesis_log_counts"] = {k: SYNTH_LOG.count(k) for k in set(SYNTH_LOG)}
    results["models"][f"{nq}q"] = m

# QPU seconds estimate: 2 s + 0.00035 s per shot (as given)
def qpu_seconds(n_circ, shots):
    return 2 + 0.00035 * n_circ * shots
nq_circ = {}
for nqk, m in results["models"].items():
    nq_circ[nqk] = 2 * len(m["times"])
total_circ = sum(nq_circ.values())
results["qpu_estimate"] = {
    "formula": "2 s + 0.00035 s/shot, one job overhead",
    "circuits_per_model": nq_circ, "shots": SHOTS,
    "seconds_if_all_run": qpu_seconds(total_circ, SHOTS),
    "seconds_3q_only": qpu_seconds(nq_circ["3q"], SHOTS),
    "seconds_3q_plus_2_readout_cal_circuits": qpu_seconds(nq_circ["3q"] + 2, SHOTS),
}
results["custom_synthesis_fallback_transpiles"] = FALLBACK["count"]
with open(os.path.join(RES, "quantum_results.json"), "w") as f:
    json.dump(results, f, indent=1)

# plots
for nqk, m in results["models"].items():
    rows = m["times"]
    ts = [r["t_fs"] for r in rows]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    axs[0].plot(ts, [r["p_taut_exact_truncated_model"] for r in rows], "ko-", label="exact (numpy) truncated model")
    axs[0].plot(ts, [r["exact_synth"]["p_taut_noisy"] for r in rows], "s--", label="exact synthesis, noisy FakeFez")
    tt = [(r["t_fs"], r["trotter"]) for r in rows if "skipped" not in r["trotter"]]
    axs[0].plot([a for a, _ in tt], [b["p_taut_noisy"] for _, b in tt], "^--", label="Trotter-2 (pf>=0.99 steps), noisy FakeFez")
    axs[0].plot([a for a, _ in tt], [b["p_taut_ideal_target"] for _, b in tt], "x:", label="Trotter ideal")
    axs[0].set_xlabel("time (fs)"); axs[0].set_ylabel("P(tautomer side)"); axs[0].legend(fontsize=8)
    axs[0].set_title(f"{nqk} position-grid model: tautomer-side population")
    axs[1].plot(ts, [r["exact_synth"]["state_fidelity_noisy_vs_ideal"] for r in rows], "s-", label="exact synthesis")
    axs[1].plot([a for a, _ in tt], [b["state_fidelity_noisy_vs_ideal"] for _, b in tt], "^-", label="Trotter")
    axs[1].set_xlabel("time (fs)"); axs[1].set_ylabel("state fidelity (noisy vs ideal)"); axs[1].set_ylim(0, 1.02)
    axs[1].legend(fontsize=8); axs[1].set_title(f"{nqk}: noisy-simulator fidelity, FakeFez snapshot")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, f"quantum_{nqk}.png"), dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for nqk, m in results["models"].items():
    for order in ("order1", "order2"):
        c = m["trotter_max_process_infidelity"][order]
        ax.loglog([int(k) for k in c.keys()], list(c.values()), "o-", label=f"{nqk} Trotter {order}")
ax.set_xlabel("Trotter steps r"); ax.set_ylabel("max process infidelity over t = 500..4000 fs"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "trotter_convergence.png"), dpi=130); plt.close(fig)

# compact print
print(json.dumps({k: results[k] for k in ("backend", "backend_calibration_snapshot", "layout_calibration", "qpu_estimate")}, indent=1))
for nqk, m in results["models"].items():
    print(nqk, "tautomer points", m["tautomer_points"])
    print("  trotter steps needed (pf>=0.99):", json.dumps(m["trotter_steps_needed_pf_0.99"]))
    print("  trotter max infid:", json.dumps(m["trotter_max_process_infidelity"]))
    for r in m["times"]:
        e, t = r["exact_synth"], r["trotter"]
        if "skipped" in t:
            print(f"  t={r['t_fs']:5d} fs Pexact={r['p_taut_exact_truncated_model']:.3e} | synth depth={e['depth']} 2q={e['two_qubit_gates']} Fstate={e['state_fidelity_noisy_vs_ideal']:.3f} Pnoisy={e['p_taut_noisy']:.3e} | trotter skipped r={t['r']}")
            continue
        print(f"  t={r['t_fs']:5d} fs Pexact={r['p_taut_exact_truncated_model']:.3e} | synth depth={e['depth']} 2q={e['two_qubit_gates']} Fstate={e['state_fidelity_noisy_vs_ideal']:.3f} Pnoisy={e['p_taut_noisy']:.3e} | trot depth={t['depth']} 2q={t['two_qubit_gates']} Fstate={t['state_fidelity_noisy_vs_ideal']:.3f} Pideal={t['p_taut_ideal_target']:.3e} Pnoisy={t['p_taut_noisy']:.3e}")

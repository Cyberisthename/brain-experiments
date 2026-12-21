"""Rebuild the circuits exactly as quantum_sim.py does and check the noiseless transpiled output matches the target."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dna_model import *
from synthesis import synth_checked
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate, StatePreparation
from qiskit.quantum_info import Statevector
from qiskit_ibm_runtime.fake_provider import FakeFez
backend = FakeFez(); SEED = 1234; LAYOUT = {2: [0, 1], 3: [0, 1, 2]}
QC_ = -2.576166784902538; sig = 0.38715137502828406
res = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "quantum_results.json")))
def tqc(qc):
    try:
        return transpile(qc, backend, optimization_level=1, seed_transpiler=SEED, initial_layout=LAYOUT[qc.num_qubits])
    except Exception:
        new = QuantumCircuit(qc.num_qubits, qc.num_clbits)
        for inst in qc.data:
            if isinstance(inst.operation, UnitaryGate):
                new.compose(synth_checked(inst.operation.to_matrix()), [qc.find_bit(x).index for x in inst.qubits], inplace=True)
            else:
                new.append(inst.operation, inst.qubits, inst.clbits)
        return transpile(new, backend, optimization_level=1, seed_transpiler=SEED, initial_layout=LAYOUT[qc.num_qubits])
def shrink(t, nq):
    small = QuantumCircuit(nq, t.num_clbits)
    for inst in t.data:
        qs = [t.find_bit(x).index for x in inst.qubits]
        if all(i >= nq for i in qs): continue
        small.append(inst.operation, qs, [t.find_bit(c).index for c in inst.clbits])
    return small
out = {}
for nq in (2, 3):
    n = 2 ** nq
    q, dq, H = hamiltonian(n, -5, 4)
    g = np.exp(-(q - QC_) ** 2 / (4 * sig ** 2)); g /= np.linalg.norm(g)
    worst = 0
    for t_fs in [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]:
        U = la.expm(-1j * H * t_fs * 1e-15 / AU_TIME_S)
        qc = QuantumCircuit(nq); qc.append(StatePreparation(g), range(nq)); qc.append(UnitaryGate(U), range(nq))
        tf = tqc(qc)
        fl = tf.layout.final_index_layout()[:nq] if tf.layout is not None else list(range(nq))
        sv = Statevector(shrink(tf, nq)).data
        # physical qubit fl[j] holds logical qubit j: reorder amplitudes to logical order
        arr = sv.reshape([2] * nq)  # axis 0 = highest physical qubit
        # numpy axis for physical qubit p is nq-1-p
        logical = np.moveaxis(arr, [nq - 1 - fl[j] for j in range(nq)], [nq - 1 - j for j in range(nq)]).reshape(-1)
        target = U @ g
        fid = abs(np.vdot(target, logical)) ** 2
        worst = max(worst, 1 - fid)
        out[f"{nq}q_{t_fs}fs"] = float(fid)
    print(nq, "worst 1-fidelity of transpiled exact-synthesis circuit:", worst)
print(json.dumps(out, indent=0))
json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "circuit_verification.json"), "w"), indent=1)

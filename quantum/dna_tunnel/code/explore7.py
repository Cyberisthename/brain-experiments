
import sys; sys.path.insert(0, '/workspace/dna_tunnel/code')
from dna_model import *
import time
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit_ibm_runtime.fake_provider import FakeFez
b=FakeFez()
print(b.name, b.num_qubits)
H=hamiltonian(8,-5,4)[2]
for nq in [2,3]:
    Hq = hamiltonian(2**nq,-5,4)[2]
    for t_fs in [100, 1000]:
        t=t_fs*1e-15/AU_TIME_S
        U=la.expm(-1j*Hq*t)
        qc=QuantumCircuit(nq); qc.append(UnitaryGate(U), range(nq))
        for lvl in [1,3]:
            tq=transpile(qc, b, optimization_level=lvl, seed_transpiler=7)
            print(nq, t_fs, lvl, "depth", tq.depth(), tq.count_ops())

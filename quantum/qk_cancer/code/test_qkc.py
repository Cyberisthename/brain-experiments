
import numpy as np, sys; sys.path.insert(0,"/workspace/qk_cancer/code")
from qkc import *
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
rng=np.random.default_rng(1); X=rng.uniform(-3,3,(6,4)); g=0.4
def circ(x,g):
    n=len(x); qc=QuantumCircuit(n)
    for i in range(n): qc.ry(g*x[i],i)
    for i in range(n-1): qc.rzz(g*g*x[i]*x[i+1],i,i+1)
    for i in range(n): qc.ry(g*x[i],i)
    return qc
Sq=np.array([Statevector(circ(x,g)).data for x in X]); Kq=np.abs(Sq.conj()@Sq.T)**2
Kn=qkernel(X,X,g); print("max|K_qiskit-K_numpy| =",np.abs(Kq-Kn).max())
assert np.abs(Kq-Kn).max()<1e-10
# product-state ablation is a classical product kernel
Ks=np.abs(feature_states(X,g,entangle=False).conj()@feature_states(X,g,entangle=False).T)**2
print("sep kernel diag ok",np.allclose(np.diag(Ks),1))
print("TEST OK")

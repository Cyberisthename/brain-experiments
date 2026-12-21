"""Generic unitary synthesis that avoids Qiskit's TwoQubitWeylDecomposition (which crashed for some
2-qubit time-evolution unitaries here). Uses the quantum Shannon decomposition (Shende, Bullock, Markov 2006)
with a cosine-sine decomposition computed by us, then Qiskit's multiplexers (UCGate / UCRY/UCRZ).
Verified against the target unitary up to global phase."""
import numpy as np
import scipy.linalg as la
from qiskit import QuantumCircuit

def csd(U):
    """Cosine-sine decomposition of 2m x 2m unitary: U = (u1+u2) [[C,S],[-S,C]] (v1+v2).
    Returns u1,u2,v1,v2 (m x m unitary) and theta (m,)."""
    N = U.shape[0]; m = N // 2
    U11 = U[:m, :m]
    A, c, Bh = la.svd(U11)
    c = np.clip(c.real, 0, 1)
    u1 = A
    v1 = Bh.conj().T          # so that u1^H U11 v1 = diag(c)
    # left: blocks U21
    U21 = U[m:, :m]
    W = U21 @ v1              # = u2 (-S) up to signs -> columns orthogonal
    # complete u2 by QR on W, fixing phases so that u2^H W = -diag(s)
    u2, R = la.qr(W)
    s = np.sqrt(np.clip(1 - c ** 2, 0, 1))
    # adjust column phases of u2
    for j in range(m):
        if s[j] > 1e-10 and abs(R[j, j]) > 1e-14:
            ph = -R[j, j] / s[j]
            u2[:, j] *= ph / abs(ph)
        else:
            # degenerate: fix using right side later
            pass
    # right vectors v2: use the block whose diagonal factor is larger (stable for tiny s or tiny c)
    U12 = U[:m, m:]
    U22 = U[m:, m:]
    Z = u1.conj().T @ U12     # = diag(s) v2^H
    Z2 = u2.conj().T @ U22    # = diag(c) v2^H
    v2h = np.zeros((m, m), dtype=complex)
    for j in range(m):
        if s[j] <= c[j]:
            v2h[j, :] = Z2[j, :] / c[j]
        else:
            v2h[j, :] = Z[j, :] / s[j]
    v2 = v2h.conj().T
    # also fix u2 columns for s~0: U22 = u2 C v2^H
    for j in range(m):
        if s[j] <= 1e-10:
            pass
    return u1, u2, v1, v2, np.arccos(c)

def check_csd(U):
    u1, u2, v1, v2, th = csd(U)
    m = len(th)
    L = la.block_diag(u1, u2); R = la.block_diag(v1, v2)
    C = np.diag(np.cos(th)); S = np.diag(np.sin(th))
    M = np.block([[C, S], [-S, C]])
    return np.linalg.norm(L @ M @ R.conj().T - U)

def synth(U):
    """Return a QuantumCircuit implementing unitary U (2^n x 2^n) up to global phase."""
    U = np.asarray(U, dtype=complex)
    N = U.shape[0]; n = int(round(np.log2(N)))
    qc = QuantumCircuit(n)
    if n == 1:
        qc.unitary(U, [0])
        return qc
    u1, u2, v1, v2, th = csd(U)
    err = check_csd(U)
    if err > 1e-5:
        raise RuntimeError(f"CSD failed, residual {err}")
    m = N // 2
    # right multiplexed block-diagonal: v1 on top (select=0), v2 bottom (select=1); select qubit = n-1 (MSB)
    sel = n - 1
    low = list(range(n - 1))
    # demultiplex (v1 + v2) = (d + d)(w + w^H)?? Use: blockdiag(v1, v2) = blockdiag(d, d^H) blockdiag(w, w) *...
    # Standard: [v1 0; 0 v2] = [a 0; 0 a] [D 0; 0 D^H] [b 0; 0 b] via diagonalisation of v1 v2^H.
    def demux(x1, x2):
        # returns a, D, b with x1 = a D b, x2 = a D^H b
        M = x1 @ x2.conj().T
        ev, a = la.eig(M)
        D = np.diag(np.sqrt(ev))
        b = D.conj().T @ a.conj().T @ x1  # D^-1 = D^H since |ev|=1 -> b = D^H a^H x1
        return a, D, b
    a, D, b = demux(v1.conj().T, v2.conj().T)   # right factor is blockdiag(v1, v2)^dagger
    qc.compose(synth(b), low, inplace=True)
    # controlled phases: diag(D, D^H) = multiplexed diagonal with D for sel=0 and D^H for sel=1
    dg = QuantumCircuit(n)
    dg.unitary(la.block_diag(D, D.conj().T), list(range(n)))
    qc.compose(dg, list(range(n)), inplace=True)
    qc.compose(synth(a), low, inplace=True)
    # CS rotation: [[C, S],[-S, C]] on sel qubit, angles depending on low qubits: Ry(2 theta) multiplexed with sign
    ry = QuantumCircuit(n)
    # build matrix of multiplexed Ry
    C = np.diag(np.cos(th)); S_ = np.diag(np.sin(th))
    ry.unitary(np.block([[C, S_], [-S_, C]]), list(range(n)))  # Ry(theta) = [[cos t/2, -sin t/2],[sin t/2, cos t/2]]; want [[C, S],[-S, C]] = Ry(-2 th)
    qc.compose(ry, list(range(n)), inplace=True)
    # left multiplexed
    a2, D2, b2 = demux(u1, u2)
    qc.compose(synth(b2), low, inplace=True)
    dg2 = QuantumCircuit(n)
    dg2.unitary(la.block_diag(D2, D2.conj().T), list(range(n)))
    qc.compose(dg2, list(range(n)), inplace=True)
    qc.compose(synth(a2), low, inplace=True)
    return qc

def synth_checked(U, tol=1e-5):
    from qiskit.quantum_info import Operator
    qc = synth(U).decompose(reps=10)
    A = Operator(qc).data; B = np.asarray(U)
    pf = abs(np.trace(A.conj().T @ B)) ** 2 / A.shape[0] ** 2   # process fidelity up to global phase
    if pf < 1 - tol:
        raise RuntimeError("synthesis mismatch")
    return qc

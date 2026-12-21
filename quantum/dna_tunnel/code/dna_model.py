
"""1D proton model for G-C double proton transfer (Slocombe, Sacchi, Al-Khalili, Commun. Phys. 5, 109 (2022)).
Hartree atomic units: hbar = 1, lengths in bohr (a0), energies in hartree (Eh)."""
import numpy as np
import scipy.linalg as la

# Table 1 of Commun. Phys. 5, 109 (2022)
V1, V2 = 0.1617, 0.082      # Eh
A1, A2 = 0.305, 0.755       # 1/a0
R1, R2 = -2.7, 2.1          # a0
M_P = 1836.0                # proton mass, a.u. (Methods)
T_BIO = 298.15              # K (Methods)
EH2EV = 27.211386245988
KB_EH = 3.166811563e-6      # Eh/K
AU_TIME_S = 2.4188843265857e-17

def V(q):
    q = np.asarray(q, dtype=float)
    return (V1*(np.exp(-2*A1*(q-R1)) - 2*np.exp(-A1*(q-R1)))
          + V2*(np.exp(-2*A2*(R2-q)) - 2*np.exp(-A2*(R2-q))))

def grid(n_pts, qmin, qmax):
    """Interior grid with Dirichlet walls at qmin, qmax (as in the paper's methods)."""
    dq = (qmax - qmin)/(n_pts + 1)
    return qmin + dq*np.arange(1, n_pts + 1), dq

def hamiltonian(n_pts, qmin, qmax, mass=M_P):
    q, dq = grid(n_pts, qmin, qmax)
    kin = 1.0/(2*mass*dq**2)
    H = np.diag(2*kin + V(q)) + np.diag(-kin*np.ones(n_pts-1), 1) + np.diag(-kin*np.ones(n_pts-1), -1)
    return q, dq, H

def solve(n_pts, qmin, qmax, k=12, mass=M_P):
    q, dq, H = hamiltonian(n_pts, qmin, qmax, mass)
    E, psi = la.eigh(H, subset_by_index=[0, k-1])
    psi = psi/np.sqrt(dq)          # normalise sum |psi|^2 dq = 1
    return q, dq, E, psi, H

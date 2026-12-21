
import numpy as np
from scipy.optimize import minimize_scalar
# Slocombe, Sacchi, Al-Khalili, Commun. Phys. 5, 109 (2022), Table 1 (Hartree a.u.)
V1, V2 = 0.1617, 0.082
a1, a2 = 0.305, 0.755
r1, r2 = -2.7, 2.1
def V(q):
    q = np.asarray(q, dtype=float)
    return (V1*(np.exp(-2*a1*(q-r1)) - 2*np.exp(-a1*(q-r1)))
          + V2*(np.exp(-2*a2*(r2-q)) - 2*np.exp(-a2*(r2-q))))
EH2EV = 27.211386245988
qc = minimize_scalar(V, bounds=(-4,-1.5), method='bounded').x
qt = minimize_scalar(V, bounds=(1.0,3.5), method='bounded').x
qb = -minimize_scalar(lambda q: -V(q), bounds=(-1.5,1.5), method='bounded').x
print("canonical min q", qc, "V", V(qc))
print("tautomer min q", qt, "V", V(qt))
print("barrier q", qb, "V", V(qb))
print("Ef eV", (V(qb)-V(qc))*EH2EV, "Er eV", (V(qb)-V(qt))*EH2EV, "dE eV", (V(qt)-V(qc))*EH2EV)
h=1e-4
curv = lambda q: (V(q+h)-2*V(q)+V(q-h))/h**2
m=1836.0
print("omega canonical a.u. (paper 0.00367)", np.sqrt(curv(qc)/m), "curvature", curv(qc))
print("omega barrier", np.sqrt(-curv(qb)/m), "curv_b", curv(qb))
print("zero point estimate eV", 0.5*np.sqrt(curv(qc)/m)*EH2EV)

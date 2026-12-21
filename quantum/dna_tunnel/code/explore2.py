
import sys; sys.path.insert(0, '/workspace/dna_tunnel/code')
from dna_model import *
from scipy.optimize import minimize_scalar
QB = -minimize_scalar(lambda q: -float(V(q)), bounds=(-1.5,1.5), method='bounded').x
QC = minimize_scalar(lambda q: float(V(q)), bounds=(-4,-1.5), method='bounded').x
QT = minimize_scalar(lambda q: float(V(q)), bounds=(1.0,3.5), method='bounded').x
print("qb, qc, qt", QB, QC, QT)
q,dq,E,psi,_ = solve(2048,-6,6,k=40)
Er = (E - V(QC))*EH2EV
right = q > QB
Pt = np.array([np.sum(psi[right,n]**2)*dq for n in range(len(E))])
meanq = np.array([np.sum(q*psi[:,n]**2)*dq for n in range(len(E))])
for n in range(16):
    print(n, "E(eV) %.5f  P_right %.4g  <q> %.3f" % (Er[n], Pt[n], meanq[n]))
kT = KB_EH*T_BIO
for label, w in [("boltzmann", np.exp(-(E-E[0])/kT))]:
    w = w/w.sum()
    print(label, "Taut fraction", np.sum(w*Pt), "weights first 12", np.round(w[:12], 6))
print("kT eV", kT*EH2EV)
print("classical exp(-dE/kT)", np.exp(-(V(QT)-V(QC))/kT))
# ground state tautomer prob
print("ground state P_right", Pt[0])
# first state localised on tautomer side
idx = [n for n in range(len(E)) if Pt[n] > 0.5]
print("first tautomer-localised eigenstate", idx[:3], "E eV", Er[idx[:3]])

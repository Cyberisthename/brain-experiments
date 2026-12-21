
import sys; sys.path.insert(0, '/workspace/dna_tunnel/code')
from dna_model import *
QB=-0.3031580393491216; QC=-2.576166784902538
q,dq,E,psi,H = solve(2048,-6,6,k=120)
right=q>QB
Pt=np.sum(psi[right,:]**2,axis=0)*dq
def thermal(T, idx=None, E=E, Pt=Pt):
    w=np.exp(-(E-E[0])/(KB_EH*T)); 
    if idx is not None: w=w*idx
    return np.sum(w*Pt)/np.sum(w)
for T in [0, 50, 100, 200, 298.15, 300, 350]:
    if T==0: print(T, Pt[0]); continue
    print(T, "all", thermal(T))
# canonical-side states only (exclude states that are tautomer localised), conditional
canon = Pt < 0.5
print("conditional on canonical side at 298.15:", thermal(298.15, canon))
# doublet analysis: localized states
S=psi[:,[5,6]]
X=S.T@(S*q[:,None])*dq
w,U=la.eigh(X); L=S@U
Hl=L.T@(H@L)*dq
# time evolution from left-localized state
gaps=(E[6]-E[5])
print("Hl eV\n", Hl*EH2EV)
for name, st in [("left-localized doublet", L[:,0]), ("eigenstate 5", psi[:,5])]:
    c = psi.conj().T @ st * dq
    ts = np.linspace(0, 2*np.pi/gaps, 9)
    out=[]
    for t in ts:
        ct = c*np.exp(-1j*E*t)
        p = psi @ ct
        out.append(np.sum(np.abs(p[right])**2)*dq)
    print(name, np.array(out))
# initial canonical ground-state wavepacket (harmonic approx) 
h=1e-4
curv=(V(QC+h)-2*V(QC)+V(QC-h))/h**2
om=np.sqrt(curv/M_P)
sig=1/np.sqrt(M_P*om)
g=np.exp(-(q-QC)**2/(4*sig**2)); g/=np.sqrt(np.sum(g**2)*dq)
c=psi.T@g*dq
print("wavepacket sigma", sig, "norm in 120 states", np.sum(c**2), "mean E eV", np.sum(c**2*(E-V(QC)))*EH2EV)
print("wavepacket overlaps with states 5,6", c[5]**2, c[6]**2)
ts=np.linspace(0, 4000e-15/AU_TIME_S, 4001)
P=[]
for t in ts:
    p=psi@(c*np.exp(-1j*E*t))
    P.append(np.sum(np.abs(p[right])**2)*dq)
P=np.array(P)
print("wavepacket P_right: max", P.max(), "mean", P.mean(), "t=0", P[0])
# ground state time evolution is static; check right prob of ground state
print("E0 right", Pt[0])
# time averaged for left-localized

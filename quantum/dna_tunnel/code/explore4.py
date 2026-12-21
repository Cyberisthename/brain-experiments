
import sys; sys.path.insert(0, '/workspace/dna_tunnel/code')
from dna_model import *
QB=-0.3031580393491216
def analyse(q,dq,H,k=None):
    E, psi = la.eigh(H)
    psi = psi/np.sqrt(dq)
    right = q > QB
    Pt = np.sum(psi[right,:]**2, axis=0)*dq
    return E, psi, Pt
# reference
q,dq,E,psi,H = solve(2048,-6,6,k=40)
ref_split = (E[6]-E[5])*EH2EV
kT=KB_EH*T_BIO
def thermal(E,Pt):
    w=np.exp(-(E-E[0])/kT); w/=w.sum(); return np.sum(w*Pt)
right = q>QB
Pt_ref = np.array([np.sum(psi[right,n]**2)*dq for n in range(len(E))])
print("ref split eV", ref_split, "thermal", thermal(E,Pt_ref))
for npts, dom in [(4,(-5,4)),(8,(-5,4)),(4,(-4.5,3.5)),(8,(-4.5,3.5)),(16,(-5,4)),(32,(-5,4)),(64,(-5,4)),(128,(-5,4)),(256,(-5,4))]:
    q2,dq2,H2 = hamiltonian(npts,*dom)
    E2,p2,Pt2 = analyse(q2,dq2,H2)
    # find tautomer-localised state
    tl = [i for i in range(npts) if Pt2[i]>0.5]
    print(npts, dom, "q=", np.round(q2,2), "E(eV)=", np.round((E2[:8]-V(-2.576166784902538))*EH2EV,4), "P_right=", np.round(Pt2[:8],4), "thermal=", thermal(E2,Pt2))

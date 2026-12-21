
import sys; sys.path.insert(0, '/workspace/dna_tunnel/code')
from dna_model import *
QB=-0.3031580393491216; QC=-2.576166784902538
kT=KB_EH*T_BIO
q,dq,E,psi,H = solve(2048,-6,6,k=200)
right=q>QB
Pt=np.sum(psi[right,:]**2,axis=0)*dq
w=np.exp(-(E-E[0])/kT); w/=w.sum()
print("ref thermal", np.sum(w*Pt))
# symmetric basis: lowest k eigenstates -> thermal fraction
for k in [4,8,16,32]:
    print("eigenbasis lowest",k,"states: contains tautomer ground state?", k>6, " thermal", np.sum(w[:k]*Pt[:k])/np.sum(w[:k]), " weight captured", w[:k].sum())
# position grid convergence incl splitting
def doublet(q,dq,H):
    E2,p2=la.eigh(H); p2/=np.sqrt(dq)
    Pr=np.sum(p2[q>QB,:]**2,axis=0)*dq
    # tautomer ground state = first state with Pr>0.5
    it=[i for i in range(len(E2)) if Pr[i]>0.5][0]
    # partner = canonical state closest in energy
    ic=min([i for i in range(len(E2)) if Pr[i]<=0.5], key=lambda i: abs(E2[i]-E2[it]))
    # coupling via localized basis in subspace
    S=p2[:,[ic,it]]
    X=S.T@(S*q[:,None])*dq
    _,U=la.eigh(X); L=S@U
    Hl=L.T@(H@L)*dq
    w=np.exp(-(E2-E2[0])/kT); w/=w.sum()
    return it, ic, abs(E2[it]-E2[ic])*EH2EV, 2*abs(Hl[0,1])*EH2EV, np.sum(w*Pr), (E2[0]-V(QC))*EH2EV
print("ref", doublet(q,dq,H))
for n in [4,8,16,32,64,128,256,512,1024]:
    q2,dq2,H2=hamiltonian(n,-5,4)
    print(n, doublet(q2,dq2,H2))


import sys; sys.path.insert(0, '/workspace/dna_tunnel/code')
from dna_model import *
QB=-0.3031580393491216
q,dq,E,psi,H = solve(2048,-6,6,k=40)
right = q > QB
# localized basis in {5,6} subspace: diagonalise projected position
S = psi[:,[5,6]]
X = S.T @ (S * q[:,None]) * dq
w, U = la.eigh(X)
L = S @ U   # columns: left-localized, right-localized (by position)
Pl = [np.sum(L[right,i]**2)*dq for i in range(2)]
Hl = L.T @ (H @ L) * dq
print("localized P_right", Pl)
eps = (np.diag(Hl)-Hl[0,0])*EH2EV
print("H_loc eV diag offsets", eps, "coupling |H01| eV", abs(Hl[0,1])*EH2EV)
print("E6-E5 eV", (E[6]-E[5])*EH2EV)
Delta = 2*abs(Hl[0,1]); 
print("tunnel splitting 2|coupling| eV", Delta*EH2EV, "in Hz", Delta/ (2*np.pi) / AU_TIME_S * 2*np.pi)
om = (E[6]-E[5])
print("period 2pi/gap fs", 2*np.pi/om*AU_TIME_S*1e15)
# max transfer probability from localized left state
det = Hl[1,1]-Hl[0,0]
print("detuning eV", det*EH2EV, "max P_transfer", 4*Hl[0,1]**2/(det**2+4*Hl[0,1]**2))
# initial: canonical well ground state = eigenstate 0 (localized)
print("overlap |<0|L_left>|^2", abs(psi[:,0]@L[:,0]*dq)**2, "overlap with eigen 5,6", (abs(psi[:,0]@S*dq)**2))

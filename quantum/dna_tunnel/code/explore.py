
import sys; sys.path.insert(0, '/workspace/dna_tunnel/code')
from dna_model import *
np.set_printoptions(precision=5, suppress=False)
for (a,b) in [(-6,6),(-8,8),(-5,5)]:
  for n in [512, 1024, 2048]:
    q,dq,E,psi,_ = solve(n,a,b,k=12)
    print((a,b), n, np.round((E-V(q).min())*EH2EV, 5))

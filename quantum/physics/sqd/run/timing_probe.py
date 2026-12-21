# timing probe on FAKE counts (not QPU data) to size the locked analysis; one 40k penalty run per sector
OUT=__import__("os").environ.get("OUT","run")
import json, time, functools, numpy as np
from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian, solve_sci_batch
from pyscf import lib; lib.num_threads(4)
H=np.load(OUT+"/hamiltonian.npz"); c=json.load(open(OUT+"/FAKE_counts_for_timing_only.json"))
for s,nel,sp in [("Ms0",(5,5),0.0),("Ms1",(6,4),2.0)]:
    rows=[]; [rows.extend([[ch=="1" for ch in b]]*n) for b,n in c[s].items()]; bits=np.array(rows,bool)
    for k in [100,200]:
      for spin in [None,sp]:
        t=time.time()
        r=diagonalize_fermionic_hamiltonian(H["h1"],H["h2"],bits,samples_per_batch=20000,norb=12,nelec=nel,num_batches=1,max_iterations=3,
          sci_solver=functools.partial(solve_sci_batch,spin_sq=spin),symmetrize_spin=(nel[0]==nel[1]),max_dim=k,seed=0)
        print(s,k,spin,round(time.time()-t,1),"s", len(r.sci_state.ci_strs_a)*len(r.sci_state.ci_strs_b), flush=True)

# [Co4O4(OH)4(H2O)8]2+ triplet ROHF, low-memory integral-direct, initial guess from converged neutral RHF density.
# Bounded attempt; decision rule (locked in PLAN): converged (conv_tol 1e-7) within 40 macro cycles -> Co4O4 primary; else N2 fallback.
import numpy as np, json, time
from pyscf import scf, lib
lib.num_threads(3)
mol0 = lib.chkfile.load_mol("data/co4o4_q0_s0.chk")
mol = mol0.copy(); mol.charge = 2; mol.spin = 2; mol.max_memory = 900; mol.build(False, False)
dm0 = scf.RHF(mol0).make_rdm1(lib.chkfile.load("data/co4o4_q0_s0.chk","scf/mo_coeff"), lib.chkfile.load("data/co4o4_q0_s0.chk","scf/mo_occ"))
mf = scf.ROHF(mol); mf.max_memory = 900; mf.conv_tol = 1e-7; mf.max_cycle = 25; mf.verbose = 4
mf.chkfile = "data/co4o4_q2_s2_v2.chk"; mf.damp = 0.3; mf.diis_start_cycle = 3
t = time.time()
dma = dm0*(128-1)/128*0.5  # remove 2 electrons uniformly (approx) for alpha/beta
mf.kernel(dm0=dm0*(254/256))
if not mf.converged:
    mf2 = mf.newton(); mf2.max_cycle = 15; mf2.conv_tol = 1e-7
    mf2.kernel(mf.mo_coeff, mf.mo_occ); mf = mf2
print("RESULT conv", mf.converged, "E", mf.e_tot, "time", time.time()-t, flush=True)
json.dump(dict(conv=bool(mf.converged), E=float(mf.e_tot), time_s=time.time()-t), open("data/co4o4_q2_scf_result.json","w"))

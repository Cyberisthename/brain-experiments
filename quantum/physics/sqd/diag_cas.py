# Correlation diagnostic: frontier CAS(ne,no) FCI on the Co4O4 model; natural occupations + spin-state ladder (Ms sectors).
import sys, json, numpy as np
from pyscf import scf, mcscf, fci, lib, ao2mo
lib.num_threads(4)
chk, norb, ne, spin = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
mol = lib.chkfile.load_mol(chk); mol.max_memory=3000
mf = (scf.RHF(mol) if spin==0 else scf.ROHF(mol)).density_fit(); mf.__dict__.update(lib.chkfile.load(chk, "scf"))
cas = mcscf.CASCI(mf, norb, ne)
h1, ecore = cas.get_h1eff(); h2 = ao2mo.restore(1, cas.get_h2eff(), norb)
out = {"chk": chk, "cas": [ne, norb]}
for ms in range(0, 3):
    na, nb = (ne + 2*ms)//2, (ne - 2*ms)//2
    if (ne%2): na, nb = (ne+1)//2+ms, (ne-1)//2-ms
    if nb < 0: break
    e, v = fci.direct_spin1.FCI().kernel(h1, h2, norb, (na, nb), nroots=1)
    ss = fci.spin_op.spin_square0(v, norb, (na, nb))[0]
    dm1 = fci.direct_spin1.make_rdm1(v, norb, (na, nb))
    no = np.sort(np.linalg.eigvalsh(dm1))[::-1]
    out[f"Ms{ms}"] = dict(E=float(e+ecore), S2=float(ss), nat_occ=[round(float(x),4) for x in no])
    print(ms, out[f"Ms{ms}"], flush=True)
E0 = out["Ms0"]["E"]
for k in list(out):
    if k.startswith("Ms"): out[k]["rel_meV"] = 27211.4*(out[k]["E"]-E0)
json.dump(out, open(f"data/diag_{chk.split('/')[-1]}_{ne}e{norb}o.json","w"), indent=1); print(json.dumps({k:(v.get('rel_meV'),v.get('S2')) for k,v in out.items() if k.startswith('Ms')}))

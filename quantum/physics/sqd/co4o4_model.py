# Idealized Co4O4 cubane core model: Co4(mu3-O)4(OH)4(H2O)8, neutral, all Co(III) low-spin d6.
# Geometry is IDEALIZED (Co-O 1.88 A, Co-Co 2.80 A, Co-Lterm 1.95 A); NOT the crystal structure of Co4O4(OAc)4(py)4.
import numpy as np, json, time, sys
from pyscf import gto, scf, lib
from pyscf.mcscf import avas
lib.num_threads(4)
c, o = 0.99, 0.884
co = [np.array(s)*c for s in [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]]
ox = [np.array(s)*o for s in [(-1,-1,-1),(-1,1,1),(1,-1,1),(1,1,-1)]]
atoms=[("Co",p) for p in co]+[("O",p) for p in ox]
for i,cp in enumerate(co):
    nbr=[p for p in ox if np.linalg.norm(p-cp)<2.2]
    assert len(nbr)==3
    for k,op in enumerate(nbr):
        d=(cp-op)/np.linalg.norm(cp-op)
        L=cp+1.95*d
        atoms.append(("O",L))
        perp=np.cross(d,cp/np.linalg.norm(cp)); perp/=np.linalg.norm(perp)
        if k==0:  # hydroxide
            atoms.append(("H",L+0.97*(0.33*d+0.94*perp)))
        else:     # water
            p2=np.cross(d,perp)
            atoms.append(("H",L+0.97*(0.33*d+0.94*perp)))
            atoms.append(("H",L+0.97*(0.33*d-0.47*perp+0.81*p2)))
mol=gto.M(atom=[(a,tuple(p)) for a,p in atoms], basis={"Co":"def2-svp","O":"def2-svp","H":"sto-3g"}, charge=int(sys.argv[1]) if len(sys.argv)>1 else 0, spin=int(sys.argv[2]) if len(sys.argv)>2 else 0, verbose=4, max_memory=int(__import__("os").environ.get("MAXMEM","5000")))
print("natm",mol.natm,"nao",mol.nao,"nelec",mol.nelec, flush=True)
# min interatomic distance sanity
from scipy.spatial.distance import pdist
print("min dist", pdist(mol.atom_coords(unit="A")).min())
t=time.time()
mf=(scf.RHF(mol) if mol.spin==0 else scf.ROHF(mol)).density_fit()
mf.chkfile=f"data/co4o4_q{mol.charge}_s{mol.spin}.chk"
mf.level_shift=0.3; mf.max_cycle=150
mf.kernel()
print("SCF E",mf.e_tot,"conv",mf.converged,"time",time.time()-t, flush=True)
mo_occ=mf.mo_occ; e=mf.mo_energy
homo=e[mo_occ>0].max(); lumo=e[mo_occ==0].min()
print("HOMO-LUMO gap eV",(lumo-homo)*27.2114)
for thr in [0.1,0.2,0.5]:
    ncas,nelecas,mo=avas.avas(mf,["Co 3d","O 2p"],threshold=thr, minao="def2-svp" if False else "minao")
    print(f"AVAS Co3d+all O2p thr={thr}: ({nelecas}e,{ncas}o)")
# only mu3-O 2p: atoms 4..7 are mu-O
labels=["Co 3d"]+[f"{i} O 2p" for i in range(4,8)]
for thr in [0.1,0.2,0.5]:
    ncas,nelecas,mo=avas.avas(mf,labels,threshold=thr)
    print(f"AVAS Co3d+mu3-O2p thr={thr}: ({nelecas}e,{ncas}o)", flush=True)
ncas,nelecas,mo=avas.avas(mf,["Co 3d"],threshold=0.2)
print(f"AVAS Co3d only thr=0.2: ({nelecas}e,{ncas}o)")
np.save(f"data/co4o4_q{mol.charge}_avas_co3d_mo.npy",mo)
json.dump(dict(E=mf.e_tot,nao=mol.nao,gap_eV=(lumo-homo)*27.2114,conv=bool(mf.converged)),open(f"data/co4o4_q{mol.charge}_s{mol.spin}.json","w"))

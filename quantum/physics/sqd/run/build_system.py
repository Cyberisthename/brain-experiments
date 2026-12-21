# Build the locked system: active-space Hamiltonian, exact FCI refs (Ms=0, Ms=1), CCSD/UCCSD-initialised LUCJ ops,
# noiseless state vectors, and the two logical circuits (Ms=0, Ms=1). No IBM access.
OUT=__import__("os").environ.get("OUT","run")
import sys, json, pickle, numpy as np, ffsim
from pyscf import gto, scf, mcscf, fci, lib, ao2mo, cc
from qiskit import QuantumCircuit, QuantumRegister, qpy
lib.num_threads(3)
system = sys.argv[1]
if system == "co4o4_q2":
    chk = "data/co4o4_q2_s2_v2.chk"
    mol = lib.chkfile.load_mol(chk); mol.max_memory = 900
    mf = scf.ROHF(mol); mf.__dict__.update(lib.chkfile.load(chk, "scf")); mf.max_memory = 900
elif system == "n2":
    mol = gto.M(atom="N 0 0 0; N 0 0 1.6", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
norb, ne = 12, (12 if system == "co4o4_q2" else 10)
cas = mcscf.CASCI(mf, norb, ne)
h1, ecore = cas.get_h1eff(); h2 = ao2mo.restore(1, cas.get_h2eff(), norb)
sectors = {"Ms0": (ne//2, ne//2), "Ms1": (ne//2+1, ne//2-1)}
ref = {"system": system, "norb": norb, "nelec_total": ne, "ecore": float(ecore)}
for s, nel in sectors.items():
    e, v = fci.direct_spin1.FCI().kernel(h1, h2, norb, nel, nroots=1)
    ref[s] = dict(E=float(e + ecore), S2=float(fci.spin_op.spin_square0(v, norb, nel)[0]), nelec=nel)
    np.save(OUT+f"/fci_vec_{s}.npy", v)
ref["gap_ST_mHa"] = 1000*(ref["Ms1"]["E"] - ref["Ms0"]["E"])
print(json.dumps(ref, indent=1), flush=True)
pairs_aa = [(p, p+1) for p in range(norb-1)]; pairs_ab = [(p, p) for p in range(0, norb, 4)]
def fake_mf(nel, uhf):
    m = gto.M(); m.nelectron = sum(nel); m.spin = nel[0]-nel[1]; m.incore_anyway = True
    f = (scf.UHF(m) if uhf else scf.RHF(m))
    f.get_hcore = lambda *a: h1; f.get_ovlp = lambda *a: np.eye(norb); f._eri = ao2mo.restore(8, h2, norb); f.energy_nuc = lambda *a: ecore
    f.max_cycle = 200
    da = np.diag([1.0]*nel[0] + [0.0]*(norb-nel[0])); db = np.diag([1.0]*nel[1] + [0.0]*(norb-nel[1]))
    f.kernel(dm0=(np.array([da, db]) if uhf else da+db))
    if uhf:  # follow internal instabilities to the lowest UHF solution
        for _ in range(3):
            mo, _, stable, _ = f.stability(return_status=True)
            if stable: break
            f.kernel(dm0=f.make_rdm1(mo, f.mo_occ))
    return f
circs, ops = {}, {}
for s, nel in sectors.items():
    if s == "Ms0":
        f = fake_mf(nel, False); c = cc.CCSD(f); c.kernel()
        op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(c.t2, t1=c.t1, n_reps=1, interaction_pairs=(pairs_aa, pairs_ab))
        rot = f.mo_coeff; gate = ffsim.qiskit.UCJOpSpinBalancedJW(op)
    else:
        f = fake_mf(nel, True); c = cc.UCCSD(f); c.kernel()
        op = ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(c.t2, t1=c.t1, n_reps=1, interaction_pairs=(pairs_aa, pairs_ab, pairs_aa))
        rot = (f.mo_coeff[0], f.mo_coeff[1]); gate = ffsim.qiskit.UCJOpSpinUnbalancedJW(op)
    ref[s]["CC"] = float(c.e_tot); ref[s]["HF_active"] = float(f.e_tot)
    vec = ffsim.apply_unitary(ffsim.hartree_fock_state(norb, nel), op, norb=norb, nelec=nel)
    vec = ffsim.apply_orbital_rotation(vec, rot, norb=norb, nelec=nel)
    H = ffsim.linear_operator(ffsim.MolecularHamiltonian(h1, h2, ecore), norb=norb, nelec=nel)
    ref[s]["LUCJ_expect"] = float(np.real(np.vdot(vec, H @ vec)))
    np.save(OUT+f"/lucj_vec_{s}.npy", vec)
    q = QuantumRegister(2*norb); qc = QuantumCircuit(q, name=s)
    qc.append(ffsim.qiskit.PrepareHartreeFockJW(norb, nel), q); qc.append(gate, q)
    qc.append(ffsim.qiskit.OrbitalRotationJW(norb, rot), q); qc.measure_all()
    circs[s] = qc
    # check: circuit statevector (pre-measure) matches vec
    qc2 = qc.remove_final_measurements(inplace=False)
    sv = ffsim.qiskit.final_state_vector(qc2, norb=norb, nelec=nel)
    ref[s]["circuit_vs_vec_overlap"] = float(abs(np.vdot(sv.vec if hasattr(sv,'vec') else sv, vec)))
    print(s, {k: ref[s][k] for k in ref[s] if k != "nelec"}, flush=True)
np.savez(OUT+"/hamiltonian.npz", h1=h1, h2=h2, ecore=ecore)
json.dump(ref, open(OUT+"/system_ref.json", "w"), indent=1)
with open(OUT+"/circuits_logical.qpy", "wb") as fh: qpy.dump([circs["Ms0"], circs["Ms1"]], fh)
pickle.dump([circs["Ms0"], circs["Ms1"]], open(OUT+"/circuits_logical.pkl", "wb"))

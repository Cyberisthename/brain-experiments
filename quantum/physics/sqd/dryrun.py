# LOCAL DRY RUN of the SQD pipeline. No IBM connection; no QPU.
# Arms (matched shots): ideal LUCJ samples, noisy stand-in (global-depolarizing fidelity F from fez transpile + 1.2% readout flips),
# uniform-random bitstrings; plus classical selected-CI (pyscf SCI) at comparable dimension. Reference: exact FCI in the same active space.
import sys, json, time, functools, numpy as np, ffsim
from pyscf import gto, scf, mcscf, fci, lib
from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian, solve_sci_batch
lib.num_threads(6)
cfg = json.loads(sys.argv[1])
rng = np.random.default_rng(cfg.get("seed", 7))
if cfg["system"] == "n2":
    mol = gto.M(atom=f"N 0 0 0; N 0 0 {cfg['R']}", basis=cfg.get("basis","6-31g"), verbose=0)
    mf = scf.RHF(mol).run()
elif cfg["system"] == "co4o4":
    from pyscf import lib as L
    mol = L.chkfile.load_mol(cfg["chk"]); mf = scf.RHF(mol).density_fit(); mf.__dict__.update(L.chkfile.load(cfg["chk"], "scf"))
norb, ne = cfg["norb"], cfg["nelec"]
nelec = (ne//2, ne//2)
if cfg.get("mo") is not None:
    mo = np.load(cfg["mo"])
else:
    mo = mf.mo_coeff
cas = mcscf.CASCI(mf, norb, ne)
if cfg.get("mo") is not None: cas.mo_coeff = mo
h1, ecore = cas.get_h1eff(); h2 = cas.get_h2eff(); from pyscf import ao2mo; h2 = ao2mo.restore(1, h2, norb)
# exact references (singlet & triplet) in active space
t = time.time()
ref = {}
for name, ne_ in [("S0", nelec), ("S1", (nelec[0]+1, nelec[1]-1))]:
    # Ms=0 lowest root (check <S^2>~0) and Ms=1 lowest root (lowest state with S>=1)
    s = fci.direct_spin1.FCI()
    e, v = s.kernel(h1, h2, norb, ne_, nroots=1)
    ref[name] = float(e + ecore); ref[name+"_ss"] = float(fci.spin_op.spin_square0(v, norb, ne_)[0])
ref["fci_time_s"] = time.time() - t
ref["gap_ST_mHa"] = 1000*(ref["S1"] - ref["S0"])
# HF energy in active space
occ = np.zeros(norb); occ[:nelec[0]] = 1
ehf = float(np.einsum("ii", h1[:nelec[0],:nelec[0]])*2 + 2*np.einsum("iijj", h2[:nelec[0],:nelec[0],:nelec[0],:nelec[0]]) - np.einsum("ijji", h2[:nelec[0],:nelec[0],:nelec[0],:nelec[0]]) + ecore)
ref["HF"] = ehf
# CCSD in active space for LUCJ init
from pyscf import cc
mol_data_h = ffsim.MolecularHamiltonian(h1, h2, ecore)
fake = gto.M(); fake.nelectron = ne; fake.incore_anyway = True
mfa = scf.RHF(fake); mfa.get_hcore = lambda *a: h1; mfa.get_ovlp = lambda *a: np.eye(norb); mfa._eri = ao2mo.restore(8, h2, norb)
mfa.energy_nuc = lambda *a: ecore
mfa.kernel(); ccs = cc.CCSD(mfa); ccs.kernel()
ref["CCSD"] = float(ccs.e_tot)
try:
    ref["CCSD(T)"] = float(ccs.e_tot + ccs.ccsd_t())
except Exception as e: ref["CCSD(T)_err"] = repr(e)
# rotate CCSD amplitudes into original active basis? mfa MOs may differ from identity; transform t to original basis by using mfa.mo_coeff as orbital rotation
pairs_aa = [(p, p+1) for p in range(norb-1)]; pairs_ab = [(p, p) for p in range(0, norb, 4)]
ucj = ffsim.UCJOpSpinBalanced.from_t_amplitudes(ccs.t2, t1=ccs.t1, n_reps=cfg.get("n_reps",1), interaction_pairs=(pairs_aa, pairs_ab))
vec = ffsim.hartree_fock_state(norb, nelec)
vec = ffsim.apply_unitary(vec, ucj, norb=norb, nelec=nelec)
# circuit is expressed in mfa MO basis; rotate to active-space basis (mfa.mo_coeff is the rotation)
vec = ffsim.apply_orbital_rotation(vec, mfa.mo_coeff, norb=norb, nelec=nelec)
E_lucj = float(np.real(np.vdot(vec, ffsim.linear_operator(mol_data_h, norb=norb, nelec=nelec) @ vec)))
ref["LUCJ_ideal_expectation"] = E_lucj
shots = cfg["shots"]
def to_bool(strs): return np.array([[c == "1" for c in s] for s in strs], dtype=bool)
ideal = to_bool(ffsim.sample_state_vector(vec, norb=norb, nelec=nelec, shots=shots, seed=rng))
F = cfg["F"]; pro = cfg.get("p_ro", 0.012)
keep = rng.random(shots) < F
noisy = np.where(keep[:, None], ideal, rng.random((shots, 2*norb)) < 0.5)
noisy ^= rng.random(noisy.shape) < pro
uniform = rng.random((shots, 2*norb)) < 0.5
arms = {"ideal": ideal, "noisy_standin": noisy, "uniform": uniform}
out = {"cfg": cfg, "ref": ref, "arms": {}}
print(json.dumps(ref, indent=1), flush=True)
for arm, bits in arms.items():
    for spin in [None, 0.0]:
        t = time.time()
        solver = functools.partial(solve_sci_batch, spin_sq=spin)
        res = diagonalize_fermionic_hamiltonian(h1, h2, bits, samples_per_batch=cfg["spb"], norb=norb, nelec=nelec,
              num_batches=cfg.get("nb",3), max_iterations=cfg.get("iters",5), sci_solver=solver, symmetrize_spin=True, seed=11, max_dim=cfg.get("max_dim"))
        st = res.sci_state
        E = float(res.energy + ecore); ss = float(st.spin_square())
        dim = len(st.ci_strs_a) * len(st.ci_strs_b)
        r = dict(E=E, err_mHa=1000*(E-ref["S0"]), S2=ss, dim=dim, time_s=time.time()-t, n_correct_N=int(((bits[:, norb:].sum(1)==nelec[0]) & (bits[:, :norb].sum(1)==nelec[1])).sum()))
        out["arms"][f"{arm}|spin={spin}"] = r; print(arm, spin, r, flush=True)
    np.save(f"data/samples_{cfg['tag']}_{arm}.npy", np.packbits(bits, axis=1))
# matched-dimension classical arms: keep top-k alpha and beta strings by marginal weight
from pyscf.fci import cistring
from qiskit_addon_sqd.fermion import solve_sci
k = cfg.get("max_dim")
def topk_eval(name, civec, strs_a, strs_b):
    wa = (np.abs(civec)**2).sum(1); wb = (np.abs(civec)**2).sum(0)
    ia = np.sort(np.asarray(strs_a)[np.argsort(wa)[::-1][:k]]); ib = np.sort(np.asarray(strs_b)[np.argsort(wb)[::-1][:k]])
    for spin in [None, 0.0]:
        r = solve_sci((ia, ib), h1, h2, norb, nelec, spin_sq=spin)
        out["arms"][f"{name}|spin={spin}"] = dict(E=float(r.energy+ecore), err_mHa=1000*(r.energy+ecore-ref["S0"]), S2=float(r.sci_state.spin_square()), dim=len(ia)*len(ib))
        print(name, spin, out["arms"][f"{name}|spin={spin}"], flush=True)
if k:
    # oracle: top-k strings of the exact FCI ground state (best any sampler could do at this dim)
    e0, v0 = fci.direct_spin1.FCI().kernel(h1, h2, norb, nelec)
    sa = cistring.make_strings(range(norb), nelec[0]); sb = cistring.make_strings(range(norb), nelec[1])
    topk_eval("oracle_FCI_topk", v0, sa, sb)
    # classical heuristic: pyscf selected CI (CIPSI-like) then truncate to top-k strings
    sci = fci.SCI(); sci.select_cutoff = cfg.get("sci_cut", 1e-3); sci.ci_coeff_cutoff = cfg.get("sci_cut", 1e-3)
    e, v = sci.kernel(h1, h2, norb, nelec)
    topk_eval("classical_SCI_topk", np.asarray(v), v._strs[0], v._strs[1])
json.dump(out, open(f"data/dryrun_{cfg['tag']}.json", "w"), indent=1)

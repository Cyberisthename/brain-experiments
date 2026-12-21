# LOCKED ANALYSIS (SQD-SPIN-24). Runs once on QPU counts + controls. No IBM access.
# Usage: analysis.py <counts.json> [--bench]   (counts.json: {"Ms0": {bitstr: n}, "Ms1": {...}} ; bitstrings "b..a" (alpha on the right))
OUT=__import__("os").environ.get("OUT","run")
import sys, json, time, functools, numpy as np, ffsim
from pyscf import fci, lib
from pyscf.fci import cistring, spin_op
from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian, solve_sci_batch, solve_sci
lib.num_threads(int(__import__("os").environ.get("NTHREADS", "3")))
CFG = dict(D_list=[2500, 10000, 40000], k_list=[50, 100, 200], seeds={2500: [0,1,2,3,4], 10000: [0,1,2,3,4], 40000: [0,1,2,3,4]},
           samples_per_batch=20000, num_batches=1, max_iterations=3, shots_per_arm=50000, p_readout=0.0122, sci_cutoff=5e-4,
           spin_targets={"Ms0": 0.0, "Ms1": 2.0}, arm_seed=1234)
ref = json.load(open(OUT+"/system_ref.json")); H = np.load(OUT+"/hamiltonian.npz")
h1, h2, ecore = H["h1"], H["h2"], float(H["ecore"]); norb = ref["norb"]
FB = json.load(open(OUT+"/transpile_final.json"))["F_by_sector"]; F = FB
counts = json.load(open(sys.argv[1])); bench = "--bench" in sys.argv
rng = np.random.default_rng(CFG["arm_seed"])
def counts_to_bool(c):
    rows = []; 
    for b, n in c.items(): rows += [[ch == "1" for ch in b]] * n
    a = np.array(rows, dtype=bool); rng.shuffle(a); return a
def s2_moments(state, nel):
    # embed SCI vector into full FCI space, apply exact S^2 twice
    sa = cistring.make_strings(range(norb), nel[0]); sb = cistring.make_strings(range(norb), nel[1])
    full = np.zeros((len(sa), len(sb)))
    ia = np.searchsorted(sa, state.ci_strs_a); ib = np.searchsorted(sb, state.ci_strs_b)
    full[np.ix_(ia, ib)] = state.amplitudes; full /= np.linalg.norm(full)
    s2v = spin_op.contract_ss(full, norb, nel)
    m1 = float(np.vdot(full, s2v)); m2 = float(np.vdot(s2v, s2v))
    return m1, m2 - m1**2
arms = {}
for s in ["Ms0", "Ms1"]:
    nel = tuple(ref[s]["nelec"]); n = CFG["shots_per_arm"]
    vec = np.load(OUT+f"/lucj_vec_{s}.npy")
    strs = ffsim.sample_state_vector(vec, norb=norb, nelec=nel, shots=n, seed=rng)
    noiseless = np.array([[c == "1" for c in b] for b in strs], dtype=bool)
    keep = rng.random(n) < FB[s]
    stand = np.where(keep[:, None], noiseless, rng.random((n, 2*norb)) < 0.5); stand ^= rng.random(stand.shape) < CFG["p_readout"]
    arms[s] = {"qpu": counts_to_bool(counts[s]), "uniform": rng.random((n, 2*norb)) < 0.5, "noise_standin": stand, "noiseless": noiseless}
rows = []
def record(**r): rows.append(r); print(json.dumps(r), flush=True)
for s in ["Ms0", "Ms1"]:
    nel = tuple(ref[s]["nelec"]); Eex = ref[s]["E"]; sym = nel[0] == nel[1]
    # deterministic controls
    e0, v0 = fci.direct_spin1.FCI().kernel(h1, h2, norb, nel)
    sa = cistring.make_strings(range(norb), nel[0]); sb = cistring.make_strings(range(norb), nel[1])
    sci = fci.SCI(); sci.select_cutoff = CFG["sci_cutoff"]; sci.ci_coeff_cutoff = CFG["sci_cutoff"]
    es, vs = sci.kernel(h1, h2, norb, nel)
    det = {"oracle_FCI_topk": (np.asarray(v0), sa, sb), "classical_SCI_topk": (np.asarray(vs), vs._strs[0], vs._strs[1])}
    for D, k in zip(CFG["D_list"], CFG["k_list"]):
        for name, (cv, A, B) in det.items():
            wa = (cv**2).sum(1); wb = (cv**2).sum(0)
            ia = np.sort(np.asarray(A)[np.argsort(wa)[::-1][:k]]); ib = np.sort(np.asarray(B)[np.argsort(wb)[::-1][:k]])
            for spin in [None, CFG["spin_targets"][s]]:
                t = time.time(); r = solve_sci((ia, ib), h1, h2, norb, nel, spin_sq=spin)
                m1, var = s2_moments(r.sci_state, nel)
                record(sector=s, arm=name, D=D, seed=None, spin=spin, E=float(r.energy+ecore), err_mHa=1000*(r.energy+ecore-Eex), S2=m1, VarS2=var, dim=len(ia)*len(ib), t=time.time()-t)
        for arm, bits in arms[s].items():
            for seed in (CFG["seeds"][D][:1] if bench else CFG["seeds"][D]):
                for spin in [None, CFG["spin_targets"][s]]:
                    t = time.time()
                    res = diagonalize_fermionic_hamiltonian(h1, h2, bits, samples_per_batch=CFG["samples_per_batch"], norb=norb, nelec=nel,
                        num_batches=CFG["num_batches"], max_iterations=CFG["max_iterations"], sci_solver=functools.partial(solve_sci_batch, spin_sq=spin),
                        symmetrize_spin=sym, max_dim=k, seed=seed)
                    st = res.sci_state; m1, var = s2_moments(st, nel)
                    record(sector=s, arm=arm, D=D, seed=seed, spin=spin, E=float(res.energy+ecore), err_mHa=1000*(res.energy+ecore-Eex), S2=m1, VarS2=var,
                           dim=len(st.ci_strs_a)*len(st.ci_strs_b), t=time.time()-t)
            if bench: break
        if bench: break
    if bench: break
json.dump(dict(cfg=CFG, ref=ref, F=F, rows=rows), open(OUT+"/analysis_rows%s.json" % ("_bench" if bench else ""), "w"), indent=1)

# Offline transpile of LUCJ circuits onto ibm_fez target (no submission).
import pickle, json, numpy as np, ffsim, time, sys
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.transpiler import CouplingMap, Target
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
target = pickle.load(open("data/fez_target.pkl","rb"))
bad = {e for e,p in target["cz"].items() if p and p.error and p.error >= 0.01}
good_edges = [e for e in target["cz"].keys() if e not in bad and target["cz"][e] and target["cz"][e].error is not None]
# build reduced target: drop bad edges by using coupling_map restriction
cm = CouplingMap([list(e) for e in good_edges])
res = {}
rng = np.random.default_rng(0)
for norb in [int(x) for x in sys.argv[1].split(",")]:
  for n_reps in [1,2]:
    nelec = (norb//2, norb//2)
    pairs_aa = [(p,p+1) for p in range(norb-1)]
    pairs_ab = [(p,p) for p in range(0,norb,4)]
    op = ffsim.random.random_ucj_op_spin_balanced(norb, n_reps=n_reps, interaction_pairs=(pairs_aa,pairs_ab), with_final_orbital_rotation=True, seed=rng)
    q = QuantumRegister(2*norb)
    qc = QuantumCircuit(q)
    qc.append(ffsim.qiskit.PrepareHartreeFockJW(norb, nelec), q)
    qc.append(ffsim.qiskit.UCJOpSpinBalancedJW(op), q)
    qc.measure_all()
    t0=time.time()
    pm = generate_preset_pass_manager(optimization_level=3, target=target, seed_transpiler=1)
    pm.pre_init = ffsim.qiskit.PRE_INIT
    # restrict to good edges via layout scoring; check afterwards
    isa = pm.run(qc)
    ops = isa.count_ops()
    cz = ops.get("cz",0)
    d2 = isa.depth(lambda x: x.operation.num_qubits==2)
    dur = isa.estimate_duration(target, unit="s")
    used = sorted({isa.find_bit(qb).index for inst in isa.data for qb in inst.qubits if inst.operation.name!="barrier"})
    edges_used = {tuple(isa.find_bit(qb).index for qb in inst.qubits) for inst in isa.data if inst.operation.name=="cz"}
    errs = [target["cz"][e].error for e in edges_used if e in target["cz"]]
    nbad = sum(1 for e in edges_used if e in bad)
    logF = sum(np.log(1-target["cz"][tuple(isa.find_bit(qb).index for qb in inst.qubits)].error) for inst in isa.data if inst.operation.name=="cz")
    r = dict(norb=norb, n_reps=n_reps, qubits_logical=2*norb, physical_qubits_used=len(used), cz=cz, twoq_depth=d2, duration_us=dur*1e6,
             median_edge_err=float(np.median(errs)), bad_edges_used=nbad, est_cz_success_prob=float(np.exp(logF)), transpile_s=time.time()-t0)
    print(r, flush=True); res[f"{norb}_{n_reps}"]=r
json.dump(res, open(f"data/transpile_{sys.argv[1].replace(',','-')}.json","w"), indent=1)

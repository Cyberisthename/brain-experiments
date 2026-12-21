# SQD-SPIN-24 submit script. Default = DRY RUN (no submission). Pass --submit to send ONE job.
# Token only from env IBM_QUANTUM_TOKEN (never printed).
OUT=__import__("os").environ.get("OUT","run")
import os, sys, json, pickle, datetime, numpy as np, ffsim
from qiskit import qpy
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
SUBMIT = "--submit" in sys.argv
CAP_S, RESERVE_S, MAX_CZ, SHOTS, NRAND = 60, 90, 650, 50000, 50
now = lambda: datetime.datetime.now().astimezone().isoformat()
svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["IBM_QUANTUM_TOKEN"], instance="open-instance")
usage = svc.usage(); rem = usage["usage_remaining_seconds"]
log = {"t": now(), "submit_flag": SUBMIT, "usage_remaining_s": rem}
# never double-submit
if os.path.exists(OUT + "/job_id.txt"): sys.exit("ABORT: job_id.txt exists -> a job was already submitted")
recent = [j for j in svc.jobs(limit=10) if j.creation_date and j.creation_date.date() == datetime.date(2026, 11, 12)]
log["jobs_today_before"] = [j.job_id() for j in recent]
if recent: sys.exit(f"ABORT: jobs already exist today: {log['jobs_today_before']}")
if rem < CAP_S + RESERVE_S: sys.exit(f"ABORT: remaining {rem}s < {CAP_S + RESERVE_S}s")
# backend choice: fez unless kingston is >=20% better median CZ AND has <10 pending jobs
cands = {}
for name in ["ibm_fez", "ibm_kingston"]:
    b = svc.backend(name); errs = [p.error for p in b.target["cz"].values() if p and p.error is not None]
    cands[name] = dict(median_cz=float(np.median(errs)), pending=b.status().pending_jobs, operational=b.status().operational,
                       last_cal=str(b.properties().last_update_date))
log["candidates"] = cands
choice = "ibm_fez"
if cands["ibm_kingston"]["median_cz"] <= 0.8*cands["ibm_fez"]["median_cz"] and cands["ibm_kingston"]["pending"] < 10 and cands["ibm_kingston"]["operational"]:
    choice = "ibm_kingston"
backend = svc.backend(choice); target = backend.target; log["backend"] = choice
bad = {e for e, p in target["cz"].items() if p is None or p.error is None or p.error >= 0.01}
circs = pickle.load(open(OUT + "/circuits_logical.pkl", "rb"))
isa_list, tinfo = [], {}
for qc in circs:
    best = None
    for seed in range(1, 21):
        pm = generate_preset_pass_manager(optimization_level=3, target=target, seed_transpiler=seed); pm.pre_init = ffsim.qiskit.PRE_INIT
        isa = pm.run(qc)
        edges = [tuple(isa.find_bit(q).index for q in i.qubits) for i in isa.data if i.operation.name == "cz"]
        if any(e in bad for e in edges): continue
        cz = len(edges)
        if best is None or cz < best[1]: best = (isa, cz, edges, seed)
    if best is None: sys.exit(f"ABORT: no layout avoiding bad edges for {qc.name}")
    isa, cz, edges, seed = best
    if cz > MAX_CZ: sys.exit(f"ABORT: {qc.name} has {cz} CZ > {MAX_CZ}")
    F = float(np.exp(sum(np.log(1 - target["cz"][e].error) for e in edges)))
    layout = isa.layout.final_index_layout()
    tinfo[qc.name] = dict(cz=cz, twoq_depth=isa.depth(lambda x: x.operation.num_qubits == 2), duration_us=isa.estimate_duration(target, unit="s")*1e6,
                         F_cz_product=F, seed=seed, layout=layout, median_edge_err=float(np.median([target["cz"][e].error for e in edges])))
    isa_list.append(isa)
log["transpile"] = tinfo
per_shot_s = 250e-6 + max(t["duration_us"] for t in tinfo.values())*1e-6
log["est_exec_s"] = 2*SHOTS*per_shot_s; log["est_billed_s"] = log["est_exec_s"]*1.2
json.dump(dict(F_cz_product=tinfo["Ms0"]["F_cz_product"], F_by_sector={k: v["F_cz_product"] for k, v in tinfo.items()}, **tinfo), open(OUT + "/transpile_final.json", "w"), indent=1, default=str)
with open(OUT + "/circuits_isa.qpy", "wb") as fh: qpy.dump(isa_list, fh)
if log["est_billed_s"] > CAP_S: sys.exit(f"ABORT: estimate {log['est_billed_s']:.1f}s > cap")
sampler = SamplerV2(mode=backend)
o = sampler.options
o.default_shots = SHOTS; o.max_execution_time = CAP_S
o.dynamical_decoupling.enable = True; o.dynamical_decoupling.sequence_type = "XY4"
o.twirling.enable_gates = True; o.twirling.num_randomizations = NRAND; o.twirling.shots_per_randomization = SHOTS // NRAND
log["options"] = dict(default_shots=SHOTS, max_execution_time=CAP_S, dd="XY4", twirling=dict(gates=True, num_randomizations=NRAND, shots_per_randomization=SHOTS//NRAND))
if SUBMIT:
    job = sampler.run(isa_list)
    open(OUT + "/job_id.txt", "w").write(job.job_id()); log["job_id"] = job.job_id(); log["submitted_at"] = now()
    print("SUBMITTED", job.job_id(), flush=True)
else:
    log["dry_run"] = "sampler built, options set, run() NOT called"
json.dump(log, open(OUT + ("/submit_log.json" if SUBMIT else "/dryrun_submit_log.json"), "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in log.items() if k != "transpile"}, indent=1, default=str)); print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "layout"} for k, v in tinfo.items()}, indent=1))

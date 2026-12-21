# READ-ONLY: backend properties + usage. No job submission anywhere in this file.
import json, os, datetime, statistics
from qiskit_ibm_runtime import QiskitRuntimeService
svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["IBM_QUANTUM_TOKEN"], instance="open-instance")
out = {"queried_at_et": datetime.datetime.now().astimezone().isoformat(), "submitted": False}
try:
    out["usage"] = svc.usage()
except Exception as e:
    out["usage_err"] = repr(e)
for name in ["ibm_fez","ibm_kingston","ibm_marrakesh"]:
    b = svc.backend(name)
    t = b.target
    props = b.properties()
    cz = {}
    for (q0,q1), p in t["cz"].items():
        if p is not None and p.error is not None:
            cz[f"{q0}_{q1}"] = p.error
    def safe(f,q):
        try: return f(q)
        except Exception: return None
    t1 = [x for x in (safe(props.t1,q) for q in range(b.num_qubits)) if x]
    t2 = [x for x in (safe(props.t2,q) for q in range(b.num_qubits)) if x]
    ro = {q: safe(props.readout_error,q) for q in range(b.num_qubits)}
    ro = {q:v for q,v in ro.items() if v is not None}
    czd = [p.duration for p in t["cz"].values() if p and p.duration]
    md = t["measure"][(0,)].duration
    out[name] = {"last_update": str(props.last_update_date), "cz_err": cz, "readout_err": ro,
                 "median_cz": statistics.median(cz.values()), "n_cz_err_ge_1pct": sum(1 for v in cz.values() if v>=0.01),
                 "median_ro": statistics.median(ro.values()), "median_t1_us": statistics.median(t1)*1e6, "median_t2_us": statistics.median(t2)*1e6,
                 "cz_duration_ns": statistics.median(czd)*1e9, "meas_duration_ns": md*1e9,
                 "status": str(b.status().status_msg), "pending_jobs": b.status().pending_jobs}
    print(name, {k:v for k,v in out[name].items() if k not in ("cz_err","readout_err")})
print("usage", out.get("usage"), out.get("usage_err"))
json.dump(out, open("data/backend_readonly.json","w"), indent=1, default=str)
# also save fez target for offline transpile
import pickle
pickle.dump(svc.backend("ibm_fez").target, open("data/fez_target.pkl","wb"))

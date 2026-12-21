# Poll (sparingly) and save raw counts + metrics for the submitted job. Read-only besides result retrieval.
OUT=__import__("os").environ.get("OUT","run")
import os, sys, json, time
from qiskit_ibm_runtime import QiskitRuntimeService
svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["IBM_QUANTUM_TOKEN"], instance="open-instance")
jid = open(OUT + "/job_id.txt").read().strip(); job = svc.job(jid)
for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1):
    st = str(job.status()); print(time.strftime("%H:%M:%S"), st, flush=True)
    if st in ("DONE", "ERROR", "CANCELLED"): break
    time.sleep(120)
if st == "DONE":
    res = job.result()
    counts = {name: res[i].data.meas.get_counts() for i, name in enumerate(["Ms0", "Ms1"])}
    json.dump(counts, open(OUT + "/counts_qpu.json", "w"))
    m = job.metrics(); json.dump(m, open(OUT + "/job_metrics.json", "w"), indent=1, default=str)
    u = svc.usage(); json.dump(u, open(OUT + "/usage_after.json", "w"), indent=1, default=str)
    print("billed", m.get("usage"), "remaining", u["usage_remaining_seconds"], "shots", {k: sum(v.values()) for k, v in counts.items()})
elif st == "ERROR":
    print("ERROR", job.error_message())

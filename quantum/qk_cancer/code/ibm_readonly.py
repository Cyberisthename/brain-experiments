#!/usr/bin/env python3
"""READ-ONLY IBM query: instances (names only), usage, backend status. NO job submission. Never prints token."""
import os, json, datetime, sys
from qiskit_ibm_runtime import QiskitRuntimeService
svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["IBM_QUANTUM_TOKEN"])
out = {"queried_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
try:
    ins = svc.instances()
    out["instances"] = [{k: i.get(k) for k in ("name","plan","pricing_type") if isinstance(i, dict)} for i in ins]
except Exception as e:
    out["instances_err"] = repr(e)[:200]
try:
    u = dict(svc.usage())
    out["usage"] = {k: (str(v) if k=="usage_period" else v) for k,v in u.items() if k.startswith("usage_")}
except Exception as e:
    out["usage_err"] = repr(e)[:200]
try:
    out["backends"] = [{"name": b.name, "n_qubits": b.num_qubits, "pending": b.status().pending_jobs} for b in svc.backends(simulator=False, operational=True)]
except Exception as e:
    out["backends_err"] = repr(e)[:200]
json.dump(out, open("/workspace/qk_cancer/results/ibm_readonly.json","w"), indent=2)
print(json.dumps(out, indent=1))

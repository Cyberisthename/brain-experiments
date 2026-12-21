#!/usr/bin/env python3
"""EUREKA QPU validation collect — Amendment A1. Cap 40s; abort if rem-est < 300."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from qiskit import transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SHARE = ROOT / "share"
SHARE_COUNTS = SHARE / "counts"
DATA.mkdir(parents=True, exist_ok=True)
SHARE.mkdir(parents=True, exist_ok=True)
SHARE_COUNTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path("/workspace/ibmq/qdr")))
from circuits_qdr import Q_PRIMARY, ramsey_xy  # noqa: E402

ET = ZoneInfo("America/New_York")
BACKEND_NAME = "ibm_fez"
SHOTS = 1024
HARD_CAP = 40
ABORT_REMAINING_FLOOR = 300  # abort if remaining - estimate < 300
SEED = 20261103
NEW = [3.0, 12.0, 25.0, 45.0, 70.0, 90.0]
ANCHORS = [0.0, 40.0]
PRED_PATH = ROOT / "models/qpu_val_predictions_frozen.json"


def get_service():
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if not token:
        raise RuntimeError("IBM_QUANTUM_TOKEN not set")
    return QiskitRuntimeService(
        channel="ibm_quantum_platform", token=token, instance="open-instance"
    )


def usage_seconds(svc) -> dict:
    u = dict(svc.usage())
    return {
        "usage_consumed_seconds": u.get("usage_consumed_seconds"),
        "usage_remaining_seconds": u.get("usage_remaining_seconds"),
        "usage_limit_seconds": u.get("usage_limit_seconds"),
        "queried_at_utc": datetime.now(timezone.utc).isoformat(),
        "queried_at_et": datetime.now(ET).isoformat(),
    }


def normalize_counts(counts: dict, n: int) -> dict[str, int]:
    out = {}
    for k, v in counts.items():
        kk = str(k).replace(" ", "")
        if len(kk) < n:
            kk = kk.zfill(n)
        elif len(kk) > n:
            kk = kk[-n:]
        label = kk[::-1]
        out[label] = out.get(label, 0) + int(v)
    return out


def extract_counts(pub, n: int) -> dict[str, int]:
    try:
        raw = pub.data.meas.get_counts()
    except Exception:
        raw = None
        data = pub.data
        attrs = list(data.keys()) if hasattr(data, "keys") else dir(data)
        for a in attrs:
            if a.startswith("_"):
                continue
            try:
                obj = getattr(data, a)
            except Exception:
                continue
            if hasattr(obj, "get_counts"):
                raw = obj.get_counts()
                break
        if raw is None:
            raise RuntimeError("no counts")
    return normalize_counts(raw, n)


def map_circuit(qc, phys, backend):
    layout = {qc.qubits[i]: phys[i] for i in range(qc.num_qubits)}
    return transpile(
        qc,
        backend=backend,
        initial_layout=layout,
        optimization_level=0,
        seed_transpiler=7,
        scheduling_method="alap",
    )


def save_calibration(backend, path: Path):
    props = backend.properties()
    conf = backend.configuration()
    qubits = []
    for q in (Q_PRIMARY, 46, 44):
        try:
            qubits.append(
                {
                    "index": q,
                    "T1": props.t1(q),
                    "T2": props.t2(q),
                    "readout_error": props.readout_error(q),
                    "frequency": props.frequency(q),
                }
            )
        except Exception as e:
            qubits.append({"index": q, "error": type(e).__name__})
    snap = {
        "backend": backend.name,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "captured_at_et": datetime.now(ET).isoformat(),
        "dt": conf.dt,
        "num_qubits": conf.num_qubits,
        "qubits": qubits,
        "last_update": str(props.last_update_date),
    }
    path.write_text(json.dumps(snap, indent=2))
    return snap


def build_items():
    items = []
    for t in NEW + ANCHORS:
        role = "new" if t in NEW else "anchor"
        for basis in ("X", "Y"):
            qc = ramsey_xy(t, basis, "qpuval")
            items.append(
                {
                    "exp": "EUREKA_QPUVAL",
                    "kind": "ramsey",
                    "role": role,
                    "t_us": t,
                    "basis": basis,
                    "phys": [Q_PRIMARY],
                    "qc": qc,
                    "id": f"ramsey_{basis}_t{t:g}_qpuval",
                }
            )
    rng = np.random.default_rng(SEED)
    order = np.arange(len(items))
    rng.shuffle(order)
    shuffled = [items[i] for i in order]
    return shuffled, order.tolist()


def main():
    dry = "--dry-run" in sys.argv
    if not PRED_PATH.exists():
        print("ABORT: frozen predictions missing", PRED_PATH)
        sys.exit(3)
    pred = json.loads(PRED_PATH.read_text())
    pred_hash = pred.get("predictions_only_sha256")
    print(f"FROZEN predictions_only_sha256={pred_hash}", flush=True)

    svc = get_service()
    usage0 = usage_seconds(svc)
    (DATA / "usage_start_qpu_val.json").write_text(json.dumps(usage0, indent=2))
    (SHARE / "usage_start_qpu_val.json").write_text(json.dumps(usage0, indent=2))
    rem0 = int(usage0["usage_remaining_seconds"] or 0)
    consumed0 = int(usage0["usage_consumed_seconds"] or 0)
    print(f"USAGE start remaining={rem0}s consumed={consumed0}s", flush=True)

    items, order = build_items()
    n = len(items)
    # heuristic from prior fez ~0.22 s/circuit @1024 in multi-circ jobs; pad
    est = max(5.0, 0.28 * n * (SHOTS / 1024.0))
    est = min(est, HARD_CAP)  # for gate we still check against hard cap
    # Use conservative estimate for abort gate (don't underestimate)
    est_gate = max(est, 0.35 * n)  # more conservative
    est_gate = min(est_gate, HARD_CAP) if est_gate <= HARD_CAP else est_gate
    print(f"n_circuits={n} heuristic_est={est:.2f}s gate_est={est_gate:.2f}s", flush=True)

    if est_gate > HARD_CAP:
        print(f"ABORT: estimate {est_gate:.2f} > hard cap {HARD_CAP}")
        sys.exit(2)
    if rem0 - est_gate < ABORT_REMAINING_FLOOR:
        print(
            f"ABORT: remaining {rem0} - est {est_gate:.2f} = {rem0 - est_gate:.2f} < floor {ABORT_REMAINING_FLOOR}"
        )
        sys.exit(2)
    print(
        f"GATE OK: post-est remaining >= {rem0 - est_gate:.1f} (>= {ABORT_REMAINING_FLOOR}); cap {HARD_CAP}",
        flush=True,
    )

    backend = svc.backend(BACKEND_NAME)
    st = backend.status()
    print(f"backend {backend.name} status={st}", flush=True)
    cal = save_calibration(backend, DATA / "calibration_qpu_val.json")
    (SHARE / "calibration_qpu_val.json").write_text(json.dumps(cal, indent=2))

    pubs = []
    meta = []
    for d in items:
        tqc = map_circuit(d["qc"], d["phys"], backend)
        pubs.append(tqc)
        m = {k: v for k, v in d.items() if k != "qc"}
        m["transpiled_depth"] = tqc.depth()
        m["transpiled_size"] = tqc.size()
        meta.append(m)

    if dry:
        print(json.dumps({"dry_run": True, "n": n, "est": est, "order": order, "meta": meta}, indent=2))
        return

    # Re-check usage immediately before submit
    usage_pre = usage_seconds(svc)
    rem_pre = int(usage_pre["usage_remaining_seconds"] or 0)
    if rem_pre - est_gate < ABORT_REMAINING_FLOOR:
        print(f"ABORT pre-submit: rem {rem_pre} - est {est_gate} < {ABORT_REMAINING_FLOOR}")
        sys.exit(2)

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = SHOTS
    t0 = time.time()
    job = sampler.run(pubs)
    jid = job.job_id()
    submitted_utc = datetime.now(timezone.utc).isoformat()
    submitted_et = datetime.now(ET).isoformat()
    print(f"SUBMITTED eureka_qpu_val id={jid} n={n} shots={SHOTS}", flush=True)

    # update wall gap at submit into a sidecar
    train_done = datetime.fromisoformat(pred["train_job_A_completed_et"])
    gap_submit = (datetime.now(ET) - train_done).total_seconds()
    (DATA / "submit_meta_qpu_val.json").write_text(
        json.dumps(
            {
                "job_id": jid,
                "submitted_et": submitted_et,
                "wall_clock_gap_seconds_at_submit": gap_submit,
                "predictions_only_sha256": pred_hash,
                "order_seed": SEED,
                "shuffle_order": order,
            },
            indent=2,
        )
    )

    result = job.result()
    wall = time.time() - t0
    counts = {}
    for i, pub in enumerate(result):
        ncl = items[i]["qc"].num_clbits
        c = extract_counts(pub, ncl)
        counts[items[i]["id"]] = c

    counts_path = DATA / "counts_eureka_qpu_val.json"
    counts_path.write_text(json.dumps(counts, indent=2))
    (SHARE_COUNTS / "counts_eureka_qpu_val.json").write_text(json.dumps(counts, indent=2))

    metrics = {}
    try:
        metrics = dict(job.metrics()) if hasattr(job, "metrics") else {}
    except Exception as e:
        metrics = {"error": str(e)}

    usage1 = usage_seconds(svc)
    rem1 = int(usage1["usage_remaining_seconds"] or 0)
    consumed1 = int(usage1["usage_consumed_seconds"] or 0)
    used = consumed1 - consumed0
    (DATA / "usage_after_qpu_val.json").write_text(json.dumps(usage1, indent=2))
    (SHARE / "usage_after_qpu_val.json").write_text(json.dumps(usage1, indent=2))

    info = {
        "job_name": "eureka_qpu_val",
        "job_id": jid,
        "backend": backend.name,
        "shots": SHOTS,
        "n_circuits": n,
        "submitted_utc": submitted_utc,
        "submitted_et": submitted_et,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "completed_et": datetime.now(ET).isoformat(),
        "wall_seconds": wall,
        "metrics": metrics,
        "meta": meta,
        "shuffle_order": order,
        "seed": SEED,
        "predictions_only_sha256": pred_hash,
        "wall_clock_gap_seconds_at_submit": gap_submit,
        "usage_start": usage0,
        "usage_after": usage1,
        "qpu_seconds_used_this_job": used,
        "remaining_after": rem1,
        "hard_cap": HARD_CAP,
        "abort_floor": ABORT_REMAINING_FLOOR,
    }
    (DATA / "job_eureka_qpu_val.json").write_text(json.dumps(info, indent=2))
    (SHARE / "job_eureka_qpu_val.json").write_text(json.dumps(info, indent=2))
    print(
        json.dumps(
            {
                "job_id": jid,
                "qpu_seconds_used": used,
                "remaining_after": rem1,
                "wall_s": round(wall, 1),
                "n_counts": len(counts),
            },
            indent=2,
        ),
        flush=True,
    )
    if used > HARD_CAP:
        print(f"WARNING: used {used}s > hard cap {HARD_CAP}", flush=True)
    if rem1 < ABORT_REMAINING_FLOOR:
        print(f"WARNING: remaining {rem1} < floor {ABORT_REMAINING_FLOOR}", flush=True)


if __name__ == "__main__":
    main()

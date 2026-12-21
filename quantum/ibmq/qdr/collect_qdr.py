#!/usr/bin/env python3
"""QPU collection for QDR: dry_run first, A then B, C only if budget remains."""
from __future__ import annotations

import argparse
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
DATA.mkdir(parents=True, exist_ok=True)
SHARE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
from circuits_qdr import (
    Q_NEIGHBOR,
    Q_PRIMARY,
    build_exp_a,
    build_exp_b,
    build_exp_c,
    export_circuits,
    meta_without_qc,
)

PROJECT_HARD_CAP = 240
RESERVE_SECONDS = 150
SHOTS = 1024
BACKEND_NAME = "ibm_fez"
ET = ZoneInfo("America/New_York")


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
        label = kk[::-1]  # qubit0 leftmost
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
    for q in (Q_PRIMARY, Q_NEIGHBOR, 44, 37):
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
    gates = []
    for g in props.gates:
        if any(q in (Q_PRIMARY, Q_NEIGHBOR, 44) for q in g.qubits):
            gates.append(
                {
                    "gate": g.gate,
                    "qubits": list(g.qubits),
                    "parameters": {p.name: p.value for p in g.parameters},
                }
            )
    snap = {
        "backend": backend.name,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "captured_at_et": datetime.now(ET).isoformat(),
        "dt": conf.dt,
        "num_qubits": conf.num_qubits,
        "qubits": qubits,
        "gates_sample": gates[:80],
        "last_update": str(props.last_update_date),
    }
    path.write_text(json.dumps(snap, indent=2))
    # also copy prior fez cal reference
    prior = Path("/workspace/ibmq/qec_map/data/calibration_current_fez.json")
    if prior.exists():
        (SHARE / "calibration_prior_qec_map.json").write_bytes(prior.read_bytes())
    return snap


def can_submit(svc, start_consumed: int, estimate: float | None = None) -> tuple[bool, dict]:
    u = usage_seconds(svc)
    spent = int((u["usage_consumed_seconds"] or 0) - start_consumed)
    rem = int(u["usage_remaining_seconds"] or 0)
    ok = spent < PROJECT_HARD_CAP and rem > RESERVE_SECONDS
    if estimate is not None and ok:
        # leave reserve after estimated spend
        ok = (rem - estimate) >= RESERVE_SECONDS and (spent + estimate) <= PROJECT_HARD_CAP
    return ok, {"usage": u, "project_spent": spent, "ok": ok, "estimate": estimate}


def run_job(svc, backend, items, job_name: str, shots: int, dry_run: bool):
    pubs = []
    meta = []
    for d in items:
        tqc = map_circuit(d["qc"], d["phys"], backend)
        pubs.append(tqc)
        m = {k: v for k, v in d.items() if k != "qc"}
        m["transpiled_depth"] = tqc.depth()
        m["transpiled_size"] = tqc.size()
        meta.append(m)

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = shots

    if dry_run:
        # Transpile-only estimate; NEVER submit in dry_run.
        # Prior ibm_fez batches charged ~0.15–0.35 s/circuit @1024 in multi-circuit jobs.
        durations = []
        for tqc in pubs:
            d = getattr(tqc, "duration", None)
            if d is not None:
                durations.append(float(d) * float(backend.dt))
        circ_time = sum(durations) if durations else None
        # QPU lock time is not just sum of durations; use conservative heuristic + circuit time floor
        est_s = max(5.0, 0.22 * len(pubs) * (shots / 1024.0))
        if circ_time is not None:
            est_s = max(est_s, circ_time * shots * 0.15)  # loose lower bound
        print(json.dumps({
            "dry_run": True,
            "job": job_name,
            "n_circuits": len(pubs),
            "shots": shots,
            "heuristic_seconds": round(est_s, 2),
            "sum_circuit_durations_s": None if circ_time is None else round(circ_time, 6),
            "mean_transpiled_depth": round(sum(m["transpiled_depth"] for m in meta) / max(1, len(meta)), 2),
        }))
        return {
            "dry_run": True,
            "job_name": job_name,
            "n_circuits": len(pubs),
            "shots": shots,
            "heuristic_seconds": est_s,
            "meta": meta,
        }

    t0 = time.time()
    job = sampler.run(pubs)
    jid = job.job_id()
    submitted_utc = datetime.now(timezone.utc).isoformat()
    submitted_et = datetime.now(ET).isoformat()
    print(f"SUBMITTED {job_name} id={jid} n={len(pubs)} shots={shots}", flush=True)
    result = job.result()
    wall = time.time() - t0
    counts = {}
    for i, pub in enumerate(result):
        ncl = items[i]["qc"].num_clbits
        c = extract_counts(pub, ncl)
        counts[items[i]["id"]] = c
        # also save bits npy
        rows = []
        for s, cnt in c.items():
            bits = [1 if ch == "1" else 0 for ch in s]
            rows.extend([bits] * cnt)
        if rows:
            np.save(DATA / f"bits_{items[i]['id']}.npy", np.asarray(rows, dtype=np.int8))

    counts_path = DATA / f"counts_{job_name}.json"
    counts_path.write_text(json.dumps(counts, indent=2))
    (SHARE / "counts" / f"counts_{job_name}.json").write_text(json.dumps(counts, indent=2))

    metrics = {}
    try:
        metrics = dict(job.metrics()) if hasattr(job, "metrics") else {}
    except Exception:
        metrics = {}

    info = {
        "job_name": job_name,
        "job_id": jid,
        "backend": backend.name,
        "shots": shots,
        "n_circuits": len(pubs),
        "submitted_utc": submitted_utc,
        "submitted_et": submitted_et,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "completed_et": datetime.now(ET).isoformat(),
        "wall_seconds": wall,
        "metrics": metrics,
        "meta": meta,
    }
    (DATA / f"job_{job_name}.json").write_text(json.dumps(info, indent=2))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-c", action="store_true", help="Do not run Job C even if budget remains")
    ap.add_argument("--only", choices=["A", "B", "C", "all"], default="all")
    args = ap.parse_args()

    svc = get_service()
    usage0 = usage_seconds(svc)
    (DATA / "usage_start.json").write_text(json.dumps(usage0, indent=2))
    (SHARE / "usage_start.json").write_text(json.dumps(usage0, indent=2))
    start_consumed = int(usage0["usage_consumed_seconds"] or 0)
    rem0 = int(usage0["usage_remaining_seconds"] or 0)
    print(f"USAGE start remaining={rem0}s consumed={start_consumed}s", flush=True)
    if rem0 <= RESERVE_SECONDS:
        print("ABORT: remaining <= reserve before any submit")
        sys.exit(2)

    # backend
    try:
        backend = svc.backend(BACKEND_NAME)
        st = backend.status()
        if not st.operational:
            raise RuntimeError(f"{BACKEND_NAME} not operational: {st.status_msg}")
    except Exception as e:
        print(f"fez unavailable ({e}); trying ibm_marrakesh")
        backend = svc.backend("ibm_marrakesh")

    snap = save_calibration(backend, SHARE / "calibration_snapshot.json")
    (DATA / "calibration_snapshot.json").write_text(json.dumps(snap, indent=2))
    print(f"BACKEND {backend.name} dt={snap.get('dt')}", flush=True)

    items_a = build_exp_a()
    items_b = build_exp_b()
    items_c = build_exp_c()
    export_circuits(items_a + items_b + items_c, SHARE / "circuits")
    (DATA / "circuit_meta.json").write_text(
        json.dumps(
            {
                "A": meta_without_qc(items_a),
                "B": meta_without_qc(items_b),
                "C": meta_without_qc(items_c),
                "counts": {"A": len(items_a), "B": len(items_b), "C": len(items_c)},
            },
            indent=2,
        )
    )

    jobs_log = []

    def maybe_run(label, items):
        ok, gate = can_submit(svc, start_consumed)
        if not ok and not args.dry_run:
            print(f"SKIP {label}: usage gate {gate}")
            return None
        # dry-run estimate
        est = run_job(svc, backend, items, label, SHOTS, dry_run=True)
        jobs_log.append(est)
        if args.dry_run:
            return est
        ok2, gate2 = can_submit(svc, start_consumed, estimate=float(est["heuristic_seconds"]))
        if not ok2:
            print(f"SKIP {label}: post-estimate gate {gate2}")
            return None
        info = run_job(svc, backend, items, label, SHOTS, dry_run=False)
        # usage after
        u = usage_seconds(svc)
        info["usage_after"] = u
        info["project_spent_after"] = int((u["usage_consumed_seconds"] or 0) - start_consumed)
        jobs_log.append({"completed": info["job_name"], "job_id": info["job_id"], "spent": info["project_spent_after"]})
        (DATA / "jobs_log.json").write_text(json.dumps(jobs_log, indent=2))
        (SHARE / "jobs.json").write_text(json.dumps(jobs_log, indent=2))
        print(f"DONE {label} spent={info['project_spent_after']}s rem={u['usage_remaining_seconds']}s", flush=True)
        if info["project_spent_after"] >= PROJECT_HARD_CAP or int(u["usage_remaining_seconds"] or 0) <= RESERVE_SECONDS:
            print("STOP: cap or reserve hit")
            return info
        return info

    order = []
    if args.only in ("A", "all"):
        order.append(("A_ramsey", items_a))
    if args.only in ("B", "all"):
        order.append(("B_process", items_b))
    if args.only == "C":
        order.append(("C_zz", items_c))

    results = {}
    for name, items in order:
        r = maybe_run(name, items)
        results[name] = r is not None and not (isinstance(r, dict) and r.get("dry_run") and args.dry_run)
        if r is None:
            break
        if args.dry_run:
            continue
        # stop flag via usage
        u = usage_seconds(svc)
        spent = int((u["usage_consumed_seconds"] or 0) - start_consumed)
        if spent >= PROJECT_HARD_CAP or int(u["usage_remaining_seconds"] or 0) <= RESERVE_SECONDS:
            break

    # Job C only if budget and not skipped
    if args.only == "all" and not args.skip_c and not args.dry_run:
        ok, gate = can_submit(svc, start_consumed, estimate=0.25 * len(items_c))
        print(f"C budget check: {gate}")
        if ok:
            maybe_run("C_zz", items_c)
        else:
            print("SKIP C_zz: insufficient budget after A/B")
    elif args.only == "all" and args.dry_run:
        maybe_run("C_zz", items_c)

    usage_f = usage_seconds(svc)
    summary = {
        "usage_start": usage0,
        "usage_final": usage_f,
        "project_spent_seconds": int((usage_f["usage_consumed_seconds"] or 0) - start_consumed),
        "backend": backend.name,
        "dry_run": args.dry_run,
        "shots": SHOTS,
        "jobs": jobs_log,
    }
    (DATA / "usage_final.json").write_text(json.dumps(summary, indent=2))
    (SHARE / "usage.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("project_spent_seconds", "dry_run", "backend")}, indent=2))
    print(f"remaining={usage_f['usage_remaining_seconds']}s")


if __name__ == "__main__":
    main()

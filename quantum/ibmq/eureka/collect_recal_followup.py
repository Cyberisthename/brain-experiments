#!/usr/bin/env python3
"""EUREKA A2 recalibration drift follow-up collect. Cap 25s total both blocks."""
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
SHARE_COUNTS = SHARE / "counts"
for p in (DATA, SHARE, SHARE_COUNTS):
    p.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path("/workspace/ibmq/qdr")))
from circuits_qdr import Q_PRIMARY, ramsey_xy  # noqa: E402

ET = ZoneInfo("America/New_York")
BACKEND_NAME = "ibm_fez"
SHOTS = 1024
HARD_CAP_TOTAL = 25
ABORT_REMAINING_FLOOR = 90
ANCHORS = [0.0, 20.0, 40.0, 60.0]
HELD_OUT = [8.0, 15.0, 35.0, 50.0, 75.0, 95.0]
WAIT_RECAL_SEC = 20 * 60  # max wait for last_update change after A
POLL_SEC = 60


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
        entry = {"index": q}
        try:
            entry["T1"] = props.t1(q)
        except Exception as e:
            entry["T1_error"] = type(e).__name__
        try:
            entry["T2"] = props.t2(q)
        except Exception as e:
            entry["T2_error"] = type(e).__name__
        try:
            entry["readout_error"] = props.readout_error(q)
        except Exception as e:
            entry["readout_error_error"] = type(e).__name__
        try:
            entry["frequency"] = props.frequency(q)
        except Exception as e:
            entry["frequency_error"] = type(e).__name__
        qubits.append(entry)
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


def build_items(tag: str, seed: int):
    items = []
    for t in ANCHORS + HELD_OUT:
        role = "anchor" if t in ANCHORS else "held"
        for basis in ("X", "Y"):
            qc = ramsey_xy(t, basis, tag)
            items.append(
                {
                    "exp": "EUREKA_RECAL",
                    "kind": "ramsey",
                    "role": role,
                    "t_us": t,
                    "basis": basis,
                    "phys": [Q_PRIMARY],
                    "qc": qc,
                    "id": f"ramsey_{basis}_t{t:g}_{tag}",
                }
            )
    rng = np.random.default_rng(seed)
    order = np.arange(len(items))
    rng.shuffle(order)
    shuffled = [items[i] for i in order]
    return shuffled, order.tolist()


def run_block(svc, block: str, used_so_far: int, dry: bool) -> tuple[dict, int]:
    tag = f"recal{block}"
    seed = 20261105 if block == "A" else 20261106
    usage0 = usage_seconds(svc)
    (DATA / f"usage_start_recal_{block}.json").write_text(json.dumps(usage0, indent=2))
    (SHARE / f"usage_start_recal_{block}.json").write_text(json.dumps(usage0, indent=2))
    rem0 = int(usage0["usage_remaining_seconds"] or 0)
    consumed0 = int(usage0["usage_consumed_seconds"] or 0)
    print(f"[{block}] USAGE start remaining={rem0}s consumed={consumed0}s used_so_far={used_so_far}", flush=True)

    items, order = build_items(tag, seed)
    n = len(items)
    rem_cap = HARD_CAP_TOTAL - used_so_far
    est = max(5.0, 0.35 * n * (SHOTS / 1024.0))
    est_gate = min(max(est, 0.40 * n), rem_cap if rem_cap > 0 else HARD_CAP_TOTAL)
    print(f"[{block}] n_circuits={n} est={est:.2f}s gate_est={est_gate:.2f}s rem_cap={rem_cap}", flush=True)

    if used_so_far >= HARD_CAP_TOTAL:
        print(f"ABORT: already used {used_so_far} >= hard cap {HARD_CAP_TOTAL}")
        sys.exit(2)
    if est_gate > rem_cap:
        print(f"ABORT: est {est_gate:.2f} > remaining cap {rem_cap}")
        sys.exit(2)
    if rem0 - est_gate < ABORT_REMAINING_FLOOR:
        print(
            f"ABORT: remaining {rem0} - est {est_gate:.2f} = {rem0 - est_gate:.2f} < floor {ABORT_REMAINING_FLOOR}"
        )
        sys.exit(2)
    print(f"[{block}] GATE OK", flush=True)

    backend = svc.backend(BACKEND_NAME)
    st = backend.status()
    print(f"[{block}] backend {backend.name} operational={st.operational} pending={st.pending_jobs}", flush=True)
    cal = save_calibration(backend, DATA / f"calibration_recal_{block}.json")
    (SHARE / f"calibration_recal_{block}.json").write_text(json.dumps(cal, indent=2))
    print(f"[{block}] last_update={cal['last_update']}", flush=True)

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
        info = {
            "dry_run": True,
            "block": block,
            "n": n,
            "est": est,
            "order": order,
            "meta": meta,
            "last_update": cal["last_update"],
        }
        print(json.dumps(info, indent=2))
        return info, 0

    usage_pre = usage_seconds(svc)
    rem_pre = int(usage_pre["usage_remaining_seconds"] or 0)
    if rem_pre - est_gate < ABORT_REMAINING_FLOOR:
        print(f"ABORT pre-submit: rem {rem_pre} - est {est_gate} < {ABORT_REMAINING_FLOOR}")
        sys.exit(2)
    if used_so_far + est_gate > HARD_CAP_TOTAL:
        print(f"ABORT pre-submit: used_so_far+est {used_so_far + est_gate} > {HARD_CAP_TOTAL}")
        sys.exit(2)

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = SHOTS
    t0 = time.time()
    job = sampler.run(pubs)
    jid = job.job_id()
    submitted_et = datetime.now(ET).isoformat()
    print(f"[{block}] SUBMITTED id={jid} n={n} shots={SHOTS}", flush=True)

    result = job.result()
    wall = time.time() - t0
    counts = {}
    for i, pub in enumerate(result):
        ncl = items[i]["qc"].num_clbits
        c = extract_counts(pub, ncl)
        counts[items[i]["id"]] = c

    counts_path = DATA / f"counts_recal_{block}.json"
    counts_path.write_text(json.dumps(counts, indent=2))
    (SHARE_COUNTS / f"counts_recal_{block}.json").write_text(json.dumps(counts, indent=2))

    metrics = {}
    try:
        metrics = dict(job.metrics()) if hasattr(job, "metrics") else {}
    except Exception as e:
        metrics = {"error": str(e)}

    usage1 = usage_seconds(svc)
    rem1 = int(usage1["usage_remaining_seconds"] or 0)
    consumed1 = int(usage1["usage_consumed_seconds"] or 0)
    used = consumed1 - consumed0
    (DATA / f"usage_after_recal_{block}.json").write_text(json.dumps(usage1, indent=2))
    (SHARE / f"usage_after_recal_{block}.json").write_text(json.dumps(usage1, indent=2))

    info = {
        "job_name": f"eureka_recal_{block}",
        "block": block,
        "job_id": jid,
        "backend": backend.name,
        "shots": SHOTS,
        "n_circuits": n,
        "anchors": ANCHORS,
        "held_out": HELD_OUT,
        "submitted_et": submitted_et,
        "completed_et": datetime.now(ET).isoformat(),
        "wall_seconds": wall,
        "metrics": metrics,
        "meta": meta,
        "shuffle_order": order,
        "seed": seed,
        "calibration_last_update": cal["last_update"],
        "usage_start": usage0,
        "usage_after": usage1,
        "qpu_seconds_used_this_job": used,
        "remaining_after": rem1,
        "hard_cap_total": HARD_CAP_TOTAL,
        "abort_floor": ABORT_REMAINING_FLOOR,
        "used_so_far_before": used_so_far,
        "used_so_far_after": used_so_far + used,
    }
    (DATA / f"job_recal_{block}.json").write_text(json.dumps(info, indent=2))
    (SHARE / f"job_recal_{block}.json").write_text(json.dumps(info, indent=2))
    print(
        json.dumps(
            {
                "block": block,
                "job_id": jid,
                "qpu_seconds_used": used,
                "remaining_after": rem1,
                "wall_s": round(wall, 1),
                "n_counts": len(counts),
                "last_update": cal["last_update"],
            },
            indent=2,
        ),
        flush=True,
    )
    if used_so_far + used > HARD_CAP_TOTAL:
        print(f"WARNING: cumulative used {used_so_far + used} > hard cap {HARD_CAP_TOTAL}", flush=True)
    if rem1 < ABORT_REMAINING_FLOOR:
        print(f"WARNING: remaining {rem1} < floor {ABORT_REMAINING_FLOOR}", flush=True)
    return info, used


def wait_for_recal_or_timeout(svc, last_update_a: str, wait_sec: int = WAIT_RECAL_SEC) -> dict:
    """Poll up to wait_sec for properties().last_update_date to change."""
    t0 = time.time()
    changed = False
    last_seen = last_update_a
    polls = []
    print(f"[wait] polling for recalibration change from {last_update_a} up to {wait_sec}s", flush=True)
    while time.time() - t0 < wait_sec:
        backend = svc.backend(BACKEND_NAME)
        props = backend.properties()
        lud = str(props.last_update_date)
        now_et = datetime.now(ET).isoformat()
        polls.append({"et": now_et, "last_update": lud})
        print(f"[wait] {now_et} last_update={lud}", flush=True)
        if lud != last_update_a:
            changed = True
            last_seen = lud
            break
        time.sleep(POLL_SEC)
    return {
        "waited_seconds": round(time.time() - t0, 1),
        "recalibration_boundary_crossed": changed,
        "last_update_A": last_update_a,
        "last_update_after_wait": last_seen,
        "polls": polls,
        "note": (
            "Block B will run after a detected recalibration."
            if changed
            else "No recalibration within wait; Block B runs as time-separated same-epoch control (H-A2.3)."
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--block", choices=["A", "B", "both"], default="both")
    ap.add_argument("--skip-wait", action="store_true", help="do not wait for recal between A and B")
    ap.add_argument("--wait-sec", type=int, default=WAIT_RECAL_SEC)
    args = ap.parse_args()
    wait_sec = args.wait_sec

    svc = get_service()
    used = 0
    wait_info = None

    if args.block in ("A", "both"):
        info_a, used_a = run_block(svc, "A", used, args.dry_run)
        used += used_a
        if args.block == "both" and not args.dry_run:
            if args.skip_wait:
                wait_info = {
                    "waited_seconds": 0,
                    "recalibration_boundary_crossed": False,
                    "last_update_A": info_a.get("calibration_last_update"),
                    "note": "wait skipped by flag; Block B is time-adjacent same-epoch",
                }
            else:
                wait_info = wait_for_recal_or_timeout(svc, info_a["calibration_last_update"], wait_sec)
            (DATA / "recal_wait.json").write_text(json.dumps(wait_info, indent=2))
            (SHARE / "recal_wait.json").write_text(json.dumps(wait_info, indent=2))

    if args.block in ("B", "both"):
        if args.block == "B":
            # resume: read prior A usage
            ja = json.loads((DATA / "job_recal_A.json").read_text())
            used = int(ja.get("qpu_seconds_used_this_job") or 0)
        info_b, used_b = run_block(svc, "B", used, args.dry_run)
        used += used_b

    summary = {
        "total_qpu_seconds_used": used,
        "hard_cap": HARD_CAP_TOTAL,
        "wait": wait_info,
        "completed_et": datetime.now(ET).isoformat(),
    }
    (DATA / "recal_collect_summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

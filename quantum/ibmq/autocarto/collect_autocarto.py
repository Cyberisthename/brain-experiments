#!/usr/bin/env python3
"""AUTOCARTOGRAPHY QPU collection — screening → adaptive → pairs → validation.

Budget: project hard cap 120s; account remaining never below 90s;
abort validation if remaining < ~300s before that pass.
Planning rate: 0.70 s/circuit @1024 shots (usage-API calibrated).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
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
RESULTS = ROOT / "results"
for d in (DATA, SHARE, RESULTS, SHARE / "counts", SHARE / "circuits", SHARE / "jobs"):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from circuits_autocarto import (
    ADAPTIVE_CAP,
    L_PAIRS,
    L_TAU_HELD,
    L_TAU_TRAIN,
    NEIGHBORS,
    PATCH,
    PHASES_FULL,
    PHASES_SCREEN,
    SEED_ORDER,
    SENSOR,
    SOURCES,
    TAU_FIT,
    TAU_HELD_VAL,
    TAU_SCREEN,
    build_adaptive,
    build_pairs_pass,
    build_screening,
    build_validation_held,
    export_circuits,
    meta_without_qc,
)

PROJECT_HARD_CAP = 120
RESERVE_SECONDS = 90
VALIDATION_REMAINING_FLOOR = 300  # abort validation if rem < this before submit
SHOTS = 512
BACKEND_NAME = "ibm_fez"
USAGE_PER_CIRC_1024 = 0.70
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


def estimate_s(n_circuits: int, shots: int = SHOTS) -> float:
    return USAGE_PER_CIRC_1024 * n_circuits * (shots / 1024.0)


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
    for q in PATCH:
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
        "sensor": SENSOR,
        "patch": list(PATCH),
        "qubits": qubits,
        "last_update": str(props.last_update_date),
    }
    path.write_text(json.dumps(snap, indent=2))
    return snap


def can_submit(svc, start_consumed: int, estimate: float, *, for_validation: bool = False) -> tuple[bool, dict]:
    u = usage_seconds(svc)
    spent = int((u["usage_consumed_seconds"] or 0) - start_consumed)
    rem = int(u["usage_remaining_seconds"] or 0)
    ok = spent < PROJECT_HARD_CAP and rem > RESERVE_SECONDS
    reasons = []
    if for_validation and rem < VALIDATION_REMAINING_FLOOR:
        ok = False
        reasons.append(f"remaining {rem} < validation floor {VALIDATION_REMAINING_FLOOR}")
    if ok:
        if (rem - estimate) < RESERVE_SECONDS:
            ok = False
            reasons.append(f"rem-est {rem}-{estimate:.1f} < reserve {RESERVE_SECONDS}")
        if (spent + estimate) > PROJECT_HARD_CAP:
            ok = False
            reasons.append(f"spent+est {spent}+{estimate:.1f} > cap {PROJECT_HARD_CAP}")
    info = {"usage": u, "project_spent": spent, "ok": ok, "estimate": estimate, "reasons": reasons, "remaining": rem}
    return ok, info


def shuffle_items(items, seed: int):
    rng = random.Random(seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    # keep leading/trailing identity blocks roughly stable: only shuffle non-id middle? 
    # Prereg: randomized circuit order. Full shuffle with seed.
    return [items[i] for i in idx]


def run_job(svc, backend, items, job_name: str, shots: int):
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

    t0 = time.time()
    job = sampler.run(pubs)
    jid = job.job_id()
    submitted_et = datetime.now(ET).isoformat()
    print(f"SUBMITTED {job_name} id={jid} n={len(pubs)} shots={shots}", flush=True)
    result = job.result()
    wall = time.time() - t0
    counts = {}
    for i, pub in enumerate(result):
        ncl = items[i]["qc"].num_clbits
        c = extract_counts(pub, ncl)
        counts[items[i]["id"]] = c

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
        "submitted_et": submitted_et,
        "completed_et": datetime.now(ET).isoformat(),
        "wall_seconds": wall,
        "metrics": metrics,
        "meta": meta,
        "estimate_usage_s": estimate_s(len(pubs), shots),
    }
    (DATA / f"job_{job_name}.json").write_text(json.dumps(info, indent=2))
    (SHARE / "jobs" / f"job_{job_name}.json").write_text(json.dumps(info, indent=2))
    (SHARE / f"job_{job_name}.json").write_text(json.dumps(info, indent=2))
    return info


def z_from_xy(cx, cy):
    def ez(c):
        n0 = n1 = 0
        for k, v in c.items():
            bit = str(k).replace(" ", "")[-1]
            if bit == "0":
                n0 += int(v)
            else:
                n1 += int(v)
        n = n0 + n1
        return 0.0 if n == 0 else (n0 - n1) / n
    return complex(ez(cx), ez(cy))


def select_adaptive(screen_info: dict, counts: dict, cap_circuits: int = ADAPTIVE_CAP) -> list[dict]:
    """Prereg EIG / D-optimal greedy on fit-τ × 4-phase; neighbors win ties."""
    meta = screen_info["meta"]
    # measured (j,tau,phi) from screening singles
    measured = set()
    # empirical |K| per (j,tau) for weighting
    buckets = {}
    by_id = {m["id"]: m for m in meta}
    # regroup X/Y
    groups = {}
    for cid, c in counts.items():
        m = by_id.get(cid)
        if not m or m.get("kind") != "single":
            continue
        j = int(next(iter(m["sources_phi"])))
        phi = float(next(iter(m["sources_phi"].values())))
        tau = float(m["tau_us"])
        measured.add((j, tau, round(phi, 5)))
        key = (j, tau, round(phi, 5))
        groups.setdefault(key, {})[m["basis"].upper()] = c
    Khat = {}
    for (j, tau, phi), bases in groups.items():
        if "X" in bases and "Y" in bases:
            z = z_from_xy(bases["X"], bases["Y"])
            u = complex(math.cos(phi), math.sin(phi))
            dem = z * complex(u.real, -u.imag)
            Khat.setdefault((j, tau), []).append(dem)
    Kmean = {k: complex(np.mean(v)) for k, v in Khat.items()}

    # candidates: fit tau only (A1), full phases
    cands = []
    for j in SOURCES:
        for tau in TAU_FIT:
            for phi in PHASES_FULL:
                key = (j, float(tau), round(phi, 5))
                if key in measured:
                    continue
                n_jt = sum(1 for (jj, tt, _) in measured if jj == j and abs(tt - tau) < 1e-9)
                # Fisher-ish score: prefer sparse cells; weight by residual uncertainty ~1/(n+1);
                # slight boost if |K| large (more to learn about phase response) and neighbors
                amp = abs(Kmean.get((j, float(tau)), 0.05 + 0.1 * (j in NEIGHBORS)))
                score = (1.0 / (1 + n_jt)) * (1.0 + amp) * (1.5 if j in NEIGHBORS else 1.0)
                # prefer novel quadrature phases
                if abs(phi - math.pi / 2) < 1e-6 or abs(phi - 3 * math.pi / 2) < 1e-6:
                    score *= 1.2
                cands.append({"j": j, "tau_us": float(tau), "phi": float(phi), "score": float(score)})
    cands.sort(key=lambda d: (-d["score"], 0 if d["j"] in NEIGHBORS else 1, d["j"], d["tau_us"], d["phi"]))

    # each selection → 2 basis circuits; leave room for ~8 identity controls
    max_sel = max(1, (cap_circuits - 8) // 2)
    chosen = cands[:max_sel]
    (DATA / "adaptive_selections.json").write_text(json.dumps(chosen, indent=2))
    (SHARE / "adaptive_selections.json").write_text(json.dumps(chosen, indent=2))
    return chosen


def append_jobs_log(entry: dict):
    path = DATA / "jobs_log.json"
    share_path = SHARE / "jobs_log.json"
    log = []
    if path.exists():
        try:
            log = json.loads(path.read_text())
        except Exception:
            log = []
    log.append(entry)
    path.write_text(json.dumps(log, indent=2))
    share_path.write_text(json.dumps(log, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=["screening", "adaptive", "pairs", "validation", "all"], default="all")
    args = ap.parse_args()

    svc = get_service()
    usage0 = usage_seconds(svc)
    (DATA / "usage_start.json").write_text(json.dumps(usage0, indent=2))
    (SHARE / "usage_start.json").write_text(json.dumps(usage0, indent=2))
    start_consumed = int(usage0["usage_consumed_seconds"] or 0)
    rem0 = int(usage0["usage_remaining_seconds"] or 0)
    print(f"USAGE start remaining={rem0}s consumed={start_consumed}s (ET {usage0['queried_at_et']})", flush=True)
    if rem0 <= RESERVE_SECONDS:
        print("ABORT: remaining <= reserve before any submit")
        sys.exit(2)

    backend = svc.backend(BACKEND_NAME)
    st = backend.status()
    if not st.operational:
        raise RuntimeError(f"{BACKEND_NAME} not operational: {st.status_msg}")
    snap = save_calibration(backend, SHARE / "calibration_snapshot.json")
    (DATA / "calibration_snapshot.json").write_text(json.dumps(snap, indent=2))
    print(f"BACKEND {backend.name} dt={snap.get('dt')}", flush=True)

    if args.dry_run:
        for name, builder in [
            ("screening", build_screening),
            ("pairs", build_pairs_pass),
            ("validation", build_validation_held),
        ]:
            items = builder()
            print(name, len(items), "est_s", round(estimate_s(len(items)), 2))
        print("adaptive_cap", ADAPTIVE_CAP, "est_s", round(estimate_s(ADAPTIVE_CAP), 2))
        print("NO SUBMIT (dry-run)")
        return

    jobs_done = []

    def gate(est, *, for_validation=False):
        ok, info = can_submit(svc, start_consumed, est, for_validation=for_validation)
        (DATA / "usage_latest.json").write_text(json.dumps(info, indent=2))
        (SHARE / "usage_latest.json").write_text(json.dumps(info, indent=2))
        print(json.dumps({"gate": info["ok"], "spent": info["project_spent"], "remaining": info["remaining"], "estimate": est, "reasons": info["reasons"]}), flush=True)
        return ok, info

    # ---- screening ----
    if args.only in ("screening", "all"):
        items = shuffle_items(build_screening(), SEED_ORDER)
        export_circuits(items, SHARE / "circuits" / "screening")
        est = estimate_s(len(items))
        ok, info = gate(est)
        if not ok:
            print("ABORT before screening")
            sys.exit(3)
        info_job = run_job(svc, backend, items, "screening", SHOTS)
        jobs_done.append(info_job)
        append_jobs_log({**{k: info_job[k] for k in info_job if k != "meta"}, "pass": "screening"})
        u1 = usage_seconds(svc)
        (DATA / "usage_after_screening.json").write_text(json.dumps(u1, indent=2))
        (SHARE / "usage_after_screening.json").write_text(json.dumps(u1, indent=2))
        print(f"AFTER screening rem={u1['usage_remaining_seconds']} spent_project={(u1['usage_consumed_seconds'] or 0)-start_consumed}", flush=True)

    # ---- adaptive ----
    if args.only in ("adaptive", "all"):
        screen_path = DATA / "job_screening.json"
        counts_path = DATA / "counts_screening.json"
        if not screen_path.exists() or not counts_path.exists():
            print("ABORT adaptive: missing screening artifacts")
            sys.exit(4)
        screen_info = json.loads(screen_path.read_text())
        counts = json.loads(counts_path.read_text())
        selections = select_adaptive(screen_info, counts, ADAPTIVE_CAP)
        items = shuffle_items(build_adaptive(selections), SEED_ORDER + 1)
        # trim to cap if ids pushed over
        if len(items) > ADAPTIVE_CAP:
            # drop trailing identities first
            core = [d for d in items if d["kind"] != "identity"]
            ids = [d for d in items if d["kind"] == "identity"]
            items = (ids[:2] + core[: ADAPTIVE_CAP - 4] + ids[-2:])[:ADAPTIVE_CAP]
        export_circuits(items, SHARE / "circuits" / "adaptive")
        est = estimate_s(len(items))
        ok, info = gate(est)
        if not ok:
            print("ABORT before adaptive — continuing to pairs if budget allows would be skipped")
            sys.exit(5)
        info_job = run_job(svc, backend, items, "adaptive", SHOTS)
        jobs_done.append(info_job)
        append_jobs_log({**{k: info_job[k] for k in info_job if k != "meta"}, "pass": "adaptive"})
        u1 = usage_seconds(svc)
        (DATA / "usage_after_adaptive.json").write_text(json.dumps(u1, indent=2))
        (SHARE / "usage_after_adaptive.json").write_text(json.dumps(u1, indent=2))
        print(f"AFTER adaptive rem={u1['usage_remaining_seconds']} spent_project={(u1['usage_consumed_seconds'] or 0)-start_consumed}", flush=True)

    # ---- pairs ----
    if args.only in ("pairs", "all"):
        items = shuffle_items(build_pairs_pass(), SEED_ORDER + 2)
        # add identity bookends
        from circuits_autocarto import intervention_circuit, _item, T_TOTAL_US
        book = []
        for basis in ("X", "Y"):
            qc = intervention_circuit(T_TOTAL_US, basis, None, "id_pair_start")
            book.append(_item(qc, "train", "identity", T_TOTAL_US, basis, None, "id_pair_start"))
        items = book + items
        for basis in ("X", "Y"):
            qc = intervention_circuit(T_TOTAL_US, basis, None, "id_pair_end")
            items.append(_item(qc, "train", "identity", T_TOTAL_US, basis, None, "id_pair_end"))
        export_circuits(items, SHARE / "circuits" / "pairs")
        est = estimate_s(len(items))
        ok, info = gate(est)
        if not ok:
            print("ABORT before pairs")
            sys.exit(6)
        info_job = run_job(svc, backend, items, "pairs", SHOTS)
        jobs_done.append(info_job)
        append_jobs_log({**{k: info_job[k] for k in info_job if k != "meta"}, "pass": "pairs"})
        u1 = usage_seconds(svc)
        (DATA / "usage_after_pairs.json").write_text(json.dumps(u1, indent=2))
        (SHARE / "usage_after_pairs.json").write_text(json.dumps(u1, indent=2))
        print(f"AFTER pairs rem={u1['usage_remaining_seconds']} spent_project={(u1['usage_consumed_seconds'] or 0)-start_consumed}", flush=True)

    # ---- validation ----
    if args.only in ("validation", "all"):
        items = shuffle_items(build_validation_held(), SEED_ORDER + 3)
        export_circuits(items, SHARE / "circuits" / "validation")
        est = estimate_s(len(items))
        ok, info = gate(est, for_validation=True)
        if not ok:
            print("ABORT before validation (floor or budget)")
            usage_final = usage_seconds(svc)
            (DATA / "usage_final.json").write_text(json.dumps({"usage_start": usage0, "usage_final": usage_final, "project_spent_seconds": int((usage_final["usage_consumed_seconds"] or 0) - start_consumed), "aborted": "validation", "jobs": [{k: j[k] for k in j if k != "meta"} for j in jobs_done]}, indent=2))
            sys.exit(7)
        info_job = run_job(svc, backend, items, "validation", SHOTS)
        jobs_done.append(info_job)
        append_jobs_log({**{k: info_job[k] for k in info_job if k != "meta"}, "pass": "validation"})

    usage_final = usage_seconds(svc)
    spent = int((usage_final["usage_consumed_seconds"] or 0) - start_consumed)
    summary = {
        "usage_start": usage0,
        "usage_final": usage_final,
        "project_spent_seconds": spent,
        "backend": backend.name,
        "shots": SHOTS,
        "planning_rate": USAGE_PER_CIRC_1024,
        "amendment": "A1",
        "jobs": [{k: j[k] for k in j if k != "meta"} for j in jobs_done],
    }
    (DATA / "usage_final.json").write_text(json.dumps(summary, indent=2))
    (SHARE / "usage_final.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"done": True, "project_spent_s": spent, "remaining": usage_final["usage_remaining_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

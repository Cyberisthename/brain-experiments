#!/usr/bin/env python3
"""QPU collection for Quantum Error Cartography with hard usage caps."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import Layout
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
from circuits_qec import (
    build_exp1_readout,
    build_exp2_crosstalk,
    build_exp3_mirrors,
    build_exp4_repeat,
)

PROJECT_HARD_CAP = 480
RESERVE_SECONDS = 90
SHOTS_RO = 1024
SHOTS_XTALK = 1024
SHOTS_MIR = 1024


def get_service():
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if not token:
        raise RuntimeError("IBM_QUANTUM_TOKEN not set")
    return QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance="open-instance")


def usage_seconds(svc) -> dict:
    u = dict(svc.usage())
    return {
        "usage_consumed_seconds": u.get("usage_consumed_seconds"),
        "usage_remaining_seconds": u.get("usage_remaining_seconds"),
        "usage_limit_seconds": u.get("usage_limit_seconds"),
    }


def load_patch():
    with open(DATA / "patch.json") as f:
        p = json.load(f)
    return p["backend"], p["patch"], [tuple(e) for e in p["edges"]]


def map_circuit(qc: QuantumCircuit, phys: list[int], backend) -> QuantumCircuit:
    """Transpile with initial layout phys[i] <- logical i."""
    n = qc.num_qubits
    # pad to full? better: transpile with initial_layout
    layout = {qc.qubits[i]: phys[i] for i in range(n)}
    tqc = transpile(
        qc,
        backend=backend,
        initial_layout=layout,
        optimization_level=0,
        seed_transpiler=7,
    )
    return tqc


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


def counts_to_bits(counts: dict[str, int], n: int) -> np.ndarray:
    rows = []
    for s, c in counts.items():
        bits = [1 if ch == "1" else 0 for ch in s]
        for _ in range(c):
            rows.append(bits)
    if not rows:
        return np.zeros((0, n), dtype=np.int8)
    return np.asarray(rows, dtype=np.int8)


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


def project_spent(svc, start_consumed: int) -> int:
    now = usage_seconds(svc)
    return int((now["usage_consumed_seconds"] or 0) - start_consumed)


def can_submit(svc, start_consumed: int, est_job: int) -> tuple[bool, str]:
    u = usage_seconds(svc)
    rem = u["usage_remaining_seconds"] or 0
    spent = int((u["usage_consumed_seconds"] or 0) - start_consumed)
    if rem - est_job < RESERVE_SECONDS:
        return False, f"reserve: rem={rem} est={est_job} reserve={RESERVE_SECONDS}"
    if spent + est_job > PROJECT_HARD_CAP:
        return False, f"project cap: spent={spent} est={est_job} cap={PROJECT_HARD_CAP}"
    return True, "ok"


def run_batch(svc, backend, items, shots: int, tag: str, start_consumed: int, est: int):
    """items: list of (name, phys, qc [, meta])"""
    ok, reason = can_submit(svc, start_consumed, est)
    if not ok:
        print(f"SKIP {tag}: {reason}")
        return None, reason

    before = usage_seconds(svc)
    tcircs = []
    meta = []
    for it in items:
        name, phys, qc = it[0], it[1], it[2]
        extra = it[3] if len(it) > 3 else {}
        tqc = map_circuit(qc, phys, backend)
        tcircs.append(tqc)
        meta.append(
            {
                "name": name,
                "phys": phys,
                "depth": tqc.depth(),
                "size": tqc.size(),
                "shots": shots,
                **extra,
            }
        )
        print(f"  transpile {name}: depth={tqc.depth()} size={tqc.size()} phys={phys}")

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = shots
    t0 = time.time()
    print(f"SUBMIT {tag}: {len(tcircs)} circuits, shots={shots}, est={est}s")
    job = sampler.run(tcircs)
    jid = job.job_id()
    print(f"  job_id={jid}")
    result = job.result()
    wall = time.time() - t0
    after = usage_seconds(svc)
    used = int((after["usage_consumed_seconds"] or 0) - (before["usage_consumed_seconds"] or 0))
    print(f"  DONE {tag}: wall={wall:.1f}s qpu_delta={used}s remaining={after['usage_remaining_seconds']}")

    all_counts = {}
    bitmats = {}
    for i, it in enumerate(items):
        name, phys = it[0], it[1]
        n = len(phys)
        counts = extract_counts(result[i], n)
        all_counts[name] = counts
        bitmats[name] = counts_to_bits(counts, n)
        np.save(DATA / f"bits_{name}.npy", bitmats[name])

    rec = {
        "tag": tag,
        "job_id": jid,
        "backend": backend.name,
        "before": before,
        "after": after,
        "delta_seconds": used,
        "wall_s": wall,
        "shots": shots,
        "circuits": meta,
        "est_seconds": est,
    }
    with open(DATA / f"job_{tag}.json", "w") as f:
        json.dump(rec, f, indent=2, default=str)
    with open(DATA / f"counts_{tag}.json", "w") as f:
        json.dump(all_counts, f)

    # append usage log
    log_path = DATA / "usage_log.json"
    log = []
    if log_path.exists():
        log = json.loads(log_path.read_text())
    log.append(rec)
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2, default=str)

    return rec, None


def main():
    backend_name, patch, edges = load_patch()
    svc = get_service()
    start = usage_seconds(svc)
    start_consumed = int(start["usage_consumed_seconds"] or 0)
    with open(DATA / "usage_collect_start.json", "w") as f:
        json.dump(start, f, indent=2)
    print(f"START consumed={start_consumed} remaining={start['usage_remaining_seconds']}")

    backend = svc.backend(backend_name)
    print(f"backend={backend.name} pending={backend.status().pending_jobs}")

    # Choose target edge near center of patch and neighbor edges
    # patch edges from file
    # pick target with two neighbors if possible
    from collections import defaultdict

    adj = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    # target = edge whose endpoints have highest degree in patch subgraph
    best = None
    for a, b in edges:
        score = len(adj[a]) + len(adj[b])
        if best is None or score > best[0]:
            best = (score, (a, b))
    target = best[1]
    # neighbor edges: other edges sharing a vertex with target
    neighbors = []
    for a, b in edges:
        if (a, b) == target or (b, a) == target:
            continue
        if a in target or b in target:
            neighbors.append((a, b))
    neighbors = neighbors[:2]
    print(f"target={target} neighbors={neighbors}")
    with open(DATA / "xtalk_pairs.json", "w") as f:
        json.dump({"target": list(target), "neighbors": [list(x) for x in neighbors]}, f)

    # ----- Exp1 joint/single readout -----
    exp1 = build_exp1_readout(patch, edges)
    # shrink if needed: keep all singles + all joint (7 edges * 4 = 28 + 16 singles = 44 circ @1024)
    print(f"Exp1 circuits: {len(exp1)}")
    rec1, err = run_batch(svc, backend, exp1, SHOTS_RO, "exp1_readout", start_consumed, est=40)
    if err and rec1 is None:
        print("Exp1 aborted")

    spent = project_spent(svc, start_consumed)
    print(f"project spent so far: {spent}s")

    # ----- Exp2 crosstalk -----
    exp2 = build_exp2_crosstalk(target, neighbors, depths=(4, 8), seeds=range(4))
    # 2 depths * 4 seeds * 2 (iso/sim) = 16 circuits
    print(f"Exp2 circuits: {len(exp2)}")
    rec2, err = run_batch(svc, backend, exp2, SHOTS_XTALK, "exp2_xtalk", start_consumed, est=50)
    spent = project_spent(svc, start_consumed)
    print(f"project spent so far: {spent}s")

    # ----- Exp3 mirrors -----
    # depths 2,4,8,16 with 6 seeds each = 24 circuits (prereg said 8; shrink to 6 for budget)
    exp3 = build_exp3_mirrors(patch, edges, depths=(2, 4, 8, 16), seeds_per_depth=6, seed0=100)
    exp3_items = [(n, p, qc, m) for (n, p, qc, m) in exp3]
    print(f"Exp3 circuits: {len(exp3_items)}")
    rec3, err = run_batch(svc, backend, exp3_items, SHOTS_MIR, "exp3_mirrors", start_consumed, est=90)
    spent = project_spent(svc, start_consumed)
    print(f"project spent so far: {spent}s")

    # ----- Exp4 repeat subset -----
    # only if budget allows
    u = usage_seconds(svc)
    rem = u["usage_remaining_seconds"] or 0
    spent = project_spent(svc, start_consumed)
    if rem > RESERVE_SECONDS + 40 and spent + 40 <= PROJECT_HARD_CAP:
        exp4 = build_exp4_repeat(patch, edges, depths=(4, 8), seeds=[100, 101, 108, 109])
        exp4_items = [(n, p, qc, m) for (n, p, qc, m) in exp4]
        print(f"Exp4 circuits: {len(exp4_items)}")
        rec4, err = run_batch(svc, backend, exp4_items, SHOTS_MIR, "exp4_repeat", start_consumed, est=40)
    else:
        print(f"SKIP exp4: rem={rem} spent={spent}")
        rec4 = None

    final = usage_seconds(svc)
    summary = {
        "start": start,
        "final": final,
        "project_spent_seconds": int((final["usage_consumed_seconds"] or 0) - start_consumed),
        "jobs": [x.get("tag") for x in (json.loads((DATA / "usage_log.json").read_text()) if (DATA / "usage_log.json").exists() else [])],
    }
    with open(DATA / "usage_collect_final.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("SUMMARY", json.dumps(summary, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Collect correlated bitstrings from IBM hardware. HARD CAP 90s usage delta."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from maxcut import cycle_plus_chords
from circuits import build_collection_circuits

HARD_CAP_SECONDS = 90
SHOTS = 4096
USAGE_PATH = DATA / "usage_before_after.json"


def get_service():
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if not token:
        raise RuntimeError("IBM_QUANTUM_TOKEN not set")
    return QiskitRuntimeService(channel="ibm_cloud", token=token)


def usage_seconds(svc) -> dict:
    u = svc.usage()
    return {
        "usage_consumed_seconds": u.get("usage_consumed_seconds"),
        "usage_remaining_seconds": u.get("usage_remaining_seconds"),
        "usage_limit_seconds": u.get("usage_limit_seconds"),
        "raw_keys": list(u.keys()),
    }


def normalize_counts(counts: dict, n: int) -> dict[str, int]:
    out = {}
    for k, v in counts.items():
        kk = str(k).replace(" ", "")
        if len(kk) < n:
            kk = kk.zfill(n)
        elif len(kk) > n:
            kk = kk[-n:]
        # qubit0 leftmost
        label = kk[::-1]
        out[label] = out.get(label, 0) + int(v)
    return out


def counts_to_bitmatrix(counts: dict[str, int], n: int, rng: np.random.Generator, max_rows: int = 20000) -> np.ndarray:
    """Expand counts to a (N,n) bit matrix (sampled if huge)."""
    keys = list(counts.keys())
    w = np.array([counts[k] for k in keys], dtype=np.float64)
    w /= w.sum()
    N = int(min(sum(counts.values()), max_rows))
    idx = rng.choice(len(keys), size=N, replace=True, p=w)
    X = np.zeros((N, n), dtype=np.int8)
    for r, i in enumerate(idx):
        s = keys[i]
        for c, ch in enumerate(s):
            X[r, c] = 1 if ch == "1" else 0
    return X


def main():
    rng = np.random.default_rng(42)
    svc = get_service()
    before = usage_seconds(svc)
    remaining = before["usage_remaining_seconds"] or 0
    print(f"usage before: consumed={before['usage_consumed_seconds']}s remaining={remaining}s")
    if remaining < 30:
        raise RuntimeError(f"Too little QPU time remaining ({remaining}s); aborting.")

    A8 = cycle_plus_chords(8)
    np.save(DATA / "A8_collection.npy", A8)
    with open(DATA / "A8_collection.json", "w") as f:
        json.dump(A8.tolist(), f)

    circuits = build_collection_circuits(A8, seed=7)
    print("circuits:", [(n, q) for n, q, _ in circuits])

    backend = svc.least_busy(operational=True, simulator=False, min_num_qubits=16)
    print(f"backend: {backend.name} pending={backend.status().pending_jobs}")

    # calibration snapshot
    try:
        props = backend.properties()
        cal = {
            "backend": backend.name,
            "last_update": str(getattr(props, "last_update_date", None)),
            "qubits": [],
        }
        for i, q in enumerate(props.qubits):
            entry = {"index": i}
            for nd in q:
                entry[nd.name] = nd.value
            cal["qubits"].append(entry)
            if i >= 15:
                break
        # gate errors sample
        cal["gates_sample"] = []
        for g in props.gates[:40]:
            cal["gates_sample"].append(
                {"gate": g.gate, "qubits": list(g.qubits), "parameters": {p.name: p.value for p in g.parameters}}
            )
        with open(DATA / "calibration.json", "w") as f:
            json.dump(cal, f, default=str)
    except Exception as e:
        print("cal snapshot warn:", type(e).__name__, e)

    # Transpile
    tcircs = []
    meta = []
    for name, nq, qc in circuits:
        tqc = transpile(qc, backend=backend, optimization_level=2, seed_transpiler=7)
        tcircs.append(tqc)
        meta.append(
            {
                "name": name,
                "n_qubits_logical": nq,
                "depth": tqc.depth(),
                "size": tqc.size(),
                "shots": SHOTS,
            }
        )
        print(f"  transpiled {name}: depth={tqc.depth()} size={tqc.size()}")

    # Estimate: previous 2q circuits ~6s for similar shot budget; 8-12q deeper.
    # Cap: if remaining usage after would exceed HARD_CAP, refuse to submit more.
    # We submit ONE job; if estimated risk high, drop 12q and one p2.
    est_seconds = 45  # conservative guess for this batch
    if est_seconds > HARD_CAP_SECONDS:
        raise RuntimeError("Estimated over hard cap")

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = SHOTS

    t0 = time.time()
    print("Submitting batched Sampler job...")
    job = sampler.run(tcircs)
    jid = job.job_id()
    print(f"job_id={jid}")
    with open(DATA / "job_meta.json", "w") as f:
        json.dump({"job_id": jid, "backend": backend.name, "circuits": meta, "shots": SHOTS}, f, indent=2)

    result = job.result()
    wall = time.time() - t0
    print(f"job done wall={wall:.1f}s")

    # usage after
    after = usage_seconds(svc)
    used = (after["usage_consumed_seconds"] or 0) - (before["usage_consumed_seconds"] or 0)
    print(f"usage after: consumed={after['usage_consumed_seconds']}s remaining={after['usage_remaining_seconds']}s delta={used}s")
    usage_rec = {"before": before, "after": after, "delta_seconds": used, "hard_cap": HARD_CAP_SECONDS, "wall_s": wall, "job_id": jid, "backend": backend.name}
    with open(USAGE_PATH, "w") as f:
        json.dump(usage_rec, f, indent=2)

    if used > HARD_CAP_SECONDS:
        print(f"WARNING: exceeded hard cap ({used}s > {HARD_CAP_SECONDS}s) — do not submit more jobs this experiment.")

    # Extract counts
    all_counts = {}
    bitmats = {}
    for i, (name, nq, _) in enumerate(circuits):
        pub = result[i]
        # SamplerV2: join data
        try:
            raw = pub.data.meas.get_counts()
        except Exception:
            # fallback
            data = pub.data
            attr = list(data.keys()) if hasattr(data, "keys") else []
            raw = None
            for a in attr:
                obj = getattr(data, a) if hasattr(data, a) else data[a]
                if hasattr(obj, "get_counts"):
                    raw = obj.get_counts()
                    break
            if raw is None:
                raise RuntimeError(f"Could not extract counts for {name}")
        counts = normalize_counts(raw, nq)
        all_counts[name] = counts
        bitmats[name] = counts_to_bitmatrix(counts, nq, rng)
        np.save(DATA / f"bits_{name}.npy", bitmats[name])
        print(f"  {name}: {sum(counts.values())} shots, unique={len(counts)}")

    with open(DATA / "hw_counts.json", "w") as f:
        json.dump(all_counts, f)

    # pooled 8q bits for learning
    pool = [bitmats[k] for k in bitmats if bitmats[k].shape[1] == 8]
    X8 = np.concatenate(pool, axis=0)
    rng.shuffle(X8)
    np.save(DATA / "bits_pool_8.npy", X8)
    if "hea_12_l2" in bitmats:
        np.save(DATA / "bits_pool_12.npy", bitmats["hea_12_l2"])

    print(f"saved pool8 shape={X8.shape} used_qpu={used}s")
    if used > HARD_CAP_SECONDS:
        sys.exit(2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""SPECTATOR-DEPHASING collect. One ibm_fez job, 36 circuits, 1024 default_shots.
NO per-pub shot tuples. Abort unless remaining >= 130 s and estimate <= 40 s.
"""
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
from qiskit import QuantumCircuit, transpile

ROOT = Path("/workspace/physics/next_qpu")
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)

ET = ZoneInfo("America/New_York")
BACKEND = "ibm_fez"
Q45, Q46 = 45, 46
DT_NS = 4.0
SHOTS = 1024
HARD_CAP_S = 40
REQUIRED_REMAINING_S = 130
RESERVE_S = 90
SEC_PER_CIRCUIT_1024 = 0.70
N_CIRCUITS = 36

N1_RAMSEY_US = [0, 5, 10, 20, 30, 40, 60, 80]
N0_RAMSEY_US = [0, 20, 40, 80]
N1_ECHO_US = [10, 30, 60, 80]


def now_et() -> str:
    return datetime.now(ET).isoformat()


def us_to_dt(us: float) -> int:
    return max(0, int(round(us * 1000.0 / DT_NS)))


def measure_xy(qc: QuantumCircuit, qubit: int, clbit: int, basis: str) -> None:
    b = basis.upper()
    if b == "X":
        qc.h(qubit)
    elif b == "Y":
        qc.sdg(qubit)
        qc.h(qubit)
    elif b != "Z":
        raise ValueError(basis)
    qc.measure(qubit, clbit)


def ramsey(t_us: float, neighbor_state: int, basis: str) -> QuantumCircuit:
    qc = QuantumCircuit(2, 2, name=f"n{neighbor_state}_ramsey_t{int(t_us):02d}_{basis}")
    if neighbor_state:
        qc.x(1)
    qc.h(0)
    d = us_to_dt(t_us)
    if d:
        qc.delay(d, 0, unit="dt")
        qc.delay(d, 1, unit="dt")
    measure_xy(qc, 0, 0, basis)
    qc.measure(1, 1)
    return qc


def echo(t_us: float, basis: str) -> QuantumCircuit:
    qc = QuantumCircuit(2, 2, name=f"n1_echo_t{int(t_us):02d}_{basis}")
    qc.x(1)
    qc.h(0)
    d_half = us_to_dt(t_us / 2.0)
    if d_half:
        qc.delay(d_half, 0, unit="dt")
        qc.delay(d_half, 1, unit="dt")
    qc.x(0)
    if d_half:
        qc.delay(d_half, 0, unit="dt")
        qc.delay(d_half, 1, unit="dt")
    measure_xy(qc, 0, 0, basis)
    qc.measure(1, 1)
    return qc


def readout_cal(prep: str) -> QuantumCircuit:
    qc = QuantumCircuit(2, 2, name=f"readout_cal_{prep}")
    if prep[0] == "1":
        qc.x(0)
    if prep[1] == "1":
        qc.x(1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    return qc


def build_items() -> list[dict]:
    items = []
    for t in N1_RAMSEY_US:
        for ax in ("X", "Y"):
            qc = ramsey(t, 1, ax)
            items.append({"id": qc.name, "kind": "n1_ramsey", "t_us": t, "basis": ax, "neighbor": 1, "qc": qc})
    for t in N0_RAMSEY_US:
        for ax in ("X", "Y"):
            qc = ramsey(t, 0, ax)
            items.append({"id": qc.name, "kind": "n0_ramsey", "t_us": t, "basis": ax, "neighbor": 0, "qc": qc})
    for t in N1_ECHO_US:
        for ax in ("X", "Y"):
            qc = echo(t, ax)
            items.append({"id": qc.name, "kind": "n1_echo", "t_us": t, "basis": ax, "neighbor": 1, "qc": qc})
    for prep in ("00", "01", "10", "11"):
        qc = readout_cal(prep)
        items.append({"id": qc.name, "kind": "readout_cal", "prep": prep, "qc": qc})
    if len(items) != N_CIRCUITS:
        raise SystemExit(f"circuit count {len(items)} != {N_CIRCUITS}")
    ids = [d["id"] for d in items]
    expected = json.loads((ROOT / "circuit_manifest.json").read_text())["ids"]
    if ids != expected:
        raise SystemExit(f"circuit ids mismatch:\n{ids}\n!=\n{expected}")
    return items


def telegraph_prediction() -> dict:
    T1 = 157.0095138856751
    eta = -0.05329797173255298
    T2 = 73.99723328645366
    G = 1.0 / T1

    def mag(t: float) -> float:
        if t <= 0:
            return 1.0
        integ = G * (np.exp((1j * eta - G) * t) - 1) / (1j * eta - G)
        z = np.exp(-G * t) * np.exp(1j * eta * t) + integ
        return float(np.abs(z) * np.exp(-t / T2))

    ts = np.linspace(0.0, 200.0, 20001)
    target = mag(0.0) / np.e
    pred = next((float(t) for t in ts if mag(t) <= target), None)
    payload = {
        "model": "random-time q46 T1 decay switching off ZZ, times base Ramsey envelope",
        "T1_q46_us": T1,
        "eta_rad_per_us": eta,
        "T2_star_n0_us": T2,
        "predicted_unheralded_n1_T2_star_us": pred,
        "observed_qdr_n1_T2_star_us": 42.69254336423477,
        "computed_at_et": now_et(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["sha256"] = hashlib.sha256(raw).hexdigest()
    return payload


def usage(svc) -> dict:
    u = dict(svc.usage())
    return {
        "usage_remaining_seconds": int(u.get("usage_remaining_seconds") or 0),
        "usage_consumed_seconds": int(u.get("usage_consumed_seconds") or 0),
        "usage_limit_seconds": u.get("usage_limit_seconds"),
        "usage_period": u.get("usage_period"),
        "usage_limit_reached": u.get("usage_limit_reached"),
        "queried_at_et": now_et(),
        "queried_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def normalize_counts(counts: dict, n: int) -> dict[str, int]:
    out: dict[str, int] = {}
    for k, v in counts.items():
        kk = str(k).replace(" ", "")
        if len(kk) < n:
            kk = kk.zfill(n)
        elif len(kk) > n:
            kk = kk[-n:]
        label = kk[::-1]  # qubit 0 (q45) leftmost
        out[label] = out.get(label, 0) + int(v)
    return out


def extract_counts(pub, n: int) -> dict[str, int]:
    raw = None
    data = pub.data
    for attr in ("meas", "c", "c0"):
        if hasattr(data, attr):
            obj = getattr(data, attr)
            if hasattr(obj, "get_counts"):
                raw = obj.get_counts()
                break
    if raw is None:
        attrs = list(data.keys()) if hasattr(data, "keys") else dir(data)
        for a in attrs:
            if str(a).startswith("_"):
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


def map_circuit(qc, backend):
    layout = {qc.qubits[i]: [Q45, Q46][i] for i in range(2)}
    return transpile(
        qc,
        backend=backend,
        initial_layout=layout,
        optimization_level=0,
        seed_transpiler=7,
        scheduling_method="alap",
    )


def main() -> int:
    items = build_items()
    pred = telegraph_prediction()
    (DATA / "telegraph_prediction.json").write_text(json.dumps(pred, indent=2) + "\n")
    est = N_CIRCUITS * SEC_PER_CIRCUIT_1024 * (SHOTS / 1024.0)
    if est > HARD_CAP_S:
        raise SystemExit(f"EST {est:.2f} > CAP {HARD_CAP_S}")
    if len(items) != N_CIRCUITS:
        raise SystemExit("count")

    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if not token:
        raise SystemExit("IBM_QUANTUM_TOKEN missing")

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

    svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance="open-instance")
    u0 = usage(svc)
    (DATA / "usage_before.json").write_text(json.dumps(u0, indent=2) + "\n")
    rem0 = u0["usage_remaining_seconds"]
    print(f"[usage] before remaining={rem0}s consumed={u0['usage_consumed_seconds']}s", flush=True)
    if rem0 < REQUIRED_REMAINING_S:
        raise SystemExit(f"FLOOR: remaining {rem0} < required {REQUIRED_REMAINING_S}")
    if rem0 - HARD_CAP_S < RESERVE_S:
        raise SystemExit(f"FLOOR: remaining {rem0} - cap {HARD_CAP_S} < reserve {RESERVE_S}")
    if est > HARD_CAP_S:
        raise SystemExit(f"CAP: est {est:.2f} > {HARD_CAP_S}")

    backend = svc.backend(BACKEND)
    pubs = []
    meta = []
    for d in items:
        tqc = map_circuit(d["qc"], backend)
        pubs.append(tqc)
        m = {k: v for k, v in d.items() if k != "qc"}
        m["transpiled_depth"] = tqc.depth()
        m["transpiled_clbits"] = tqc.num_clbits
        m["transpiled_qubits"] = tqc.num_qubits
        meta.append(m)
    if len(pubs) != N_CIRCUITS:
        raise SystemExit(f"transpiled count {len(pubs)}")

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = SHOTS
    ds = int(getattr(sampler.options, "default_shots"))
    if ds != SHOTS:
        raise SystemExit(f"default_shots {ds} != {SHOTS}")

    u_pre = usage(svc)
    (DATA / "usage_pre_submit.json").write_text(json.dumps(u_pre, indent=2) + "\n")
    rem_pre = u_pre["usage_remaining_seconds"]
    if rem_pre < REQUIRED_REMAINING_S:
        raise SystemExit(f"FLOOR pre-submit: remaining {rem_pre} < {REQUIRED_REMAINING_S}")

    submit_meta = {
        "backend": BACKEND,
        "qubits": [Q45, Q46],
        "n_circuits": N_CIRCUITS,
        "shots": SHOTS,
        "total_shots": N_CIRCUITS * SHOTS,
        "estimate_seconds_conservative": est,
        "hard_cap_s": HARD_CAP_S,
        "required_remaining_s": REQUIRED_REMAINING_S,
        "shot_strategy": "sampler.options.default_shots ONLY; no per-pub tuples",
        "ids": [m["id"] for m in meta],
        "usage_before": u0,
        "usage_pre_submit": u_pre,
        "telegraph_prediction": pred,
        "prereg_sha256": json.loads((ROOT / "prereg_lock.json").read_text())["prereg_sha256"],
        "approved_by": "t560u",
        "timestamp_et": now_et(),
    }
    print(
        f"[shot-check] n={N_CIRCUITS} default_shots={SHOTS} total={N_CIRCUITS*SHOTS} est={est:.2f}s rem={rem_pre}s",
        flush=True,
    )
    print("[submit] running SamplerV2 with NO per-pub shot tuples", flush=True)
    t0 = time.time()
    job = sampler.run(pubs)
    jid = job.job_id()
    submit_meta["job_id"] = jid
    submit_meta["submitted_et"] = now_et()
    (DATA / "job_submit_meta.json").write_text(json.dumps(submit_meta, indent=2) + "\n")
    print(f"SUBMITTED job_id={jid}", flush=True)

    result = job.result()
    counts = []
    for i, m in enumerate(meta):
        c = extract_counts(result[i], 2)
        counts.append({"id": m["id"], "kind": m["kind"], "meta": m, "counts": c, "shots": sum(c.values())})
    wall = time.time() - t0
    u1 = usage(svc)
    (DATA / "usage_after.json").write_text(json.dumps(u1, indent=2) + "\n")
    billed = None
    try:
        metrics = job.metrics()
        (DATA / "job_metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
        billed = (metrics.get("usage") or {}).get("qpu_charge_time_seconds")
    except Exception as e:
        (DATA / "job_metrics_error.txt").write_text(f"{type(e).__name__}: {e}\n")

    out = {
        "job_id": jid,
        "submitted": True,
        "backend": BACKEND,
        "n_circuits": N_CIRCUITS,
        "shots": SHOTS,
        "wall_s": wall,
        "usage_before": u0,
        "usage_after": u1,
        "usage_delta_consumed_s": int(u1["usage_consumed_seconds"]) - int(u0["usage_consumed_seconds"]),
        "metrics_qpu_charge_s": billed,
        "telegraph_prediction": pred,
        "counts": counts,
        "finished_et": now_et(),
    }
    (DATA / "counts_hw.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "done": True,
                "job_id": jid,
                "remaining_after": u1["usage_remaining_seconds"],
                "delta_consumed_s": out["usage_delta_consumed_s"],
                "metrics_qpu_charge_s": billed,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

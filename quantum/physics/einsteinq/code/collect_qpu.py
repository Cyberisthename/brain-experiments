#!/usr/bin/env python3
"""EINSTEIN-Q minimal ibm_fez collect. ONE job. Cap 40s. Floor remaining>=90.

CRITICAL: do NOT use per-pub shot tuples (SamplerV2 silently falling back caused
JOB2 to overshoot). Set sampler.options.default_shots and run circuits only.
Verify total shots before submit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from circuits_einsteinq import build_pubs_for_config  # noqa: E402

ET = ZoneInfo("America/New_York")
BACKEND = "ibm_fez"
N = 4
A_SITES = [0, 1]
HARD_CAP_S = 40
FLOOR_S = 90
# Conservative: ~0.50 s per (circuit @ 1024 shots); JOB2 implied ~0.29; use 0.55
SEC_PER_CIRCUIT_1024 = 0.55
DEFAULT_SHOTS = 2048
# Minimal pubs: rindler κ=1 shape + flat control
CONFIGS = [("rindler", 1.0), ("flat", None)]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def usage(svc):
    u = dict(svc.usage())
    return {
        "usage_remaining_seconds": int(u.get("usage_remaining_seconds") or 0),
        "usage_consumed_seconds": int(u.get("usage_consumed_seconds") or 0),
        "usage_limit_seconds": u.get("usage_limit_seconds"),
        "raw": {k: u[k] for k in u if k != "open_plan"},
    }


def estimate_seconds(n_pubs: int, shots: int) -> float:
    return n_pubs * (shots / 1024.0) * SEC_PER_CIRCUIT_1024


def build_minimal_pubs():
    pubs = []
    for kind, kappa in CONFIGS:
        if kind == "rindler":
            ps, J, C = build_pubs_for_config(N, "rindler", kappa=kappa, a_sites=A_SITES)
        else:
            ps, J, C = build_pubs_for_config(N, "flat", flat_J=1.0, a_sites=A_SITES)
        pubs.extend(ps)
    return pubs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="Actually submit to ibm_fez")
    ap.add_argument("--shots", type=int, default=DEFAULT_SHOTS)
    ap.add_argument("--dry-check", action="store_true", help="Only print shot/budget check")
    args = ap.parse_args()

    data = ROOT / "data"
    audit = ROOT / "audit"
    share = ROOT / "share"
    for d in (data, audit, share, ROOT / "results"):
        d.mkdir(exist_ok=True)

    pubs = build_minimal_pubs()
    n_pubs = len(pubs)
    shots = int(args.shots)
    total_shots = n_pubs * shots
    est = estimate_seconds(n_pubs, shots)

    plan = {
        "backend": BACKEND,
        "N": N,
        "A_sites": A_SITES,
        "configs": [{"kind": k, "kappa": kappa} for k, kappa in CONFIGS],
        "n_pubs": n_pubs,
        "shots_per_pub": shots,
        "total_shots": total_shots,
        "pub_tags": [p.tag for p in pubs],
        "estimate_seconds": est,
        "estimate_rate_sec_per_circuit_1024": SEC_PER_CIRCUIT_1024,
        "hard_cap_s": HARD_CAP_S,
        "floor_remaining_s": FLOOR_S,
        "shot_strategy": "sampler.options.default_shots ONLY; no per-pub tuples",
        "timestamp_et": datetime.now(ET).isoformat(),
    }
    print(json.dumps({k: plan[k] for k in plan if k != "pub_tags"}, indent=2))
    print("pub_tags:", plan["pub_tags"])

    # Shot dry check gates
    if n_pubs * shots != total_shots:
        raise SystemExit("internal shot arithmetic bug")
    if shots < 256:
        raise SystemExit("shots too low")
    if est > HARD_CAP_S:
        raise SystemExit(f"EST {est:.2f} > CAP {HARD_CAP_S}")

    (data / "submit_plan.json").write_text(json.dumps(plan, indent=2))
    (share / "submit_plan.json").write_text(json.dumps(plan, indent=2))

    if args.dry_check or not args.execute:
        print("[dry-check] OK — pass --execute to submit")
        return 0

    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if not token:
        raise SystemExit("IBM_QUANTUM_TOKEN missing")

    # Freeze hashes of collect + analyze + circuits + rindler before submit
    code_files = [
        ROOT / "code" / "collect_qpu.py",
        ROOT / "code" / "analyze_einsteinq.py",
        ROOT / "code" / "circuits_einsteinq.py",
        ROOT / "code" / "rindler_free_fermion.py",
        ROOT / "code" / "run_local.py",
        ROOT / "PREREG.md",
    ]
    hashes = {}
    for p in code_files:
        if p.exists():
            hashes[str(p)] = sha256_file(p)
    (audit / "pre_submit_hashes.json").write_text(
        json.dumps({"timestamp_et": datetime.now(ET).isoformat(), "files": hashes}, indent=2)
    )

    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

    svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    u0 = usage(svc)
    rem0 = u0["usage_remaining_seconds"]
    cons0 = u0["usage_consumed_seconds"]
    (data / "usage_before.json").write_text(json.dumps(u0, indent=2, default=str))
    (share / "usage_before.json").write_text(json.dumps(u0, indent=2, default=str))
    print(f"[usage] before remaining={rem0}s consumed={cons0}s", flush=True)

    if rem0 - est < FLOOR_S:
        raise SystemExit(f"FLOOR: remaining {rem0} - est {est:.2f} < {FLOOR_S}")
    if est > HARD_CAP_S:
        raise SystemExit(f"CAP: est {est:.2f} > {HARD_CAP_S}")
    # Also require claimed balance sanity
    if rem0 < 90:
        raise SystemExit(f"remaining {rem0} already below floor")

    backend = svc.backend(BACKEND)
    # Prefer a connected 4-qubit line from known good patch around 44-47
    # Try physical layout [44,45,46,47] if present in coupling map
    coupling = backend.coupling_map
    candidate = [44, 45, 46, 47]
    ok_layout = True
    edges = set(tuple(e) for e in coupling.get_edges())
    for a, b in zip(candidate, candidate[1:]):
        if (a, b) not in edges and (b, a) not in edges:
            ok_layout = False
            break
    layout = candidate if ok_layout else None
    print(f"[layout] initial_layout={layout} (ok={ok_layout})", flush=True)

    pm = generate_preset_pass_manager(
        optimization_level=1,
        backend=backend,
        initial_layout=layout,
    )
    isa_circuits = [pm.run(p.circuit) for p in pubs]

    # Final shot verification
    assert len(isa_circuits) == n_pubs
    print(
        f"[shot-check] n_pubs={n_pubs} default_shots={shots} total_shots={n_pubs*shots} est={est:.2f}s",
        flush=True,
    )
    if n_pubs * shots > 6 * 4096:
        raise SystemExit("refusing unexpectedly large shot budget")

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = shots
    # Explicitly do NOT pass per-pub shot tuples
    # Double-check option stuck
    ds = getattr(sampler.options, "default_shots", None)
    if int(ds) != shots:
        raise SystemExit(f"default_shots not set correctly: {ds} != {shots}")

    # Re-check usage immediately pre-submit
    u_pre = usage(svc)
    rem_pre = u_pre["usage_remaining_seconds"]
    if rem_pre - est < FLOOR_S:
        raise SystemExit(f"FLOOR pre-submit: {rem_pre} - {est:.2f} < {FLOOR_S}")

    meta = {
        **plan,
        "layout": layout,
        "usage_before": u0,
        "usage_pre_submit": u_pre,
        "hashes": hashes,
        "default_shots_verified": int(ds),
    }
    print(f"[submit] running {n_pubs} pubs @ {shots} shots (NO per-pub tuples)", flush=True)
    job = sampler.run(isa_circuits)
    jid = job.job_id()
    meta["job_id"] = jid
    meta["submitted_et"] = datetime.now(ET).isoformat()
    (data / "job_submit_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (share / "job_submit_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"[submit] job_id={jid}", flush=True)

    result = job.result()
    counts_list = []
    for i, p in enumerate(pubs):
        data_i = result[i].data
        if hasattr(data_i, "meas"):
            bit = data_i.meas
        elif hasattr(data_i, "c"):
            bit = data_i.c
        else:
            vals = list(data_i.values()) if hasattr(data_i, "values") else [data_i]
            bit = vals[0]
        counts = {str(k).replace(" ", ""): int(v) for k, v in bit.get_counts().items()}
        got_shots = sum(counts.values())
        counts_list.append(
            {
                "tag": p.tag,
                "kind": p.kind,
                "kappa": p.kappa,
                "basis": p.basis,
                "shots_requested": shots,
                "shots_got": got_shots,
                "counts": counts,
            }
        )
        print(f"  {p.tag}: shots_got={got_shots}", flush=True)
        if got_shots != shots:
            print(f"  [warn] shots_got != requested for {p.tag}", flush=True)

    # usage after
    # small wait for usage API to catch up
    time.sleep(2)
    u1 = usage(svc)
    rem1 = u1["usage_remaining_seconds"]
    cons1 = u1["usage_consumed_seconds"]
    used_delta = cons1 - cons0
    used = used_delta
    metrics = None
    try:
        metrics = job.metrics()
        used_m = metrics.get("usage", {}).get("qpu_charge_time_seconds")
        if used_m is not None:
            used = int(used_m)
    except Exception as e:
        meta["metrics_error"] = str(e)

    meta["usage_after"] = u1
    meta["qpu_seconds_used"] = used
    meta["qpu_seconds_used_usage_api_delta"] = used_delta
    meta["remaining_after"] = rem1
    meta["cap_overrun"] = bool(used > HARD_CAP_S)
    meta["completed_et"] = datetime.now(ET).isoformat()

    (data / "counts_hw.json").write_text(json.dumps(counts_list, indent=2))
    (data / "usage_after.json").write_text(json.dumps(u1, indent=2, default=str))
    (data / "job_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (share / "counts_hw.json").write_text(json.dumps(counts_list, indent=2))
    (share / "job_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    if metrics is not None:
        (data / "job_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    print(
        f"[done] used={used}s (api_delta={used_delta}) remaining={rem1}s cap_overrun={meta['cap_overrun']}",
        flush=True,
    )
    if used > HARD_CAP_S:
        print("WARNING: exceeded hard cap", flush=True)
    if rem1 < FLOOR_S:
        print("WARNING: below remaining floor", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

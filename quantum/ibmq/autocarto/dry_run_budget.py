#!/usr/bin/env python3
"""Transpile-only budget for AUTOCARTOGRAPHY. NEVER submits IBM jobs."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from qiskit import transpile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SHARE = ROOT / "share"
RESULTS = ROOT / "results"
DATA.mkdir(parents=True, exist_ok=True)
SHARE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from circuits_autocarto import (  # noqa: E402
    PATCH,
    SENSOR,
    SOURCES,
    TAU_TRAIN,
    L_PAIRS,
    build_pairs_pass,
    build_screening,
    build_validation_held,
    export_circuits,
    meta_without_qc,
    train_eligible_pairs,
)

ET = ZoneInfo("America/New_York")
BACKEND_NAME = "ibm_fez"
SHOTS_SCREEN = 512
PROJECT_CAP = 120
RESERVE = 90
# Calibrated from QDR A_ramsey (see USAGE_RECONCILIATION.md)
FACTOR_USAGE = 0.70   # svc.usage() remaining drop / circuit @1024
FACTOR_METRICS = 0.35  # job.metrics qpu_charge_time_seconds / circuit @1024
FACTOR_OLD = 0.22


def get_service():
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if not token:
        raise RuntimeError("IBM_QUANTUM_TOKEN not set")
    from qiskit_ibm_runtime import QiskitRuntimeService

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


def estimate(n_circuits: int, shots: int) -> dict:
    scale = shots / 1024.0
    return {
        "n_circuits": n_circuits,
        "shots": shots,
        "heuristic_old_s": round(FACTOR_OLD * n_circuits * scale, 2),
        "estimate_metrics_s": round(FACTOR_METRICS * n_circuits * scale, 2),
        "estimate_usage_s": round(FACTOR_USAGE * n_circuits * scale, 2),
        "planning_s": round(FACTOR_USAGE * n_circuits * scale, 2),  # conservative
    }


def transpile_batch(items, backend, label: str) -> dict:
    depths = []
    durations = []
    meta = []
    # Transpile a stratified sample if huge — but screening ~128 is fine fully
    for d in items:
        tqc = map_circuit(d["qc"], d["phys"], backend)
        depths.append(tqc.depth())
        dur = getattr(tqc, "duration", None)
        if dur is not None:
            durations.append(float(dur) * float(backend.dt))
        m = {k: v for k, v in d.items() if k != "qc"}
        m["transpiled_depth"] = tqc.depth()
        m["transpiled_size"] = tqc.size()
        meta.append(m)
    est = estimate(len(items), SHOTS_SCREEN if "val" not in label else SHOTS_SCREEN)
    out = {
        "dry_run": True,
        "submitted": False,
        "pass": label,
        **est,
        "mean_transpiled_depth": round(sum(depths) / max(1, len(depths)), 2),
        "sum_circuit_durations_s": round(sum(durations), 6) if durations else None,
        "n_meta": len(meta),
    }
    return out, meta


def main():
    print("AUTOCARTOGRAPHY dry-run — NO SUBMIT", flush=True)
    svc = get_service()
    usage = usage_seconds(svc)
    (DATA / "usage_snapshot.json").write_text(json.dumps(usage, indent=2))
    rem = int(usage.get("usage_remaining_seconds") or 0)
    consumed = int(usage.get("usage_consumed_seconds") or 0)
    print(f"USAGE remaining={rem}s consumed={consumed}s (token used for read only)", flush=True)

    try:
        backend = svc.backend(BACKEND_NAME)
        st = backend.status()
        operational = bool(getattr(st, "operational", True))
    except Exception as e:
        print(f"backend error: {type(e).__name__}: {e}")
        raise

    # calibration snippet for patch only
    props = backend.properties()
    cal = {
        "backend": backend.name,
        "captured_at_et": datetime.now(ET).isoformat(),
        "dt": backend.configuration().dt,
        "operational": operational,
        "patch": PATCH,
        "sensor": SENSOR,
        "sources": SOURCES,
        "qubits": [],
    }
    for q in PATCH:
        try:
            cal["qubits"].append(
                {
                    "index": q,
                    "T1": props.t1(q),
                    "T2": props.t2(q),
                    "readout_error": props.readout_error(q),
                }
            )
        except Exception as e:
            cal["qubits"].append({"index": q, "error": type(e).__name__})
    (DATA / "calibration_snapshot.json").write_text(json.dumps(cal, indent=2))
    (SHARE / "calibration_snapshot.json").write_text(json.dumps(cal, indent=2))

    screen = build_screening()
    # adaptive: nominal 48 empty placeholder cost
    adaptive_n = 48
    pairs = build_pairs_pass()
    val = build_validation_held()

    export_circuits(screen[:3] + pairs[:2] + val[:2], SHARE / "circuits")  # sample export
    export_circuits(screen, SHARE / "circuits_screening")

    print(f"Transpiling screening n={len(screen)} ...", flush=True)
    screen_est, screen_meta = transpile_batch(screen, backend, "screening")
    print(f"Transpiling pairs_demo n={len(pairs)} ...", flush=True)
    pairs_est, pairs_meta = transpile_batch(pairs, backend, "pairs_demo")
    print(f"Transpiling validation n={len(val)} ...", flush=True)
    val_est, val_meta = transpile_batch(val, backend, "validation")

    adaptive_est = estimate(adaptive_n, SHOTS_SCREEN)
    adaptive_est.update({"dry_run": True, "submitted": False, "pass": "adaptive_cap", "note": "cap only; not transpiled"})

    passes = {
        "screening": screen_est,
        "adaptive_cap": adaptive_est,
        "pairs_L_train": pairs_est,
        "validation_held": val_est,
    }
    total_plan = sum(passes[k]["planning_s"] for k in passes)
    total_metrics = sum(passes[k].get("estimate_metrics_s", passes[k]["planning_s"] * FACTOR_METRICS / FACTOR_USAGE) for k in passes)

    # Can we run under cap + reserve?
    headroom = rem - RESERVE
    ok = total_plan <= PROJECT_CAP and total_plan <= headroom

    # Aer sanity: build patch NoiseModel from this calibration (no sim of full experiment here)
    aer_note = {
        "qec_map_aer_test_nll_bits": 6.3739,
        "qec_map_independent_test_nll_bits": 4.8025,
        "warning": "Patch Aer scored worse than independent in qec_map; treat as suspect baseline until verified on synthetic null here.",
        "implementation_rule": "Remap to 8q logical indices; never transpile autocarto circuits to full 156q for Aer.",
    }

    table = {
        "project": "AUTOCARTOGRAPHY",
        "dry_run": True,
        "submitted": False,
        "backend": backend.name,
        "usage": usage,
        "gates": {"project_cap_s": PROJECT_CAP, "reserve_s": RESERVE, "headroom_s": headroom},
        "factors": {
            "usage_api_per_circ_at_1024": FACTOR_USAGE,
            "metrics_per_circ_at_1024": FACTOR_METRICS,
            "old_heuristic": FACTOR_OLD,
            "source": "QDR A_ramsey reconciliation",
        },
        "circuit_counts": {
            "screening": len(screen),
            "adaptive_cap": adaptive_n,
            "pairs_L_train": len(pairs),
            "validation_held": len(val),
            "train_eligible_pairs": len(train_eligible_pairs()),
        },
        "passes": passes,
        "totals": {
            "planning_usage_s": round(total_plan, 2),
            "optimistic_metrics_s": round(total_metrics, 2),
            "within_cap_and_reserve": ok,
        },
        "aer_baseline_note": aer_note,
        "tau_train": list(TAU_TRAIN),
        "A_ramsey_reconciliation": {
            "heuristic_s": 8.8,
            "metrics_qpu_charge_s": 14,
            "usage_api_delta_s": 28,
            "circuits_execution_s": 11.84,
            "n_circuits": 40,
            "shots": 1024,
        },
    }

    (RESULTS / "budget_table.json").write_text(json.dumps(table, indent=2))
    (DATA / "dry_run_meta.json").write_text(
        json.dumps(
            {
                "screening": meta_without_qc(screen)[:5],
                "n_screening": len(screen),
                "n_pairs": len(pairs),
                "n_val": len(val),
            },
            indent=2,
        )
    )
    (DATA / "jobs_log.json").write_text(
        json.dumps(
            [
                {"dry_run": True, "submitted": False, **screen_est},
                {"dry_run": True, "submitted": False, **adaptive_est},
                {"dry_run": True, "submitted": False, **pairs_est},
                {"dry_run": True, "submitted": False, **val_est},
            ],
            indent=2,
        )
    )
    print(json.dumps({"totals": table["totals"], "counts": table["circuit_counts"], "ok": ok, "remaining": rem}, indent=2))
    print("NO JOBS SUBMITTED", flush=True)


if __name__ == "__main__":
    main()

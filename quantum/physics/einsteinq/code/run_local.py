#!/usr/bin/env python3
"""EINSTEIN-Q local pipeline: exact + ideal Aer + noisy Aer. No QPU submit."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from rindler_free_fermion import (  # noqa: E402
    entropy_from_C_A,
    fit_T_eff,
    hopping_matrix,
    hoppings_flat,
    hoppings_rindler,
    run_exact,
)
from circuits_einsteinq import (  # noqa: E402
    build_pubs_for_config,
    reconstruct_C_A_from_counts,
    statevector_C,
    prepare_slater,
)

ET = ZoneInfo("America/New_York")
N = 4
KAPPAS = [0.5, 1.0, 2.0]
FLAT_J = 1.0
A_SITES = list(range(N // 2))
IDEAL_SHOTS = 8192
NOISY_SHOTS = 4096
GATE_ABS = 0.05
GATE_REL = 0.05


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def counts_from_result(result, idx: int) -> dict[str, int]:
    counts = result.get_counts(idx)
    return {str(k).replace(" ", ""): int(v) for k, v in counts.items()}


def build_noise_model():
    """Prefer live ibm_fez properties; fallback to saved calibration thermal model."""
    meta = {"source": None, "backend": None, "note": None}
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if token:
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService

            svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
            backend = svc.backend("ibm_fez")
            nm = NoiseModel.from_backend(backend)
            meta.update({"source": "live_ibm_fez_properties", "backend": "ibm_fez"})
            # never persist token
            return nm, meta
        except Exception as e:
            meta["live_error"] = f"{type(e).__name__}: {e}"

    # Fallback: approximate from qec_map calibration (T1/T2/readout) — thermal + readout only
    try:
        from qiskit_aer.noise import ReadoutError, depolarizing_error, thermal_relaxation_error

        cal = json.loads(Path("/workspace/ibmq/qec_map/data/calibration_current_fez.json").read_text())
        # Use first 4 patch qubits' T1/T2 as a stand-in for a 4q noisy sim (not layout-faithful)
        qs = cal["qubits"][:N]
        nm = NoiseModel()
        for i, q in enumerate(qs):
            t1 = float(q["T1"])
            t2 = float(q["T2"])
            # gate times rough: sx ~ 50ns, cz ~ 300ns
            err_sx = thermal_relaxation_error(t1, t2, 50e-9)
            nm.add_quantum_error(err_sx, ["sx", "x"], [i])
            p0_1 = float(q.get("prob_meas0_prep1", q.get("readout_error", 0.02)))
            p1_0 = float(q.get("prob_meas1_prep0", q.get("readout_error", 0.02)))
            nm.add_readout_error(ReadoutError([[1 - p1_0, p1_0], [p0_1, 1 - p0_1]]), [i])
        # crude 2q
        for i in range(N - 1):
            e2 = depolarizing_error(0.01, 2)
            nm.add_quantum_error(e2, ["cz", "ecr", "cx"], [i, i + 1])
        meta.update(
            {
                "source": "approx_from_qec_map_calibration_current_fez",
                "backend": cal.get("backend"),
                "note": "Not a full from_backend NoiseModel; thermal+readout+dep2q proxy",
            }
        )
        return nm, meta
    except Exception as e:
        meta["fallback_error"] = f"{type(e).__name__}: {e}"
        meta["source"] = "none"
        return None, meta


def run_shots(pubs, shots: int, noise_model=None, seed: int = 20261105) -> dict[str, dict[str, int]]:
    sim = AerSimulator(noise_model=noise_model) if noise_model is not None else AerSimulator()
    qcs = []
    for p in pubs:
        qc = p.circuit
        # ensure measurements exist
        qcs.append(qc)
    tqc = transpile(qcs, sim, optimization_level=1)
    result = sim.run(tqc, shots=shots, seed_simulator=seed).result()
    out = {}
    for i, p in enumerate(pubs):
        out[p.tag] = counts_from_result(result, i)
    return out


def analyze_config(kind, kappa, counts, shots_label):
    if kind == "rindler":
        tag_prefix = f"rindler_k{kappa}"
        J = hoppings_rindler(N, kappa)
        T_U = kappa / (2 * np.pi)
    else:
        tag_prefix = f"flat_J{FLAT_J}"
        J = hoppings_flat(N, FLAT_J)
        T_U = None
    A = hopping_matrix(J)
    evals, evecs = np.linalg.eigh(A)
    Q = evecs[:, : N // 2].T
    C_exact = evecs[:, : N // 2] @ evecs[:, : N // 2].T
    C_A_exact = C_exact[np.ix_(A_SITES, A_SITES)]
    S_exact, w_ex, xi_ex = entropy_from_C_A(C_A_exact)
    T_ex = fit_T_eff(xi_ex, w_ex)

    # statevector check
    C_sv = statevector_C(Q)
    C_A_sv = C_sv[np.ix_(A_SITES, A_SITES)]
    S_sv, _, _ = entropy_from_C_A(C_A_sv)

    C_A_m = reconstruct_C_A_from_counts(N, A_SITES, counts, tag_prefix)
    # symmetrize / clip
    C_A_m = 0.5 * (C_A_m + C_A_m.T)
    S_m, w_m, xi_m = entropy_from_C_A(np.clip(C_A_m, 0, 1))
    # re-clip eigenvalues path already in entropy_from_C_A
    T_m = fit_T_eff(xi_m, w_m)

    return {
        "kind": kind,
        "kappa": kappa,
        "shots_label": shots_label,
        "S_exact": S_exact,
        "S_statevector": S_sv,
        "S_measured": S_m,
        "dS_meas_vs_exact": S_m - S_exact,
        "T_eff_exact": T_ex,
        "T_eff_measured": T_m,
        "T_U": T_U,
        "n_A_exact": np.diag(C_A_exact).real.tolist(),
        "n_A_measured": np.diag(C_A_m).real.tolist(),
        "C_A_exact": C_A_exact.tolist(),
        "C_A_measured": C_A_m.tolist(),
        "eigs_C_A_measured": w_m.tolist(),
    }


def gate_pass(rows_ideal: list[dict]) -> tuple[bool, list[str]]:
    msgs = []
    ok = True
    for r in rows_ideal:
        S_e, S_m = r["S_exact"], r["S_measured"]
        abs_err = abs(S_m - S_e)
        rel = abs_err / max(S_e, 1e-9)
        passed = abs_err <= GATE_ABS or (S_e > 0.2 and rel < GATE_REL)
        # also require statevector match
        if abs(r["S_statevector"] - S_e) > 1e-8:
            passed = False
            msgs.append(f"{r['kind']} κ={r['kappa']}: statevector mismatch")
        status = "PASS" if passed else "FAIL"
        msgs.append(
            f"{status} {r['kind']} κ={r['kappa']}: S_exact={S_e:.4f} S_meas={S_m:.4f} |dS|={abs_err:.4f}"
        )
        ok = ok and passed
    return ok, msgs


def main():
    results_dir = ROOT / "results"
    data_dir = ROOT / "data"
    results_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)

    exact = run_exact(N=N, kappas=KAPPAS, flat_J=FLAT_J)
    exact6 = run_exact(N=6, kappas=KAPPAS, flat_J=FLAT_J)
    (results_dir / "exact_free_fermion.json").write_text(
        json.dumps(
            {"N4": [e.__dict__ for e in exact], "N6": [e.__dict__ for e in exact6]},
            indent=2,
        )
    )

    # Build all pubs
    all_pubs = []
    meta_configs = []
    for k in KAPPAS:
        pubs, J, C = build_pubs_for_config(N, "rindler", kappa=k, a_sites=A_SITES)
        all_pubs.extend(pubs)
        meta_configs.append({"kind": "rindler", "kappa": k, "J": J.tolist(), "n_pubs": len(pubs)})
    pubs_f, Jf, Cf = build_pubs_for_config(N, "flat", flat_J=FLAT_J, a_sites=A_SITES)
    all_pubs.extend(pubs_f)
    meta_configs.append({"kind": "flat", "kappa": None, "J": Jf.tolist(), "n_pubs": len(pubs_f)})

    print(f"Total pubs: {len(all_pubs)}", flush=True)

    # Ideal
    ideal_counts = run_shots(all_pubs, IDEAL_SHOTS, noise_model=None, seed=20261105)
    (data_dir / "counts_ideal_aer.json").write_text(json.dumps(ideal_counts))

    ideal_rows = []
    for k in KAPPAS:
        ideal_rows.append(analyze_config("rindler", k, ideal_counts, f"ideal_{IDEAL_SHOTS}"))
    ideal_rows.append(analyze_config("flat", None, ideal_counts, f"ideal_{IDEAL_SHOTS}"))

    ok, gate_msgs = gate_pass(ideal_rows)
    gate = {
        "passed": ok,
        "messages": gate_msgs,
        "abs_tol": GATE_ABS,
        "rel_tol": GATE_REL,
        "ideal_shots": IDEAL_SHOTS,
        "timestamp_et": datetime.now(ET).isoformat(),
    }
    (results_dir / "local_gate.json").write_text(json.dumps(gate, indent=2))
    print("GATE:", "PASS" if ok else "FAIL")
    for m in gate_msgs:
        print(" ", m)

    # Noisy
    nm, nm_meta = build_noise_model()
    (results_dir / "noise_model_meta.json").write_text(json.dumps(nm_meta, indent=2))
    noisy_rows = []
    if nm is not None:
        noisy_counts = run_shots(all_pubs, NOISY_SHOTS, noise_model=nm, seed=20261105)
        (data_dir / "counts_noisy_aer.json").write_text(json.dumps(noisy_counts))
        for k in KAPPAS:
            noisy_rows.append(analyze_config("rindler", k, noisy_counts, f"noisy_{NOISY_SHOTS}"))
        noisy_rows.append(analyze_config("flat", None, noisy_counts, f"noisy_{NOISY_SHOTS}"))
    else:
        print("No noise model available:", nm_meta)

    payload = {
        "timestamp_et": datetime.now(ET).isoformat(),
        "N": N,
        "A_sites": A_SITES,
        "kappas": KAPPAS,
        "configs": meta_configs,
        "n_pubs_total": len(all_pubs),
        "exact_N4": [e.__dict__ for e in exact],
        "ideal": ideal_rows,
        "noisy": noisy_rows,
        "gate": gate,
        "noise_model_meta": nm_meta,
        "classification_preview": classify(exact, ideal_rows, noisy_rows),
    }
    (results_dir / "local_results.json").write_text(json.dumps(payload, indent=2))
    print("Wrote local_results.json gate_passed=", ok)
    return 0 if ok else 2


def classify(exact, ideal_rows, noisy_rows):
    """Honest classification scaffolding."""
    out = []
    # H1: does S_A increase with kappa?
    s_by_k = {e.kappa: e.S_A for e in exact if e.kappa is not None}
    ks = sorted(s_by_k)
    increasing = all(s_by_k[ks[i]] <= s_by_k[ks[i + 1]] + 1e-9 for i in range(len(ks) - 1))
    flat_S = next(e.S_A for e in exact if e.kappa is None)
    out.append(
        {
            "hypothesis": "H1_known_analog",
            "S_increases_with_kappa": increasing,
            "flat_S": flat_S,
            "rindler_S": s_by_k,
            "label": "reproduces known physics / analog"
            if increasing
            else "model discrepancy vs expected Unruh-like trend",
        }
    )
    if ideal_rows:
        max_ds = max(abs(r["dS_meas_vs_exact"]) for r in ideal_rows)
        out.append(
            {
                "hypothesis": "ideal_aer_matches_exact",
                "max_|dS|": max_ds,
                "label": "reproduces known physics"
                if max_ds <= GATE_ABS
                else "model/hardware discrepancy (circuit)",
            }
        )
    if noisy_rows:
        max_ds_n = max(abs(r["S_measured"] - r["S_exact"]) for r in noisy_rows)
        out.append(
            {
                "hypothesis": "noisy_vs_exact",
                "max_|dS|": max_ds_n,
                "label": "model/hardware discrepancy (noise)"
                if max_ds_n > GATE_ABS
                else "reproduces known physics within tol",
            }
        )
    return out


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise

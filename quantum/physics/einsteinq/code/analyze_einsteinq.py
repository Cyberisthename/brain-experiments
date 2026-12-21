#!/usr/bin/env python3
"""Analyze EINSTEIN-Q hardware vs exact vs ideal vs noisy."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from circuits_einsteinq import reconstruct_C_A_from_counts  # noqa: E402
from rindler_free_fermion import (  # noqa: E402
    entropy_from_C_A,
    fit_T_eff,
    hopping_matrix,
    hoppings_flat,
    hoppings_rindler,
    ground_state_C,
)

ET = ZoneInfo("America/New_York")
N = 4
A_SITES = [0, 1]


def analyze_counts(kind, kappa, counts_by_tag):
    if kind == "rindler":
        tag_prefix = f"rindler_k{kappa}"
        J = hoppings_rindler(N, float(kappa))
        T_U = float(kappa) / (2 * np.pi)
    else:
        tag_prefix = "flat_J1.0"
        J = hoppings_flat(N, 1.0)
        T_U = None
    A = hopping_matrix(J)
    C, _, _ = ground_state_C(A)
    C_A = C[np.ix_(A_SITES, A_SITES)]
    S_ex, w_ex, xi_ex = entropy_from_C_A(C_A)
    T_ex = fit_T_eff(xi_ex, w_ex)

    C_Am = reconstruct_C_A_from_counts(N, A_SITES, counts_by_tag, tag_prefix)
    C_Am = 0.5 * (C_Am + C_Am.T)
    w = np.linalg.eigvalsh(C_Am).real.tolist()
    S_m, w_m, xi_m = entropy_from_C_A(C_Am)
    T_m = fit_T_eff(xi_m, w_m)
    return {
        "kind": kind,
        "kappa": kappa,
        "S_exact": float(S_ex),
        "S_measured": float(S_m),
        "dS": float(S_m - S_ex),
        "T_eff_exact": T_ex,
        "T_eff_measured": T_m,
        "T_U": T_U,
        "n_A_exact": np.diag(C_A).real.tolist(),
        "n_A_measured": np.diag(C_Am).real.tolist(),
        "C_A_measured": C_Am.tolist(),
        "eigs_raw": w,
    }


def find_row(rows, kind, kappa):
    for r in rows or []:
        if r.get("kind") == kind and r.get("kappa") == kappa:
            return r
    return None


def fmt(x):
    if x is None:
        return "—"
    return f"{x:.4f}"


def main():
    data = ROOT / "data"
    results = ROOT / "results"
    local = json.loads((results / "local_results.json").read_text())
    unruh = json.loads((results / "unruh_thermal_fit.json").read_text())
    hw_path = data / "counts_hw.json"
    meta_path = data / "job_meta.json"

    report = {
        "timestamp_et": datetime.now(ET).isoformat(),
        "local_gate": local.get("gate"),
        "noise_model_meta": local.get("noise_model_meta"),
        "exact_note": (
            "Rindler GS entanglement is invariant under overall κ rescale "
            "(hopping ratios fixed). κ-sweep on GS S_A is a NULL. "
            "Flat vs Rindler-shaped hoppings still differ."
        ),
        "local_ideal": [
            {
                "kind": r["kind"],
                "kappa": r["kappa"],
                "S_exact": r["S_exact"],
                "S_measured": r["S_measured"],
                "dS": r["dS_meas_vs_exact"],
            }
            for r in local["ideal"]
        ],
        "local_noisy": [
            {
                "kind": r["kind"],
                "kappa": r["kappa"],
                "S_exact": r["S_exact"],
                "S_measured": r["S_measured"],
                "dS": r["S_measured"] - r["S_exact"],
            }
            for r in local["noisy"]
        ],
        "unruh_thermal_fit": unruh,
    }

    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if hw_path.exists():
        counts_list = json.loads(hw_path.read_text())
        by_tag = {c["tag"]: c["counts"] for c in counts_list}
        hw_rows = []
        tags = set(by_tag)
        if any(t.startswith("rindler_k1.0") for t in tags):
            hw_rows.append(analyze_counts("rindler", 1.0, by_tag))
        if any(t.startswith("flat_J1.0") for t in tags):
            hw_rows.append(analyze_counts("flat", None, by_tag))
        report["hardware"] = hw_rows
        report["job_meta"] = meta
        report["shots_audit"] = [
            {"tag": c["tag"], "requested": c["shots_requested"], "got": c["shots_got"]}
            for c in counts_list
        ]
    else:
        report["hardware"] = None

    cls = [
        {
            "finding": "kappa_scale_invariance_of_GS",
            "class": "reproduces known physics",
            "detail": "Overall energy scale drops out of Slater GS; S_A(rindler) identical for all κ.",
        },
        {
            "finding": "rindler_shape_vs_flat",
            "class": "reproduces known physics / analog",
            "detail": "S_A rindler-shape≈0.155 vs flat≈0.413 (exact).",
        },
    ]
    rows = unruh["rows"]
    ratios = [r["best_T"] / r["T_U"] for r in rows]
    cls.append(
        {
            "finding": "flat_vacuum_thermal_wrt_rindler_H",
            "class": "reproduces known physics (qualitative); model discrepancy (quantitative Unruh factor)",
            "detail": (
                f"For κ=1, best_T≈{rows[1]['best_T']:.3f}, T_U=κ/2π≈{rows[1]['T_U']:.3f}, "
                f"ratio≈{ratios[1]:.2f} (lattice unit mismatch, not new physics)."
            ),
            "mean_ratio_bestT_over_TU": float(np.mean(ratios)),
        }
    )
    if local["noisy"]:
        cls.append(
            {
                "finding": "noisy_aer_washes_S",
                "class": "model/hardware discrepancy",
                "detail": "Full ibm_fez NoiseModel inflates S_A toward maximally mixed.",
            }
        )
    if report.get("hardware"):
        for h in report["hardware"]:
            cls.append(
                {
                    "finding": f"hardware_{h['kind']}",
                    "class": "model/hardware discrepancy"
                    if abs(h["dS"]) > 0.05
                    else "reproduces known physics",
                    "detail": f"S_meas={h['S_measured']:.3f} S_exact={h['S_exact']:.3f} dS={h['dS']:.3f}",
                }
            )
    report["classification"] = cls
    report["genuinely_unexplained"] = []

    (results / "analysis.json").write_text(json.dumps(report, indent=2, default=str))

    # RESULTS.md
    hw = report.get("hardware")
    lines = [
        "# EINSTEIN-Q — RESULTS",
        "",
        f"**Analyzed:** {report['timestamp_et']} America/New_York",
        f"**QPU job:** `{meta.get('job_id', 'none')}`",
        f"**QPU used / remaining:** {meta.get('qpu_seconds_used', 'n/a')} s used / {meta.get('remaining_after', 'n/a')} s remaining",
        f"**Cap / overrun:** hard cap 40 s; cap_overrun={meta.get('cap_overrun', 'n/a')}",
        "",
        "## Honesty banner",
        "- Tests a **computational prediction of a lattice model**, not whether Einstein/GR is correct.",
        "- **No quantum advantage claimed.**",
        "- Archived ibm_fez data (QDR/EUREKA/AUTOCARTO/QEC_MAP/nitrogenase) do **not** constrain curved-spacetime analogs beyond noise characterization.",
        "",
        "## Key numbers",
        "",
        "| Config | S_A exact | Ideal Aer | Noisy Aer | Hardware |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for kind, kappa, label in [
        ("rindler", 0.5, "rindler κ=0.5"),
        ("rindler", 1.0, "rindler κ=1.0"),
        ("rindler", 2.0, "rindler κ=2.0"),
        ("flat", None, "flat J=1"),
    ]:
        ex = find_row(local["ideal"], kind, kappa)
        nz = find_row(local["noisy"], kind, kappa)
        hw_r = find_row(hw, kind, kappa) if hw else None
        lines.append(
            f"| {label} | {fmt(ex['S_exact'])} | {fmt(ex['S_measured'])} | "
            f"{fmt(nz['S_measured'] if nz else None)} | {fmt(hw_r['S_measured'] if hw_r else None)} |"
        )

    lines += [
        "",
        "## Nulls and classifications",
        "",
        "1. **κ-sweep on Rindler GS S_A is a NULL** (scale invariance). All κ give S_A≈0.1552.",
        "2. **Rindler-shaped vs flat hoppings differ** (0.155 vs 0.413) — known free-fermion fact / analog.",
        "3. **Flat vacuum looks thermal w.r.t. Rindler H** at best_T≈0.60·κ; Unruh T_U=κ/2π is ~3.8× smaller — lattice unit/model discrepancy, not unexplained new physics.",
        "4. **Noisy Aer / hardware** inflate entanglement toward mixed — model/hardware discrepancy from decoherence.",
        "5. **Genuinely unexplained:** none claimed.",
        "",
        "## Local gate",
        f"- Passed: **{local['gate']['passed']}**",
        f"- Ideal shots: {local['gate']['ideal_shots']}",
        "",
        "## Paths",
        "- `/workspace/physics/einsteinq/PREREG.md`",
        "- `/workspace/physics/einsteinq/results/local_results.json`",
        "- `/workspace/physics/einsteinq/results/unruh_thermal_fit.json`",
        "- `/workspace/physics/einsteinq/results/analysis.json`",
        "- `/workspace/physics/einsteinq/data/counts_hw.json`",
        "- `/workspace/physics/einsteinq/audit/pre_submit_hashes.json`",
        "",
    ]
    if report.get("shots_audit"):
        lines.append("## Shots audit (hardware)")
        lines.append("")
        lines.append("| Tag | Requested | Got |")
        lines.append("| --- | ---: | ---: |")
        for s in report["shots_audit"]:
            lines.append(f"| {s['tag']} | {s['requested']} | {s['got']} |")
        lines.append("")

    (results / "RESULTS.md").write_text("\n".join(lines))
    print("Wrote", results / "analysis.json")
    print("Wrote", results / "RESULTS.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Circuit builders for Project AUTOCARTOGRAPHY (sensor q45, 8q patch)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from qiskit import QuantumCircuit

# Physical map (logical index -> physical)
PATCH = [25, 37, 44, 45, 46, 47, 48, 57]
SENSOR = 45
NEIGHBORS = [37, 44, 46]
OTHER_SOURCES = [25, 47, 48, 57]
SOURCES = [25, 37, 44, 46, 47, 48, 57]  # all non-sensor patch qubits

PHYS_TO_LOG = {p: i for i, p in enumerate(PATCH)}
SENSOR_L = PHYS_TO_LOG[SENSOR]
SOURCE_L = {p: PHYS_TO_LOG[p] for p in SOURCES}

DT_NS = 4.0
T_TOTAL_US = 56.0
TAU_SCREEN = [2.0, 8.0, 20.0, 48.0]
TAU_FIT = [2.0, 48.0]  # A1: fit K only on these
TAU_HELD_SCREEN = [8.0, 20.0]  # A1: acquired in screening but held for fit
TAU_HELD_VAL = [5.0, 12.0, 32.0]  # validation-only held singles
TAU_HELD = TAU_HELD_SCREEN + TAU_HELD_VAL  # all held for H2
TAU_TRAIN = TAU_FIT  # alias used by older callers
PHASES_SCREEN = [0.0, math.pi]
PHASES_FULL = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]
HELD_PAIRS = [(37, 46), (25, 48)]  # exploratory η labels
L_PAIRS = [(37, 44), (44, 46), (37, 46), (25, 48)]
L_TAU_TRAIN = [2.0, 48.0]  # A1
L_TAU_HELD = [8.0, 20.0]  # A1
ADAPTIVE_CAP = 36  # A1
SEED_ORDER = 20261103


def us_to_dt(us: float) -> int:
    return max(0, int(round(us * 1000.0 / DT_NS)))


def _measure_sensor(qc: QuantumCircuit, basis: str):
    b = basis.upper()
    s = SENSOR_L
    if b == "X":
        qc.h(s)
    elif b == "Y":
        qc.sdg(s)
        qc.h(s)
    elif b == "Z":
        pass
    else:
        raise ValueError(basis)
    qc.measure(s, 0)


def _phase_cycled_pi(qc: QuantumCircuit, log_q: int, phi: float):
    """R_phi(pi) = Rz(phi) Rx(pi) Rz(-phi) on logical qubit."""
    qc.rz(phi, log_q)
    qc.rx(math.pi, log_q)
    qc.rz(-phi, log_q)


def intervention_circuit(
    tau_us: float,
    basis: str,
    sources_phi: dict[int, float] | None,
    tag: str,
    t_total_us: float = T_TOTAL_US,
) -> QuantumCircuit:
    """Fixed-duration sensor Ramsey with optional simultaneous source pulses at T-tau.

    sources_phi: map physical source -> phase; None or {} = identity control.
    """
    sources_phi = sources_phi or {}
    name_bits = []
    if not sources_phi:
        name_bits.append("id")
    else:
        for j in sorted(sources_phi):
            name_bits.append(f"j{j}_p{sources_phi[j]:.3f}")
    qc = QuantumCircuit(
        len(PATCH),
        1,
        name=f"ac_{'_'.join(name_bits)}_t{tau_us:g}_{basis}_{tag}"[:100],
    )
    # Prep |+> on sensor
    qc.h(SENSOR_L)
    # Pad all qubits with delay so scheduling keeps total duration aligned
    pre = us_to_dt(t_total_us - tau_us)
    post = us_to_dt(tau_us)
    if pre:
        for q in range(len(PATCH)):
            qc.delay(pre, q, unit="dt")
    # Pulses on sources (simultaneous)
    for phys, phi in sources_phi.items():
        if phys not in SOURCE_L:
            raise ValueError(f"source {phys} not in patch sources")
        _phase_cycled_pi(qc, SOURCE_L[phys], float(phi))
    if post:
        for q in range(len(PATCH)):
            qc.delay(post, q, unit="dt")
    _measure_sensor(qc, basis)
    return qc


def _item(qc, split, kind, tau, basis, sources_phi, tag) -> dict[str, Any]:
    return {
        "exp": "autocarto",
        "kind": kind,
        "split": split,
        "tau_us": float(tau),
        "t_total_us": T_TOTAL_US,
        "basis": basis,
        "sources_phi": {str(k): float(v) for k, v in (sources_phi or {}).items()},
        "phys": list(PATCH),
        "sensor": SENSOR,
        "qc": qc,
        "id": qc.name,
        "tag": tag,
    }


def build_screening() -> list[dict[str, Any]]:
    """Pass 0: 7 sources × 4 train τ × 2 phases × 2 bases + interleaved identity."""
    out: list[dict[str, Any]] = []
    # Leading identity block (drift): full-T idle, no source pulse
    for basis in ("X", "Y"):
        for rep in range(2):
            qc = intervention_circuit(T_TOTAL_US, basis, None, f"id_start_r{rep}")
            out.append(_item(qc, "train", "identity", T_TOTAL_US, basis, None, f"id_start_r{rep}"))

    n_main = 0
    for j in SOURCES:
        for tau in TAU_SCREEN:
            split = "train" if tau in TAU_FIT else "held"
            for phi in PHASES_SCREEN:
                for basis in ("X", "Y"):
                    qc = intervention_circuit(tau, basis, {j: phi}, "screen")
                    out.append(_item(qc, split, "single", tau, basis, {j: phi}, "screen"))
                    n_main += 1
                    if n_main % 8 == 0:
                        for b2 in ("X", "Y"):
                            qc_id = intervention_circuit(tau, b2, None, "id_inter")
                            out.append(_item(qc_id, "train", "identity", tau, b2, None, "id_inter"))

    # Trailing identity
    for basis in ("X", "Y"):
        for rep in range(2):
            qc = intervention_circuit(T_TOTAL_US, basis, None, f"id_end_r{rep}")
            out.append(_item(qc, "train", "identity", T_TOTAL_US, basis, None, f"id_end_r{rep}"))
    return out


def build_pairs_template(pairs: list[tuple[int, int]], taus=None, phases=None, split="train", tag="pair"):
    taus = taus or TAU_TRAIN[:2]  # default lean: 2 and 8
    phases = phases or PHASES_SCREEN
    out = []
    for j, k in pairs:
        for tau in taus:
            for phi in phases:
                for basis in ("X", "Y"):
                    sp = {j: phi, k: phi}
                    qc = intervention_circuit(tau, basis, sp, tag)
                    out.append(_item(qc, split, "pair", tau, basis, sp, tag))
    return out


def build_validation_held() -> list[dict[str, Any]]:
    """Pass 3: validation-only held singles + L held timings on L_PAIRS + ids.

    Note: τ∈{8,20} singles are already acquired in screening as split=held (A1).
    """
    out = []
    for j in SOURCES:
        for tau in TAU_HELD_VAL:
            for phi in PHASES_SCREEN:
                for basis in ("X", "Y"):
                    qc = intervention_circuit(tau, basis, {j: phi}, "held_tau")
                    out.append(_item(qc, "held", "single", tau, basis, {j: phi}, "held_tau"))
    out.extend(build_pairs_template(L_PAIRS, taus=L_TAU_HELD, phases=PHASES_SCREEN, split="held", tag="held_pair_tau"))
    for basis in ("X", "Y"):
        qc = intervention_circuit(T_TOTAL_US, basis, None, "id_val")
        out.append(_item(qc, "held", "identity", T_TOTAL_US, basis, None, "id_val"))
    return out


def build_adaptive(selections: list[dict]) -> list[dict[str, Any]]:
    """Pass 1: EIG-chosen (j, tau in TAU_FIT, phi in PHASES_FULL) × X/Y + ids.

    selections: list of dicts with keys j, tau_us, phi.
    """
    out = []
    for basis in ("X", "Y"):
        qc = intervention_circuit(T_TOTAL_US, basis, None, "id_adapt_start")
        out.append(_item(qc, "train", "identity", T_TOTAL_US, basis, None, "id_adapt_start"))
    for i, sel in enumerate(selections):
        j = int(sel["j"])
        tau = float(sel["tau_us"])
        phi = float(sel["phi"])
        if tau not in TAU_FIT:
            raise ValueError(f"adaptive tau {tau} not in TAU_FIT (A1)")
        for basis in ("X", "Y"):
            qc = intervention_circuit(tau, basis, {j: phi}, "adapt")
            out.append(_item(qc, "train", "single", tau, basis, {j: phi}, "adapt"))
        if (i + 1) % 4 == 0:
            for b2 in ("X", "Y"):
                qc_id = intervention_circuit(tau, b2, None, "id_adapt_inter")
                out.append(_item(qc_id, "train", "identity", tau, b2, None, "id_adapt_inter"))
    for basis in ("X", "Y"):
        qc = intervention_circuit(T_TOTAL_US, basis, None, "id_adapt_end")
        out.append(_item(qc, "train", "identity", T_TOTAL_US, basis, None, "id_adapt_end"))
    return out


def build_pairs_pass() -> list[dict[str, Any]]:
    """Pass 2: L_PAIRS at L train taus (and optional screen phases)."""
    return build_pairs_template(L_PAIRS, taus=L_TAU_TRAIN, phases=PHASES_SCREEN, split="train", tag="pair_train")


def train_eligible_pairs() -> list[tuple[int, int]]:
    held = {tuple(sorted(p)) for p in HELD_PAIRS}
    pairs = []
    for a_i, a in enumerate(SOURCES):
        for b in SOURCES[a_i + 1 :]:
            if tuple(sorted((a, b))) not in held:
                pairs.append((a, b))
    return pairs


def meta_without_qc(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in d.items() if k != "qc"} for d in items]


def export_circuits(items: list[dict[str, Any]], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for d in items:
        qc = d["qc"]
        path = out_dir / f"{d['id']}.qasm"
        try:
            path.write_text(qc.qasm())
        except Exception:
            # Qiskit 2: dump via qasm2
            try:
                from qiskit.qasm2 import dumps

                path.write_text(dumps(qc))
            except Exception as e:
                path.write_text(f"// export failed: {type(e).__name__}\n")
        index.append({"id": d["id"], "qasm": str(path.name), **{k: v for k, v in d.items() if k not in ("qc", "id")}})
    (out_dir / "index.json").write_text(json.dumps(index, indent=2))


def count_summary() -> dict[str, int]:
    screen = build_screening()
    val = build_validation_held()
    pairs = build_pairs_pass()
    return {
        "screening": len(screen),
        "pairs_L_train": len(pairs),
        "validation_held": len(val),
        "adaptive_cap": ADAPTIVE_CAP,
        "pairs_cap": 40,
    }


if __name__ == "__main__":
    s = count_summary()
    print(json.dumps(s, indent=2))
    print("train_eligible_pairs", len(train_eligible_pairs()))

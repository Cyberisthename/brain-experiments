#!/usr/bin/env python3
"""Circuit builders for Quantum Dynamics Reconstruction (priority A→B→C)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import QuantumCircuit

# Physical roles (logical 0 = primary in 1Q circuits; logical 0,1 = primary,neighbor in ZZ)
Q_PRIMARY = 45
Q_NEIGHBOR = 46
Q_PAIR = 44

DT_NS = 4.0  # ibm_fez dt

# Delay grids (µs)
DELAY_TRAIN_US = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0]
DELAY_HELD_US = [7.0, 30.0, 60.0, 100.0]
PROC_TRAIN_US = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0]
PROC_HELD_US = [7.0, 30.0, 60.0]
# C uses a shrunk grid if run
ZZ_TRAIN_US = [0.0, 5.0, 10.0, 20.0, 40.0]
ZZ_HELD_US = [7.0, 30.0]


def us_to_dt(us: float) -> int:
    ns = us * 1000.0
    steps = int(round(ns / DT_NS))
    return max(0, steps)


def delay_dt(us: float) -> int:
    return us_to_dt(us)


def _measure_basis_1q(qc: QuantumCircuit, basis: str):
    """Rotate then measure qubit 0 into Z for basis in {X,Y,Z}."""
    b = basis.upper()
    if b == "X":
        qc.h(0)
    elif b == "Y":
        qc.sdg(0)
        qc.h(0)
    elif b == "Z":
        pass
    else:
        raise ValueError(basis)
    qc.measure(0, 0)


def prep_state_1q(qc: QuantumCircuit, name: str):
    """Prepare named state on qubit 0 from |0>."""
    n = name.lower()
    if n in ("0", "zero", "|0>"):
        return
    if n in ("1", "one", "|1>"):
        qc.x(0)
    elif n in ("+", "plus", "|+>"):
        qc.h(0)
    elif n in ("i", "+i", "|i>", "|+i>"):
        qc.h(0)
        qc.s(0)
    elif n in ("-", "minus", "|->"):
        qc.x(0)
        qc.h(0)
    else:
        raise ValueError(name)


# ---------------------------------------------------------------------------
# A: Ramsey / echo
# ---------------------------------------------------------------------------

def ramsey_xy(t_us: float, basis: str, tag: str) -> QuantumCircuit:
    """|+> -- delay -- measure X or Y on 1 qubit."""
    qc = QuantumCircuit(1, 1, name=f"ramsey_{basis}_t{t_us:g}_{tag}")
    qc.h(0)
    d = delay_dt(t_us)
    if d:
        qc.delay(d, 0, unit="dt")
    _measure_basis_1q(qc, basis)
    return qc


def echo_xy(t_us: float, basis: str, tag: str) -> QuantumCircuit:
    """Hahn echo: H - t/2 - X - t/2 - measure X/Y."""
    qc = QuantumCircuit(1, 1, name=f"echo_{basis}_t{t_us:g}_{tag}")
    qc.h(0)
    d_half = delay_dt(t_us / 2.0)
    if d_half:
        qc.delay(d_half, 0, unit="dt")
    qc.x(0)
    if d_half:
        qc.delay(d_half, 0, unit="dt")
    _measure_basis_1q(qc, basis)
    return qc


def build_exp_a() -> list[dict[str, Any]]:
    """Priority A circuits with metadata."""
    out = []
    for split, delays in (("train", DELAY_TRAIN_US), ("held", DELAY_HELD_US)):
        for t in delays:
            for basis in ("X", "Y"):
                qc = ramsey_xy(t, basis, split)
                out.append(
                    {
                        "exp": "A",
                        "kind": "ramsey",
                        "split": split,
                        "t_us": t,
                        "basis": basis,
                        "phys": [Q_PRIMARY],
                        "qc": qc,
                        "id": qc.name,
                    }
                )
            # Echo on train + held (X only sufficient for V(t); add Y for train short set)
            for basis in ("X",) if split == "held" else ("X", "Y"):
                qc = echo_xy(t, basis, split)
                out.append(
                    {
                        "exp": "A",
                        "kind": "echo",
                        "split": split,
                        "t_us": t,
                        "basis": basis,
                        "phys": [Q_PRIMARY],
                        "qc": qc,
                        "id": qc.name,
                    }
                )
    return out


# ---------------------------------------------------------------------------
# B: Process / Bloch tomography at idle times
# ---------------------------------------------------------------------------

INPUT_STATES_TRAIN = ["0", "1", "+", "i"]
INPUT_STATES_HELD_EXTRA = ["-"]  # linearly dependent on train span but unseen prep


def process_tomo_1q(prep: str, t_us: float, basis: str, tag: str) -> QuantumCircuit:
    qc = QuantumCircuit(1, 1, name=f"proc_{prep}_{basis}_t{t_us:g}_{tag}")
    prep_state_1q(qc, prep)
    d = delay_dt(t_us)
    if d:
        qc.delay(d, 0, unit="dt")
    _measure_basis_1q(qc, basis)
    return qc


def build_exp_b() -> list[dict[str, Any]]:
    out = []
    # Train: 4 inputs × train times × XYZ
    for t in PROC_TRAIN_US:
        for prep in INPUT_STATES_TRAIN:
            for basis in ("X", "Y", "Z"):
                qc = process_tomo_1q(prep, t, basis, "train")
                out.append(
                    {
                        "exp": "B",
                        "kind": "process",
                        "split": "train",
                        "t_us": t,
                        "prep": prep,
                        "basis": basis,
                        "phys": [Q_PRIMARY],
                        "qc": qc,
                        "id": qc.name,
                    }
                )
    # Held times with train inputs
    for t in PROC_HELD_US:
        for prep in INPUT_STATES_TRAIN:
            for basis in ("X", "Y", "Z"):
                qc = process_tomo_1q(prep, t, basis, "held")
                out.append(
                    {
                        "exp": "B",
                        "kind": "process",
                        "split": "held",
                        "t_us": t,
                        "prep": prep,
                        "basis": basis,
                        "phys": [Q_PRIMARY],
                        "qc": qc,
                        "id": qc.name,
                    }
                )
    # Held prep at a couple train times
    for t in (5.0, 20.0):
        for prep in INPUT_STATES_HELD_EXTRA:
            for basis in ("X", "Y", "Z"):
                qc = process_tomo_1q(prep, t, basis, "held")
                out.append(
                    {
                        "exp": "B",
                        "kind": "process",
                        "split": "held",
                        "t_us": t,
                        "prep": prep,
                        "basis": basis,
                        "phys": [Q_PRIMARY],
                        "qc": qc,
                        "id": qc.name,
                    }
                )
    return out


# ---------------------------------------------------------------------------
# C: Conditional phase (Ramsey with neighbor 0 vs 1)
# ---------------------------------------------------------------------------

def zz_ramsey(t_us: float, neighbor_state: int, basis: str, tag: str) -> QuantumCircuit:
    """2-qubit: neighbor prepared 0/1; primary Ramsey; measure primary in X/Y."""
    qc = QuantumCircuit(2, 1, name=f"zz_n{neighbor_state}_{basis}_t{t_us:g}_{tag}")
    if neighbor_state:
        qc.x(1)
    qc.h(0)
    d = delay_dt(t_us)
    if d:
        qc.delay(d, 0, unit="dt")
        qc.delay(d, 1, unit="dt")
    # measure primary only
    b = basis.upper()
    if b == "X":
        qc.h(0)
    elif b == "Y":
        qc.sdg(0)
        qc.h(0)
    qc.measure(0, 0)
    return qc


def build_exp_c() -> list[dict[str, Any]]:
    out = []
    for split, delays in (("train", ZZ_TRAIN_US), ("held", ZZ_HELD_US)):
        for t in delays:
            for nstate in (0, 1):
                for basis in ("X", "Y"):
                    qc = zz_ramsey(t, nstate, basis, split)
                    out.append(
                        {
                            "exp": "C",
                            "kind": "zz_ramsey",
                            "split": split,
                            "t_us": t,
                            "neighbor_state": nstate,
                            "basis": basis,
                            "phys": [Q_PRIMARY, Q_NEIGHBOR],
                            "qc": qc,
                            "id": qc.name,
                        }
                    )
    return out


def meta_without_qc(items: list[dict]) -> list[dict]:
    out = []
    for d in items:
        m = {k: v for k, v in d.items() if k != "qc"}
        m["num_qubits"] = d["qc"].num_qubits
        m["num_clbits"] = d["qc"].num_clbits
        out.append(m)
    return out


def export_circuits(items: list[dict], dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    catalog = []
    for d in items:
        qc: QuantumCircuit = d["qc"]
        qasm_path = dest / f"{d['id']}.qasm"
        try:
            qasm_path.write_text(qc.qasm())
        except Exception:
            # Qiskit 2 may need qasm2
            try:
                from qiskit.qasm2 import dumps

                qasm_path.write_text(dumps(qc))
            except Exception as e:
                qasm_path.write_text(f"// export failed: {type(e).__name__}\n{str(qc)}\n")
        catalog.append({k: v for k, v in d.items() if k != "qc"})
    (dest / "catalog.json").write_text(json.dumps(catalog, indent=2))
    return catalog


if __name__ == "__main__":
    a, b, c = build_exp_a(), build_exp_b(), build_exp_c()
    print("A", len(a), "B", len(b), "C", len(c), "total", len(a) + len(b) + len(c))

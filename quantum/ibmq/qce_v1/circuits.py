"""QAOA MaxCut + hardware-efficient entangling circuits."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit


def qaoa_maxcut(A: np.ndarray, gammas: list[float], betas: list[float]) -> QuantumCircuit:
    """Standard QAOA for MaxCut; gammas/betas length = p."""
    n = A.shape[0]
    assert len(gammas) == len(betas)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for gamma, beta in zip(gammas, betas):
        for i in range(n):
            for j in range(i + 1, n):
                if A[i, j]:
                    qc.cx(i, j)
                    qc.rz(2.0 * gamma * A[i, j], j)
                    qc.cx(i, j)
        for i in range(n):
            qc.rx(2.0 * beta, i)
    qc.measure_all()
    return qc


def hea_ring(n: int, layers: int = 2, rng: np.random.Generator | None = None, seed: int = 0) -> QuantumCircuit:
    """Hardware-efficient: RY layers + CX ring (+ optional CZ skip)."""
    rng = rng or np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for _ in range(layers):
        for i in range(n):
            qc.ry(float(rng.uniform(0, 2 * np.pi)), i)
        for i in range(n):
            qc.cx(i, (i + 1) % n)
        for i in range(0, n - 1, 2):
            qc.cz(i, i + 1)
    qc.measure_all()
    return qc


def build_collection_circuits(A8: np.ndarray, seed: int = 7):
    """Return list of (name, n_qubits, QuantumCircuit)."""
    rng = np.random.default_rng(seed)
    circuits = []
    # QAOA p=1 — three angle settings (near typical MaxCut sweet spots + spread)
    angles_p1 = [
        (0.4, 0.3),
        (0.7, 0.4),
        (1.0, 0.55),
    ]
    for i, (g, b) in enumerate(angles_p1):
        circuits.append((f"qaoa_p1_a{i}", 8, qaoa_maxcut(A8, [g], [b])))
    # QAOA p=2 — two settings
    angles_p2 = [
        ([0.3, 0.6], [0.25, 0.45]),
        ([0.5, 0.9], [0.35, 0.55]),
    ]
    for i, (gs, bs) in enumerate(angles_p2):
        circuits.append((f"qaoa_p2_a{i}", 8, qaoa_maxcut(A8, gs, bs)))
    # HEA 8q and 12q
    circuits.append(("hea_8_l2", 8, hea_ring(8, layers=2, rng=rng)))
    circuits.append(("hea_12_l2", 12, hea_ring(12, layers=2, rng=rng)))
    return circuits

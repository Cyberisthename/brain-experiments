#!/usr/bin/env python3
"""Circuit builders for Quantum Error Cartography (mirror, readout, crosstalk)."""
from __future__ import annotations

from typing import Iterable

import numpy as np
from qiskit import QuantumCircuit


def _apply_random_1q(qc: QuantumCircuit, q: int, rng: np.random.Generator):
    """Cheap random single-qubit Clifford-ish layer from {I,X,SX,SX†}×Rz multiples of π/2."""
    choice = int(rng.integers(0, 8))
    if choice == 0:
        pass
    elif choice == 1:
        qc.x(q)
    elif choice == 2:
        qc.sx(q)
    elif choice == 3:
        qc.sx(q); qc.sx(q); qc.sx(q)  # SX† ≡ SX^3
    elif choice == 4:
        qc.rz(np.pi / 2, q)
    elif choice == 5:
        qc.rz(-np.pi / 2, q)
    elif choice == 6:
        qc.x(q); qc.rz(np.pi / 2, q)
    else:
        qc.sx(q); qc.rz(np.pi / 2, q)


def _entangle_layer(qc: QuantumCircuit, edges: list[tuple[int, int]], phys: list[int], phase: int):
    """Apply CZ on a matching (phase selects even/odd edges)."""
    for i, (a, b) in enumerate(edges):
        if (i % 2) == (phase % 2):
            qa, qb = phys.index(a), phys.index(b)
            qc.cz(qa, qb)


def mirror_circuit(
    phys: list[int],
    edges: list[tuple[int, int]],
    depth: int,
    seed: int,
    name: str | None = None,
) -> QuantumCircuit:
    """U then U† on |0...0|; ideal measurement = all zeros.

    Logical qubits 0..n-1 map to phys[i]. Uses SX/RZ/X/CZ so Heron can transpile cleanly.
    """
    n = len(phys)
    rng = np.random.default_rng(seed)
    # record forward ops to invert
    fwd: list[tuple] = []
    qc = QuantumCircuit(n, n, name=name or f"mirror_d{depth}_s{seed}")

    for layer in range(depth):
        ones = []
        for q in range(n):
            choice = int(rng.integers(0, 8))
            ones.append(choice)
            _apply_choice(qc, q, choice)
        fwd.append(("1q", ones))
        qc.barrier()
        phase = layer % 2
        used = []
        for i, (a, b) in enumerate(edges):
            if (i % 2) == phase:
                qa, qb = phys.index(a), phys.index(b)
                qc.cz(qa, qb)
                used.append((qa, qb))
        fwd.append(("cz", used))
        qc.barrier()

    # inverse (barriers prevent transpile canceling U U†)
    for kind, payload in reversed(fwd):
        if kind == "cz":
            for qa, qb in reversed(payload):
                qc.cz(qa, qb)
            qc.barrier()
        else:
            for q, choice in enumerate(payload):
                _apply_choice_inv(qc, q, choice)
            qc.barrier()

    qc.measure(range(n), range(n))
    return qc


def _apply_choice(qc, q, choice: int):
    if choice == 0:
        return
    if choice == 1:
        qc.x(q)
    elif choice == 2:
        qc.sx(q)
    elif choice == 3:
        qc.sx(q); qc.sx(q); qc.sx(q)
    elif choice == 4:
        qc.rz(np.pi / 2, q)
    elif choice == 5:
        qc.rz(-np.pi / 2, q)
    elif choice == 6:
        qc.x(q); qc.rz(np.pi / 2, q)
    else:
        qc.sx(q); qc.rz(np.pi / 2, q)


def _apply_choice_inv(qc, q, choice: int):
    # inverses of the above
    if choice == 0:
        return
    if choice == 1:
        qc.x(q)
    elif choice == 2:
        qc.sx(q); qc.sx(q); qc.sx(q)
    elif choice == 3:
        qc.sx(q)
    elif choice == 4:
        qc.rz(-np.pi / 2, q)
    elif choice == 5:
        qc.rz(np.pi / 2, q)
    elif choice == 6:
        qc.rz(-np.pi / 2, q); qc.x(q)
    else:
        qc.rz(-np.pi / 2, q); qc.sx(q); qc.sx(q); qc.sx(q)


def readout_pair_circuit(phys_pair: tuple[int, int], state: str) -> QuantumCircuit:
    """Prep computational state on 2 qubits ('00','01','10','11'), measure both."""
    assert state in ("00", "01", "10", "11")
    qc = QuantumCircuit(2, 2, name=f"ro_{phys_pair[0]}_{phys_pair[1]}_{state}")
    if state[0] == "1":
        qc.x(0)
    if state[1] == "1":
        qc.x(1)
    qc.measure([0, 1], [0, 1])
    return qc


def readout_single_circuit(phys: int, bit: int) -> QuantumCircuit:
    qc = QuantumCircuit(1, 1, name=f"ro1_{phys}_{bit}")
    if bit:
        qc.x(0)
    qc.measure(0, 0)
    return qc


def crosstalk_pair_mirror(
    target: tuple[int, int],
    neighbors: list[tuple[int, int]],
    depth: int,
    seed: int,
    simultaneous: bool,
) -> tuple[QuantumCircuit, list[int]]:
    """Mirror on target (and optionally neighbor pairs as clutter). Returns (qc, phys_order)."""
    phys = []
    for q in target:
        if q not in phys:
            phys.append(q)
    edges_t = [target]
    edges_n = []
    if simultaneous:
        for a, b in neighbors:
            edges_n.append((a, b))
            for q in (a, b):
                if q not in phys:
                    phys.append(q)
    edges_all = edges_t + edges_n
    # Build mirror only involving these qubits; entangle only listed edges
    tag = "sim" if simultaneous else "iso"
    qc = mirror_circuit(phys, edges_all if simultaneous else edges_t, depth, seed, name=f"xtalk_{tag}_d{depth}_s{seed}")
    return qc, phys


def build_exp1_readout(patch: list[int], edges: list[tuple[int, int]]) -> list[tuple[str, list[int], QuantumCircuit]]:
    out = []
    for q in patch:
        for bit in (0, 1):
            qc = readout_single_circuit(q, bit)
            out.append((f"ro1_q{q}_b{bit}", [q], qc))
    # joint on each edge
    for a, b in edges:
        for st in ("00", "01", "10", "11"):
            qc = readout_pair_circuit((a, b), st)
            out.append((f"ro2_{a}_{b}_{st}", [a, b], qc))
    return out


def build_exp2_crosstalk(
    target: tuple[int, int],
    neighbors: list[tuple[int, int]],
    depths: Iterable[int] = (4, 8),
    seeds: Iterable[int] = range(6),
) -> list[tuple[str, list[int], QuantumCircuit]]:
    out = []
    for d in depths:
        for s in seeds:
            for sim in (False, True):
                qc, phys = crosstalk_pair_mirror(target, neighbors, d, s, sim)
                tag = "sim" if sim else "iso"
                out.append((f"xtalk_{tag}_d{d}_s{s}", phys, qc))
    return out


def build_exp3_mirrors(
    patch: list[int],
    edges: list[tuple[int, int]],
    depths: Iterable[int] = (2, 4, 8, 16),
    seeds_per_depth: int = 8,
    seed0: int = 100,
) -> list[tuple[str, list[int], QuantumCircuit, dict]]:
    out = []
    k = 0
    for d in depths:
        for i in range(seeds_per_depth):
            seed = seed0 + k
            k += 1
            qc = mirror_circuit(patch, edges, d, seed, name=f"mir_d{d}_s{seed}")
            meta = {"depth": d, "seed": seed, "ideal": "0" * len(patch)}
            out.append((f"mir_d{d}_s{seed}", patch, qc, meta))
    return out


def build_exp4_repeat(
    patch: list[int],
    edges: list[tuple[int, int]],
    depths: Iterable[int] = (4, 8),
    seeds: Iterable[int] = None,
) -> list[tuple[str, list[int], QuantumCircuit, dict]]:
    if seeds is None:
        seeds = [100, 101, 108, 109]  # overlap Exp3 seeds at d=4 (100..107) and d=8 (108..)
    out = []
    for d in depths:
        for seed in seeds:
            qc = mirror_circuit(patch, edges, d, seed, name=f"rep_d{d}_s{seed}")
            meta = {"depth": d, "seed": seed, "ideal": "0" * len(patch), "repeat": True}
            out.append((f"rep_d{d}_s{seed}", patch, qc, meta))
    return out

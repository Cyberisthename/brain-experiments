"""Givens/Slater prep + Pauli pubs to reconstruct C_A for region A."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_nature.second_q.circuit.library import SlaterDeterminant
from qiskit_nature.second_q.mappers import JordanWignerMapper

from rindler_free_fermion import hoppings_flat, hoppings_rindler, hopping_matrix, ground_state_C


def occupied_Q(J: np.ndarray, fill: int | None = None) -> np.ndarray:
    A = hopping_matrix(J)
    N = A.shape[0]
    if fill is None:
        fill = N // 2
    _, _, evecs = ground_state_C(A, fill=fill)  # returns C, evals, evecs — wait signature
    # ground_state_C returns C, evals, evecs but evecs not returned currently.
    # Fix: diagonalize here.
    evals, evecs = np.linalg.eigh(A)
    return evecs[:, :fill].T.copy()  # fill x N


def prepare_slater(Q: np.ndarray) -> QuantumCircuit:
    return SlaterDeterminant(Q, qubit_mapper=JordanWignerMapper())


def _pauli_label(n: int, positions: dict[int, str]) -> str:
    """Qiskit label: rightmost char is qubit 0."""
    chars = ["I"] * n
    for q, p in positions.items():
        chars[q] = p
    return "".join(reversed(chars))


def JW_number(n: int, i: int) -> SparsePauliOp:
    """n_i = c†_i c_i = (I - Z_i)/2."""
    z = _pauli_label(n, {i: "Z"})
    return 0.5 * (SparsePauliOp("I" * n) - SparsePauliOp(z))


def JW_hop_real(n: int, i: int, j: int) -> SparsePauliOp:
    """(c†_i c_j + h.c.) for i<j = 1/2 (X_i X_j + Y_i Y_j) * Z-string on (i,j)."""
    assert i < j
    pos_x = {i: "X", j: "X"}
    pos_y = {i: "Y", j: "Y"}
    for k in range(i + 1, j):
        pos_x[k] = "Z"
        pos_y[k] = "Z"
    xx = SparsePauliOp(_pauli_label(n, pos_x))
    yy = SparsePauliOp(_pauli_label(n, pos_y))
    return 0.5 * (xx + yy)


@dataclass
class Pub:
    tag: str
    kappa: float | None
    kind: str  # rindler|flat
    basis: str  # Z / XX_ij / YY_ij
    qubits: tuple[int, ...]
    circuit: QuantumCircuit


def _basis_change(qc: QuantumCircuit, basis: str, qs: tuple[int, ...]) -> QuantumCircuit:
    out = qc.copy()
    if basis == "Z":
        pass
    elif basis.startswith("XX"):
        # measure X on listed qubits: apply H
        for q in qs:
            out.h(q)
    elif basis.startswith("YY"):
        for q in qs:
            out.sdg(q)
            out.h(q)
    else:
        raise ValueError(basis)
    out.measure_all()
    return out


def build_pubs_for_config(
    N: int,
    kind: str,
    kappa: float | None = None,
    flat_J: float = 1.0,
    a_sites: list[int] | None = None,
) -> tuple[list[Pub], np.ndarray, np.ndarray]:
    """Build measurement pubs to reconstruct real C_A.

    Returns pubs, J, C_exact.
    """
    if a_sites is None:
        a_sites = list(range(N // 2))
    if kind == "rindler":
        assert kappa is not None
        J = hoppings_rindler(N, kappa)
        label_k = kappa
    else:
        J = hoppings_flat(N, flat_J)
        label_k = None
    A = hopping_matrix(J)
    C, _, _ = ground_state_C(A, fill=N // 2)
    # recompute Q properly
    evals, evecs = np.linalg.eigh(A)
    Q = evecs[:, : N // 2].T.copy()
    base = prepare_slater(Q)

    pubs: list[Pub] = []
    tag_prefix = f"{kind}_k{kappa}" if kind == "rindler" else f"flat_J{flat_J}"

    # Z basis: all qubits (gives all n_i = C_ii)
    pubs.append(
        Pub(
            tag=f"{tag_prefix}__Z",
            kappa=label_k,
            kind=kind,
            basis="Z",
            qubits=tuple(range(N)),
            circuit=_basis_change(base, "Z", tuple(range(N))),
        )
    )

    # For each pair in A (and A-complement edges needed only inside A): XX and YY
    for ii, i in enumerate(a_sites):
        for j in a_sites[ii + 1 :]:
            for basename, bkey in (("XX", f"XX_{i}_{j}"), ("YY", f"YY_{i}_{j}")):
                pubs.append(
                    Pub(
                        tag=f"{tag_prefix}__{bkey}",
                        kappa=label_k,
                        kind=kind,
                        basis=bkey,
                        qubits=(i, j),
                        circuit=_basis_change(base, basename, (i, j)),
                    )
                )
    return pubs, J, C


def reconstruct_C_A_from_counts(
    N: int,
    a_sites: list[int],
    counts_by_tag: dict[str, dict[str, int]],
    tag_prefix: str,
) -> np.ndarray:
    """Rebuild real C_A from Z/XX/YY counts.

    Bitstring convention: Qiskit little-endian; rightmost bit is qubit 0.
    """
    m = len(a_sites)
    C_A = np.zeros((m, m), dtype=float)

    z_counts = counts_by_tag[f"{tag_prefix}__Z"]
    shots_z = sum(z_counts.values())
    # n_i
    for local, i in enumerate(a_sites):
        exp_z = 0.0
        for bit, c in z_counts.items():
            b = bit.replace(" ", "")
            # qubit i is at position from right
            bit_i = int(b[::-1][i]) if len(b) >= i + 1 else int(b[-(i + 1)])
            # Actually standard: in Qiskit counts keys, the rightmost char is qubit 0
            bit_i = int(b[len(b) - 1 - i])
            exp_z += (1 - 2 * bit_i) * c
        exp_z /= shots_z
        C_A[local, local] = 0.5 * (1 - exp_z)  # n = (1 - <Z>)/2

    for ii, i in enumerate(a_sites):
        for jj, j in enumerate(a_sites):
            if jj <= ii:
                continue
            # <c†_i c_j + h.c.> = 1/2 (<XX_string> + <YY_string>)
            # For adjacent or with Z string: when measuring XX on i,j only (other qubits
            # not rotated), the Z-string on intermediates must be included in classical
            # post-processing from Z bits... For |A|=2 and a_sites=[0,1], intermediates
            # empty, so XX/YY on (0,1) directly.
            xx_counts = counts_by_tag[f"{tag_prefix}__XX_{i}_{j}"]
            yy_counts = counts_by_tag[f"{tag_prefix}__YY_{i}_{j}"]

            def corr_xy(counts, qi, qj, intermediates):
                shots = sum(counts.values())
                acc = 0.0
                for bit, c in counts.items():
                    b = bit.replace(" ", "")
                    # After H or SdgH, measured bit is eigenvalue of X or Y
                    mi = int(b[len(b) - 1 - qi])
                    mj = int(b[len(b) - 1 - qj])
                    val = (1 - 2 * mi) * (1 - 2 * mj)
                    for k in intermediates:
                        mk = int(b[len(b) - 1 - k])
                        val *= 1 - 2 * mk  # Z on intermediate (still in Z eigenbasis
                        # NOTE: intermediates were NOT rotated, so their measured bits
                        # are Z eigenvalues — correct for JW string)
                    acc += val * c
                return acc / shots

            inter = list(range(i + 1, j))
            xx = corr_xy(xx_counts, i, j, inter)
            yy = corr_xy(yy_counts, i, j, inter)
            hop = 0.5 * (xx + yy)  # <c†i cj + h.c.>
            # For real C, C_ij = <c†i cj> = hop/2 when imaginary part vanishes
            C_A[ii, jj] = 0.5 * hop
            C_A[jj, ii] = 0.5 * hop
    return C_A


def statevector_C(Q: np.ndarray) -> np.ndarray:
    qc = prepare_slater(Q)
    # strip if measurements absent
    sv = Statevector(qc)
    N = Q.shape[1]
    # reuse JW helpers
    def c_op(j):
        pos_x = {k: "Z" for k in range(j)}
        pos_y = {k: "Z" for k in range(j)}
        pos_x[j] = "X"
        pos_y[j] = "Y"
        sx = _pauli_label(N, pos_x)
        sy = _pauli_label(N, pos_y)
        return 0.5 * (SparsePauliOp(sx) + 1j * SparsePauliOp(sy))

    C = np.zeros((N, N), dtype=complex)
    cs = [c_op(j) for j in range(N)]
    for i in range(N):
        for j in range(N):
            C[i, j] = sv.expectation_value(cs[i].adjoint() @ cs[j])
    return C.real


def all_configs(N: int = 4, kappas: list[float] | None = None):
    if kappas is None:
        kappas = [0.5, 1.0, 2.0]
    configs = [("rindler", k) for k in kappas] + [("flat", None)]
    return configs

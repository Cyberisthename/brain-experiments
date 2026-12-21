"""Exact free-fermion / XX chain with Rindler-like hoppings.

Maps XX Hamiltonian via Jordan-Wigner to free fermions:
  H = -sum_j J_j (c_j^\\dagger c_{j+1} + h.c.)
(up to constant / unused ZZ density terms omitted for open XX).

Half-filling ground state from diagonalizing the hopping matrix.
Entanglement of region A from eigenvalues of C_A.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ExactResult:
    label: str
    N: int
    kappa: float | None
    J: list[float]
    fill: int
    energies: list[float]
    S_A: float
    n_A: list[float]
    eigs_C_A: list[float]
    ent_eps: list[float]  # entanglement Hamiltonian eigenvalues
    T_eff: float | None
    T_U: float | None
    C: list[list[float]]


def hoppings_rindler(N: int, kappa: float) -> np.ndarray:
    """J_j = kappa * (|j - j_h| + 1), j_h = (N-2)/2."""
    j_h = (N - 2) / 2.0
    return np.array([kappa * (abs(j - j_h) + 1.0) for j in range(N - 1)], dtype=float)


def hoppings_flat(N: int, J0: float = 1.0) -> np.ndarray:
    return np.full(N - 1, float(J0), dtype=float)


def hopping_matrix(J: np.ndarray) -> np.ndarray:
    N = len(J) + 1
    A = np.zeros((N, N), dtype=float)
    for j, jj in enumerate(J):
        A[j, j + 1] = -jj
        A[j + 1, j] = -jj
    return A


def ground_state_C(A: np.ndarray, fill: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (C, evals, evecs) for half-filling (or fill) Slater GS."""
    evals, evecs = np.linalg.eigh(A)
    N = A.shape[0]
    if fill is None:
        fill = N // 2
    # occupied = lowest `fill` modes
    occ = evecs[:, :fill]
    C = occ @ occ.conj().T
    # numerical hermiticity cleanup
    C = 0.5 * (C + C.conj().T)
    return C.real, evals, evecs


def entropy_from_C_A(C_A: np.ndarray, eps: float = 1e-12) -> tuple[float, np.ndarray, np.ndarray]:
    """S = -sum [λ log λ + (1-λ) log(1-λ)]; also return ξ = log((1-λ)/λ) ent-Ham evals."""
    w = np.clip(np.linalg.eigvalsh(C_A).real, 0.0, 1.0)
    S = 0.0
    for lam in w:
        if lam > eps and lam < 1 - eps:
            S -= lam * np.log(lam) + (1 - lam) * np.log(1 - lam)
        # λ~0 or 1 contribute 0
    xi = []
    for lam in w:
        if lam <= eps:
            xi.append(np.inf)
        elif lam >= 1 - eps:
            xi.append(-np.inf)
        else:
            xi.append(float(np.log((1 - lam) / lam)))
    return float(S), w, np.array(xi, dtype=float)


def fit_T_eff(xi: np.ndarray, n_occ: np.ndarray) -> float | None:
    """Fit Fermi: n = 1/(e^{ξ/T}+1). For free-fermion entanglement, ξ are already
    defined so n=λ=1/(e^ξ+1) at T=1 in entanglement units. Physical T_eff vs Unruh
    needs an overall scale: use median |ξ| of finite modes as inverse-temperature
    proxy — report T_ent = 1 on that scale, and separately compare S_A vs T_U.

    For a single two-level ( |A|=1 ) : ξ = log((1-n)/n), T undefined without ref.
    For |A|>=2: if the spectrum is thermal w.r.t. a known single-particle H_E,
    ratios of ξ give consistency. We report T_ratio consistency metric:
      use the fact that at entanglement temperature = 1, λ = 1/(e^ξ+1).
    So the 'entanglement temperature' in natural units is 1 by construction.
    Instead define T_eff from continuum Unruh analogy via S of a 2-site region:
      for a qubit thermal state, S = h(p) with p = 1/(e^{E/T}+1).
    With |A|=2 we take the gap Δ = min |ξ_i - ξ_j| over finite ξ and set
      T_eff := Δ / log((1-λ_hot)λ_cold / ((1-λ_cold)λ_hot)) ... too fragile.

    Practical definition used here:
      T_eff = 1 / mean({ξ_k : finite})   among modes with 0.02 < λ < 0.98
    so larger mixedness → smaller |ξ| → larger T_eff.
    """
    finite = []
    for x, lam in zip(xi, n_occ):
        if np.isfinite(x) and 0.02 < lam < 0.98:
            finite.append(abs(float(x)))
    if not finite:
        return None
    inv = float(np.mean(finite))
    if inv < 1e-9:
        return None
    return 1.0 / inv


def run_exact(N: int = 4, kappas: list[float] | None = None, flat_J: float = 1.0) -> list[ExactResult]:
    if kappas is None:
        kappas = [0.5, 1.0, 2.0]
    out: list[ExactResult] = []
    configs: list[tuple[str, np.ndarray, float | None]] = []
    for k in kappas:
        configs.append((f"rindler_k{k}", hoppings_rindler(N, k), k))
    configs.append((f"flat_J{flat_J}", hoppings_flat(N, flat_J), None))

    for label, J, kappa in configs:
        A = hopping_matrix(J)
        fill = N // 2
        C, evals, _ = ground_state_C(A, fill=fill)
        a_sites = list(range(N // 2))
        C_A = C[np.ix_(a_sites, a_sites)]
        S, w, xi = entropy_from_C_A(C_A)
        T_eff = fit_T_eff(xi, w)
        T_U = (float(kappa) / (2 * np.pi)) if kappa is not None else None
        out.append(
            ExactResult(
                label=label,
                N=N,
                kappa=kappa,
                J=J.tolist(),
                fill=fill,
                energies=evals.tolist(),
                S_A=S,
                n_A=np.diag(C_A).real.tolist(),
                eigs_C_A=w.tolist(),
                ent_eps=[float(x) if np.isfinite(x) else (1e9 if x > 0 else -1e9) for x in xi],
                T_eff=T_eff,
                T_U=T_U,
                C=C.tolist(),
            )
        )
    return out


def occupied_orbitals(A: np.ndarray, fill: int | None = None) -> np.ndarray:
    """Return N x fill matrix of occupied eigenvectors (for Givens prep)."""
    evals, evecs = np.linalg.eigh(A)
    N = A.shape[0]
    if fill is None:
        fill = N // 2
    return evecs[:, :fill]


if __name__ == "__main__":
    results = run_exact(N=4)
    results6 = run_exact(N=6)
    payload = {
        "N4": [asdict(r) for r in results],
        "N6": [asdict(r) for r in results6],
    }
    outp = ROOT / "results" / "exact_free_fermion.json"
    outp.write_text(json.dumps(payload, indent=2))
    print("Wrote", outp)
    for r in results:
        print(f"N=4 {r.label}: S_A={r.S_A:.4f} T_eff={r.T_eff} T_U={r.T_U} n_A={r.n_A}")

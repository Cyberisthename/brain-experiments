"""Knapsack and random QUBO problem generators + objective helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class BinaryProblem:
    name: str
    n: int
    # objective: maximize f(x) for x in {0,1}^n
    evaluate: Callable[[np.ndarray], float]
    # optional adjacency / coupling magnitude for GGraph (n x n symmetric, diag 0)
    structure: np.ndarray
    meta: dict


def knapsack(n: int, rng: np.random.Generator, capacity_frac: float = 0.4) -> BinaryProblem:
    weights = rng.integers(1, 20, size=n).astype(np.float64)
    values = rng.integers(1, 20, size=n).astype(np.float64)
    capacity = float(max(1, int(capacity_frac * weights.sum())))
    # penalty QUBO-style: value - P * max(0, w·x - C)^2  (soft)
    P = float(values.sum() + 1.0)

    def evaluate(x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64).ravel()
        total_w = float(weights @ x)
        total_v = float(values @ x)
        overflow = max(0.0, total_w - capacity)
        return total_v - P * overflow * overflow

    # structure: connect items with similar weight (for G relevance)
    structure = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            w = 1.0 / (1.0 + abs(weights[i] - weights[j]))
            structure[i, j] = structure[j, i] = w

    return BinaryProblem(
        name="knapsack",
        n=n,
        evaluate=evaluate,
        structure=structure,
        meta={"weights": weights, "values": values, "capacity": capacity, "P": P},
    )


def random_qubo(n: int, rng: np.random.Generator) -> BinaryProblem:
    # Symmetric J, linear h; maximize x^T Q x with Q = diag(h) + 0.5*offdiag(J)
    J = rng.normal(0, 1.0, size=(n, n))
    J = 0.5 * (J + J.T)
    np.fill_diagonal(J, 0.0)
    h = rng.normal(0, 0.5, size=n)

    def evaluate(x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64).ravel()
        return float(h @ x + x @ J @ x)

    structure = np.abs(J).copy()
    return BinaryProblem(
        name="qubo",
        n=n,
        evaluate=evaluate,
        structure=structure,
        meta={"J": J, "h": h},
    )


def maxcut_as_problem(A: np.ndarray) -> BinaryProblem:
    from maxcut import cut_value_np

    n = A.shape[0]
    A = np.asarray(A, dtype=np.float64)

    def evaluate(x: np.ndarray) -> float:
        return cut_value_np(A, x)

    return BinaryProblem(
        name="maxcut",
        n=n,
        evaluate=evaluate,
        structure=np.asarray(A, dtype=np.float64),
        meta={"A": A},
    )

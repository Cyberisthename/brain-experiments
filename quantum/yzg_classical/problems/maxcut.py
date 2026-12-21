"""MaxCut graphs, brute-force OPT, cut value helpers."""
from __future__ import annotations

import itertools
from typing import Iterable

import numpy as np


def erdos_renyi(n: int, p: float, rng: np.random.Generator) -> np.ndarray:
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                A[i, j] = A[j, i] = 1.0
    # ensure connected-ish: if isolated, add an edge
    deg = A.sum(axis=1)
    for i in np.where(deg == 0)[0]:
        j = (i + 1) % n
        A[i, j] = A[j, i] = 1.0
    return A


def cycle_plus_chords(n: int, chords: Iterable[tuple[int, int]] | None = None) -> np.ndarray:
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        j = (i + 1) % n
        A[i, j] = A[j, i] = 1.0
    if chords is None:
        chords = [(0, n // 2), (1, 1 + n // 2), (2, 2 + n // 2)]
    for i, j in chords:
        i, j = int(i) % n, int(j) % n
        if i != j:
            A[i, j] = A[j, i] = 1.0
    return A


def cut_value(A: np.ndarray, bits: np.ndarray) -> float:
    """bits in {0,1}^n or {-1,1}^n; cut = sum_{i<j} A_ij * [s_i != s_j]."""
    x = np.asarray(bits, dtype=np.int8).reshape(-1)
    if x.min() < 0:
        s = x  # already ±1
    else:
        s = 2 * x - 1
    # 0.5 * sum A_ij (1 - s_i s_j)
    return float(0.5 * np.sum(A * (1.0 - np.outer(s, s))) / 2.0)  # /2 because A symmetric double-counts


def cut_value_fast(A: np.ndarray, bits: np.ndarray) -> float:
    x = np.asarray(bits, dtype=np.int8).ravel()
    if x.min() < 0:
        x = ((x + 1) // 2).astype(np.int8)
    n = len(x)
    c = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] and x[i] != x[j]:
                c += A[i, j]
    return float(c)


def brute_opt(A: np.ndarray) -> tuple[float, np.ndarray]:
    n = A.shape[0]
    assert n <= 16
    best = -1.0
    best_x = np.zeros(n, dtype=np.int8)
    # fix bit0=0 by symmetry
    for bits in itertools.product([0, 1], repeat=n - 1):
        x = np.array((0,) + bits, dtype=np.int8)
        c = cut_value_fast(A, x)
        if c > best:
            best = c
            best_x = x
    return best, best_x


def approx_ratio(A: np.ndarray, bits: np.ndarray, opt: float | None = None) -> float:
    if opt is None:
        opt, _ = brute_opt(A)
    if opt <= 0:
        return 0.0
    return cut_value_fast(A, bits) / opt


def cut_value_np(A: np.ndarray, bits: np.ndarray) -> float:
    """Vectorized cut; matches cut_value_fast on {0,1} bits."""
    x = np.asarray(bits, dtype=np.int8).ravel()
    if x.min() < 0:
        s = x.astype(np.float64)
    else:
        s = (2 * x - 1).astype(np.float64)
    # 0.25 * sum_{i,j} A_ij (1 - s_i s_j) == sum_{i<j} A_ij [s_i != s_j]
    return float(0.25 * np.sum(A * (1.0 - np.outer(s, s))))

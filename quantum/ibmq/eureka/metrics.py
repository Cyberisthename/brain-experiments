#!/usr/bin/env python3
"""Held-out NLL (bits), TVD, BIC, paired bootstrap."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

LN2 = math.log(2.0)
SEED = 20261103
N_BOOT = 2000


def binomial_nll_bits(n0: np.ndarray, n: np.ndarray, p0: np.ndarray, eps: float = 1e-12) -> float:
    """Sum of binomial NLLs in bits over conditions."""
    p0 = np.clip(np.asarray(p0, float), eps, 1.0 - eps)
    n0 = np.asarray(n0, float)
    n = np.asarray(n, float)
    n1 = n - n0
    # -log2 Binom likelihood without coeff (same for all models): n0 log p + n1 log(1-p)
    ll = n0 * np.log(p0) + n1 * np.log(1.0 - p0)
    return float(-np.sum(ll) / LN2)


def tvd_bernoulli(p_emp: np.ndarray, p_pred: np.ndarray) -> float:
    """Mean TVD for binary outcomes: |p-q|."""
    return float(np.mean(np.abs(np.asarray(p_emp) - np.asarray(p_pred))))


def bic_from_nll_bits(nll_bits: float, k: int, n_shots_total: int) -> float:
    """BIC = k ln N - 2 ln L; ln L = -nll_bits * ln2."""
    return float(k * math.log(max(n_shots_total, 1)) + 2.0 * nll_bits * LN2)


def paired_bootstrap_delta(
    losses_a: np.ndarray,
    losses_b: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """losses_* shape (n_conditions,). Δ = mean(a - b); positive => a worse than b."""
    a = np.asarray(losses_a, float)
    b = np.asarray(losses_b, float)
    assert a.shape == b.shape
    rng = np.random.default_rng(seed)
    n = len(a)
    d = a - b
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(np.mean(d[idx]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "delta_mean": float(np.mean(d)),
        "ci95": [float(lo), float(hi)],
        "excludes_0": not (lo <= 0.0 <= hi),
        "n_boot": n_boot,
        "n_conditions": int(n),
    }


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        raw = pvals[i] * (m - rank)
        prev = max(prev, min(raw, 1.0))
        adj[i] = prev
    return adj


def score_xy_series(series: dict, pred_fn: Callable) -> dict:
    """pred_fn(t) -> (p0x, p0y) arrays matching series['t_us']."""
    t = series["t_us"]
    px, py = pred_fn(t)
    nll = binomial_nll_bits(series["n0x"], series["nx"], px) + binomial_nll_bits(
        series["n0y"], series["ny"], py
    )
    tvd = 0.5 * (
        tvd_bernoulli(series["p0x"], px) + tvd_bernoulli(series["p0y"], py)
    )
    # per-condition nll for bootstrap (each delay = one condition, X+Y pooled)
    per = []
    for i in range(len(t)):
        ni = binomial_nll_bits(
            np.array([series["n0x"][i]]), np.array([series["nx"][i]]), np.array([px[i]])
        ) + binomial_nll_bits(
            np.array([series["n0y"][i]]), np.array([series["ny"][i]]), np.array([py[i]])
        )
        per.append(ni)
    return {
        "nll_bits": float(nll),
        "tvd_mean": float(tvd),
        "per_condition_nll_bits": per,
        "n_shots": int(np.sum(series["nx"]) + np.sum(series["ny"])),
    }

"""Locked statistical tests: McNemar, Holm, Wilcoxon, binomial."""
from __future__ import annotations
from typing import Sequence
import math


def mcnemar_twosided(n01: int, n10: int) -> float:
    """Exact two-sided McNemar (binomial) on discordant pairs; continuity not needed for exact."""
    n = n01 + n10
    if n == 0:
        return 1.0
    # exact: 2 * sum_{k=b}^n Binom(n,k)(0.5)^n where b = max(n01,n10)
    b = max(n01, n10)
    # compute with math.comb
    total = 0.0
    for k in range(b, n + 1):
        total += math.comb(n, k)
    p = 2.0 * total / (2 ** n)
    return min(1.0, p)


def discordant(a_correct: Sequence[int], b_correct: Sequence[int]) -> tuple[int, int, float]:
    """a vs b: n01 = a wrong b right, n10 = a right b wrong. Returns n01,n10,p for A better? 
    McNemar tests marginal homogeneity. For A4 vs A2 we pass a=A4, b=A2; n01=A4 wrong A2 right, n10=A4 right A2 wrong.
    """
    assert len(a_correct) == len(b_correct)
    n01 = n10 = 0
    for x, y in zip(a_correct, b_correct):
        if x == 0 and y == 1:
            n01 += 1
        elif x == 1 and y == 0:
            n10 += 1
    return n01, n10, mcnemar_twosided(n01, n10)


def holm_bonferroni(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        factor = m - rank
        val = min(1.0, pvalues[i] * factor)
        val = max(val, prev)
        adj[i] = val
        prev = val
    return adj


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank on paired diffs x-y. Exact for n<=20 via enumeration-ish;
    use scipy if available."""
    try:
        from scipy.stats import wilcoxon

        d = [a - b for a, b in zip(x, y)]
        if all(abs(v) < 1e-15 for v in d):
            return 1.0
        res = wilcoxon(d, zero_method="wilcox", alternative="two-sided", mode="auto")
        return float(res.pvalue)
    except Exception:
        # fallback: sign test
        pos = sum(1 for a, b in zip(x, y) if a > b)
        neg = sum(1 for a, b in zip(x, y) if a < b)
        n = pos + neg
        if n == 0:
            return 1.0
        return mcnemar_twosided(pos, neg)


def binomial_twosided(k: int, n: int, p: float = 0.5) -> float:
    if n == 0:
        return 1.0
    # two-sided exact
    probs = [math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(n + 1)]
    target = probs[k]
    return min(1.0, sum(pr for pr in probs if pr <= target + 1e-15))

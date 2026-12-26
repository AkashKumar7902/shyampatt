"""Intervals for the evaluation. Small Ns are normal here, so every rate carries its range."""
from __future__ import annotations

import math

import numpy as np


def wilson(n: int, m: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for n successes out of m. Unlike the textbook interval it stays
    inside [0, 1] and is not zero-width at 0 of m or m of m. With m == 0 nothing is known."""
    if m == 0:
        return (0.0, 1.0)
    p = n / m
    d = 1 + z * z / m
    c = (p + z * z / (2 * m)) / d
    h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def paired_bootstrap(a: list[float], b: list[float], groups: list | None = None,
                     n: int = 5000, seed: int = 7) -> dict:
    """Mean(a - b) with a 95% range, resampling QUERIES (both systems answer the same ones).

    `groups` (e.g. the lecture of each query) resamples whole groups instead: queries from one
    lecture succeed and fail together, so resampling them one by one makes the range too narrow.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) == 0:
        return {"diff": None, "low": None, "high": None, "n": 0}
    rng = np.random.default_rng(seed)
    if groups is None:
        means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    else:
        g = np.unique(np.asarray(groups, dtype=str), return_inverse=True)[1]
        k = g.max() + 1
        s, c = np.bincount(g, d, k), np.bincount(g, minlength=k)
        pick = rng.integers(0, k, (n, k))
        means = s[pick].sum(1) / c[pick].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "low": float(lo), "high": float(hi), "n": len(d)}

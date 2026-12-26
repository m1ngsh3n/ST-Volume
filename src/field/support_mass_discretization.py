from __future__ import annotations
import numbers
import numpy as np


def _budget(n: int) -> int:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, numbers.Integral) or n < 1:
        raise ValueError("n must be a positive integer")
    return int(n)


def _stratified_indices(probability, n, rng):
    cdf = np.cumsum(np.asarray(probability, float))
    cdf /= cdf[-1]  # Numerical CDF unit conversion, not OT marginal repair.
    cdf[-1] = 1.
    u = (np.arange(n)+rng.random(n))/n
    return np.searchsorted(cdf, u, side="right")

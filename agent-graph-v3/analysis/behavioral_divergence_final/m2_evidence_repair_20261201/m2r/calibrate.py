"""Calibration: conformal p-values with explicit support, compatibility pools,
three-valued per-dimension decisions and the three-valued logical OR.

Decision rule per dimension (target statistic interval ``[lo, hi]``):

    positive  if p(lo) <= alpha                      (even the lower bound alarms)
    negative  if hi < inf and p(hi) > alpha          (even the upper bound is benign)
    unknown   otherwise, or when the pool has fewer than ``min_units``
              independent calibration units

with ``p(s) = (1 + #{null_hi >= s}) / (n + 1)`` computed against the *upper*
bounds of null statistics (an undetermined null unit counts as exceeding every
score), which is conservative for missing null evidence.

Execution rule: three-valued OR over the four dimensions -- positive if any
dimension is positive; negative only if every required dimension is evaluable
and negative; unknown otherwise.  No weighted composite.
"""
from __future__ import annotations

import bisect
import hashlib
import math
from typing import Dict, Iterable, List, Optional, Sequence

INF = math.inf
ALPHA = 0.025
MIN_UNITS = 39          # smallest pool for which p can reach 0.025


def digest(x) -> int:
    return int(hashlib.sha256(str(x).encode()).hexdigest(), 16)


class Null:
    """Sorted null statistics (upper bounds) with conservative tail counts."""

    def __init__(self, values: Iterable[float]):
        self.v = sorted(values)
        self.n = len(self.v)

    def p(self, s: float) -> float:
        ge = self.n - bisect.bisect_left(self.v, s)
        return (1 + ge) / (self.n + 1)

    def threshold(self, alpha: float = ALPHA) -> float:
        """Smallest s with p(s) <= alpha (inf when unattainable)."""
        if self.n == 0:
            return INF
        k = math.ceil((self.n + 1) * (1 - alpha))
        if k > self.n:
            return INF
        t = self.v[k - 1]
        # p(s) <= alpha needs #{null >= s} <= (n+1)alpha - 1
        return math.nextafter(t, INF)


def decide(lo: Optional[float], hi: Optional[float], null: Optional[Null],
           alpha: float = ALPHA, min_units: int = MIN_UNITS) -> Optional[bool]:
    if null is None or null.n < min_units or lo is None:
        return None
    if null.p(lo) <= alpha:
        return True
    if hi is not None and hi < INF and null.p(hi) > alpha:
        return False
    return None


def or3(flags: Sequence[Optional[bool]]) -> Optional[bool]:
    if any(f is True for f in flags):
        return True
    if flags and all(f is False for f in flags):
        return False
    return None


def wilson(k: int, n: int, z: float = 1.959964) -> List[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, mid - rad), min(1.0, mid + rad)]


def cluster_bootstrap(rows: List[tuple], n_boot: int = 2000, seed: int = 20261201) -> List[float]:
    """Percentile interval of a rate over cluster-resampled rows (cluster, 0/1)."""
    import numpy as np
    by: Dict[str, List[int]] = {}
    for c, y in rows:
        by.setdefault(c, []).append(int(y))
    keys = sorted(by)
    if not keys:
        return [0.0, 1.0]
    arr = np.array([[sum(by[k]), len(by[k])] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=n_boot)
    z = w @ arr
    r = z[:, 0] / np.maximum(z[:, 1], 1)
    return [float(np.quantile(r, .025)), float(np.quantile(r, .975))]

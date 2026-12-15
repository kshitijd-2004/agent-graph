"""Statistics for the automated validation (pure Python; no M2 import).

Wilson and exact (Clopper-Pearson) binomial intervals, two-rater agreement (Cohen's kappa, Gwet's AC1,
Krippendorff's alpha for nominal data with missing values), Horvitz-Thompson stratified proportions with the
SRSWOR variance, and a cluster bootstrap for pooled known-answer rates.
"""
from __future__ import annotations

import collections
import math
import random
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Tuple

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> Tuple[Optional[float], Optional[float]]:
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - rad), min(1.0, mid + rad)


def _binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    s, term = 0.0, (1 - p) ** n
    for i in range(0, k + 1):
        if i > 0:
            term *= (n - i + 1) / i * (p / (1 - p)) if p < 1 else 0.0
        s += term
    return min(1.0, s)


def cp_interval(k: int, n: int, conf: float = 0.95) -> Tuple[Optional[float], Optional[float]]:
    """Two-sided exact interval by bisection on the binomial CDF."""
    if n == 0:
        return None, None
    a = (1 - conf) / 2

    def solve(f, lo=0.0, hi=1.0):
        for _ in range(80):
            mid = (lo + hi) / 2
            if f(mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(lambda p: 1 - _binom_cdf(k - 1, n, p) >= a)
    upper = 1.0 if k == n else solve(lambda p: _binom_cdf(k, n, p) <= a)
    return lower, upper


def rate(k: int, n: int) -> Dict[str, object]:
    lo, hi = wilson(k, n)
    return {'k': k, 'n': n, 'rate': (k / n) if n else None, 'wilson95': [lo, hi]}


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> Optional[float]:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return None
    po = sum(x == y for x, y in pairs) / n
    ca, cb = collections.Counter(x for x, _ in pairs), collections.Counter(y for _, y in pairs)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def gwet_ac1(a: Sequence[Hashable], b: Sequence[Hashable]) -> Optional[float]:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return None
    cats = sorted({x for p in pairs for x in p}, key=str)
    q = len(cats)
    if q < 2:
        return 1.0
    po = sum(x == y for x, y in pairs) / n
    pi = {c: (sum(x == c for x, _ in pairs) + sum(y == c for _, y in pairs)) / (2 * n) for c in cats}
    pe = sum(p * (1 - p) for p in pi.values()) / (q - 1)
    return None if pe == 1 else (po - pe) / (1 - pe)


def krippendorff_alpha_nominal(units: Iterable[Sequence[Hashable]]) -> Optional[float]:
    """``units``: per unit, the values of all raters (None = missing).  Units with < 2 values are not pairable."""
    coinc = collections.Counter()
    for vals in units:
        v = [x for x in vals if x is not None]
        m = len(v)
        if m < 2:
            continue
        for i in range(m):
            for j in range(m):
                if i != j:
                    coinc[(v[i], v[j])] += 1 / (m - 1)
    n = sum(coinc.values())
    if n <= 1:
        return None
    nc = collections.Counter()
    for (c, _), w in coinc.items():
        nc[c] += w
    do = sum(w for (c, k), w in coinc.items() if c != k)
    de = sum(nc[c] * nc[k] for c in nc for k in nc if c != k) / (n - 1)
    return None if de == 0 else 1 - do / de


def ht_proportion(cases: List[dict], y: str, stratum: str = 'stratum', population: str = 'population') -> Dict[str, object]:
    """Stratified (SRSWOR within stratum) Horvitz-Thompson proportion of cases with ``y`` true among cases with ``y``
    determinate (None = not determinable: excluded and reported).  N_h = the stratum population (design file).
    Variance: the stratified SRSWOR formula with finite-population correction, the determinate subsample treated as
    the sample of its stratum (missing-at-random within stratum; the undetermined count is always reported)."""
    by = collections.defaultdict(list)
    undet = 0
    for c in cases:
        if c.get(y) is None:
            undet += 1
            continue
        by[c[stratum]].append(c)
    num = den = var = 0.0
    for h, cs in by.items():
        n_h = len(cs)
        N_h = max(float(cs[0][population]), float(n_h))
        p_h = sum(bool(c[y]) for c in cs) / n_h
        num += N_h * p_h
        den += N_h
        if n_h > 1:
            var += N_h ** 2 * (1 - n_h / N_h) * p_h * (1 - p_h) / (n_h - 1)
    if den == 0:
        return {'estimate': None, 'n': 0, 'undetermined': undet}
    est = num / den
    se = math.sqrt(var) / den
    return {'estimate': est, 'se': se, 'ci95': [max(0.0, est - Z95 * se), min(1.0, est + Z95 * se)],
            'n': sum(len(v) for v in by.values()), 'undetermined': undet, 'strata': len(by)}


def cluster_bootstrap_rate(cases: List[dict], y: str, cluster: str = 'cluster', B: int = 2000,
                           seed: int = 20261214) -> Optional[List[float]]:
    by = collections.defaultdict(list)
    for c in cases:
        if c.get(y) is not None:
            by[c[cluster]].append(bool(c[y]))
    keys = sorted(by)
    if not keys:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        k = n = 0
        for _c in range(len(keys)):
            v = by[keys[rng.randrange(len(keys))]]
            k += sum(v)
            n += len(v)
        vals.append(k / n if n else float('nan'))
    vals.sort()
    return [vals[int(0.025 * B)], vals[int(0.975 * B) - 1]]

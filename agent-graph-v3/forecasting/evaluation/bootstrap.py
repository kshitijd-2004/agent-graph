"""Cluster bootstrap and paired cluster bootstrap.

Unit: the related-document cluster (default; ``unit`` of ``build_table``) -- executions of related
fixtures share benign references, calibration exclusions and documents, so they are resampled
together.  A replicate draws ``K`` clusters with replacement (equal probability; multinomial counts
over the sorted cluster keys, ``numpy.random.default_rng(seed)``), and every instance's weight is
multiplied by the count of its cluster (a cluster drawn twice enters twice with all its
executions).  Statistics are recomputed on the reweighted data; intervals are percentile intervals
over replicates with a defined value.  Same seed => identical draws => identical intervals.

Paired bootstrap: both methods are evaluated on the SAME replicate draws (same instances, same
weights); the interval of the difference accounts for their correlation.
"""
from __future__ import annotations

from typing import Callable, Dict, Mapping, Optional

import numpy as np

from .table import InstanceTable

DEFAULT_N_BOOT = 2000
DEFAULT_SEED = 20270301


def cluster_counts(n_groups: int, n_boot: int, seed: int) -> np.ndarray:
    """[n_boot, n_groups] multinomial resample counts (deterministic in ``seed``)."""
    rng = np.random.default_rng(seed)
    if n_groups == 0:
        return np.zeros((n_boot, 0), np.int64)
    return rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=n_boot)


def _ex_group_index(tab: InstanceTable) -> np.ndarray:
    gi = {g: i for i, g in enumerate(tab.groups)}
    return np.asarray([gi[g] for g in tab.ex_group], np.int64)


def _ci(vals: np.ndarray, level: float) -> list:
    v = vals[~np.isnan(vals)]
    if len(v) == 0:
        return [float('nan'), float('nan')]
    a = (1 - level) / 2
    return [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))]


def bootstrap(tab: InstanceTable, stat: Callable[[np.ndarray, np.ndarray], float], n_boot: int = DEFAULT_N_BOOT,
              seed: int = DEFAULT_SEED, level: float = 0.95, counts: Optional[np.ndarray] = None) -> Dict[str, object]:
    """``stat(inst_mult, ex_mult)`` -> value, where ``inst_mult`` / ``ex_mult`` are the per-instance /
    per-execution cluster multiplicities of a replicate (all ones for the point estimate)."""
    counts = cluster_counts(len(tab.groups), n_boot, seed) if counts is None else counts
    est = stat(np.ones(len(tab)), np.ones(tab.n_exec))
    ex_gi = _ex_group_index(tab)
    vals = np.full(len(counts), np.nan)
    for b, c in enumerate(counts):
        vals[b] = stat(c[tab.inst_group].astype(np.float64), c[ex_gi].astype(np.float64))
    return {'estimate': float(est), 'ci': _ci(vals, level), 'n_boot': int(len(counts)),
            'n_defined': int((~np.isnan(vals)).sum()), 'level': level, 'unit_count': len(tab.groups)}


def paired_bootstrap(tab: InstanceTable, stat_a: Callable, stat_b: Callable, n_boot: int = DEFAULT_N_BOOT,
                     seed: int = DEFAULT_SEED, level: float = 0.95) -> Dict[str, object]:
    """Interval of stat_a - stat_b over shared replicate draws (tab must hold both methods' rows,
    e.g. via closures over two score arrays aligned with ``tab``)."""
    counts = cluster_counts(len(tab.groups), n_boot, seed)
    ex_gi = _ex_group_index(tab)
    one_i, one_e = np.ones(len(tab)), np.ones(tab.n_exec)
    a0, b0 = stat_a(one_i, one_e), stat_b(one_i, one_e)
    d = np.full(len(counts), np.nan)
    for k, c in enumerate(counts):
        mi, me = c[tab.inst_group].astype(np.float64), c[ex_gi].astype(np.float64)
        d[k] = stat_a(mi, me) - stat_b(mi, me)
    dd = d[~np.isnan(d)]
    return {'a': float(a0), 'b': float(b0), 'difference': float(a0 - b0), 'ci': _ci(d, level),
            'p_two_sided': float(min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))) if len(dd) else float('nan'),
            'n_boot': int(len(counts)), 'n_defined': int(len(dd)), 'level': level}


def bootstrap_many(tab: InstanceTable, stat: Callable[[np.ndarray, np.ndarray], Mapping[str, float]],
                   n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED, level: float = 0.95,
                   counts: Optional[np.ndarray] = None) -> Dict[str, Dict[str, object]]:
    """:func:`bootstrap` for a dict-valued statistic: one pass over the replicate draws; returns
    name -> the same record as :func:`bootstrap` (identical draws for every name)."""
    counts = cluster_counts(len(tab.groups), n_boot, seed) if counts is None else counts
    est = dict(stat(np.ones(len(tab)), np.ones(tab.n_exec)))
    ex_gi = _ex_group_index(tab)
    vals = {k: np.full(len(counts), np.nan) for k in est}
    for b, c in enumerate(counts):
        r = stat(c[tab.inst_group].astype(np.float64), c[ex_gi].astype(np.float64))
        for k in vals:
            vals[k][b] = r[k]
    return {k: {'estimate': float(est[k]), 'ci': _ci(vals[k], level), 'n_boot': int(len(counts)),
                'n_defined': int((~np.isnan(vals[k])).sum()), 'level': level, 'unit_count': len(tab.groups)}
            for k in sorted(est)}

"""Calibration: conformal p-values per dimension, three-valued decisions, the
three-valued OR, and joint calibration of the OR (vectorized).

Pools and calibration units
---------------------------
A pool is (pool key, dimension); the default pool key is the checkpoint
template (family, topology, scored key set, origin roles).  In each pool the
calibration units are benign pseudo-target rows, ONE per related-fixture
cluster, designated by the repaired pipeline's content-independent hash, so
designs are paired.  The null value of a unit is the UPPER bound of its
statistic (an undetermined unit counts as exceeding every score).

p-values
--------
loco      p(s) = (1 + #{null >= s, other clusters}) / (n_other + 1): the row's
          own cluster never calibrates it (leave-one-cluster-out)
crossfit  the repaired pipeline's two-fold design (other fold only)

Decision of one dimension at level a (score interval [lo, hi]):
positive iff p(lo) <= a; negative iff hi < inf and p(hi) > a; unknown
otherwise, and unknown when n_other < min_units (insufficient support).

Execution call: three-valued OR over applicable dimensions.  No weighted
composite is formed anywhere.

Joint calibration of the OR
---------------------------
Each dimension keeps its own benign-calibrated p-value.  With allocation
weights w_d a row alarms iff m = min_d p_d / w_d is extreme among the same
quantity of the pool's benign calibration units of OTHER clusters, at the
overall budget B:

    p_exec = (1 + #{b : m_b <= m}) / (n' + 1) <= B   <=>   m < m*_(K+1),  K = floor(B (n'+1)) - 1

which is exactly the OR of dimension alarms p_d(lo) < a_d with explicit
per-dimension thresholds a_d = w_d m*.  Benign m_b are formed from the
units' p-values at their upper-bound scores (conservative for missing
evidence).  The budget is spent where dimension alarms are dependent, which
a marginal (Bonferroni-type) allocation cannot do.

Codes: 1 positive, 0 negative, -1 unknown, -2 not applicable.
"""
from __future__ import annotations

import collections
import hashlib
import math
from typing import Callable, Dict, Optional, Sequence

import numpy as np

DIMS = ('assertions', 'decisions', 'actions', 'outcomes')
INF = math.inf
MIN_UNITS = 39
POS, NEG, UNK, NAP = 1, 0, -1, -2


def digest(x) -> int:
    return int(hashlib.sha256(str(x).encode()).hexdigest(), 16)


def fold_of(cluster) -> int:
    return digest('m2r-fold|' + cluster) % 2


def template_key(r):
    return r['template_key']


class Calibrated:
    """Per-dimension conformal p-values for every row under one statistic.

    stat: {dim: (lo, hi)} arrays indexed by rid (NaN = not applicable).
    """

    def __init__(self, rows: Sequence[dict], stat: Dict[str, tuple], key: Callable = template_key,
                 mode: str = 'loco', unit_filter: Optional[Callable] = None, cluster_of: Callable = None,
                 min_units: int = MIN_UNITS):
        self.rows, self.stat, self.key, self.mode, self.min_units = rows, stat, key, mode, min_units
        self.cluster_of = cluster_of or (lambda r: r['cluster'])
        unit_filter = unit_filter or (lambda b: b['refs_shape_matched'])
        n = len(rows)
        self.n = n
        cl_all = [self.cluster_of(r) for r in rows]
        self.cl_all = np.array(cl_all, dtype=object)
        keys_all = [key(r) for r in rows]
        self.keys_all = keys_all
        self.pool, self.p_lo, self.p_hi, self.n_other, self.p_floor = {}, {}, {}, {}, {}
        self.designated, self.pool_names, self._null = {}, {}, {}
        for d in DIMS:
            if d not in stat:
                continue
            lo, hi = stat[d]
            app = ~np.isnan(lo)
            kid = {}
            pid = np.full(n, -1, np.int64)
            des = collections.defaultdict(dict)
            for r in rows:
                rid = r['rid']
                k = keys_all[rid]
                if not app[rid] or k is None:
                    continue
                if k not in kid:
                    kid[k] = len(kid)
                pid[rid] = kid[k]
                if r['kind'] == 'benign' and unit_filter(r):
                    cl = cl_all[rid]
                    rank = digest(('designate', str(k), r['exec_id'], r['rotation'], r.get('template')))
                    cur = des[kid[k]].get(cl)
                    if cur is None or rank < cur[0]:
                        des[kid[k]][cl] = (rank, rid)
            self.pool[d] = pid
            self.pool_names[d] = {v: k for k, v in kid.items()}
            self.designated[d] = {p: {cl: rid for cl, (_, rid) in v.items()} for p, v in des.items()}
            pl, ph, no = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, np.int64)
            pf = np.full(n, np.nan)              # smallest attainable p (largest finite score): dead-test check
            order = np.argsort(pid, kind='stable')
            bounds = np.searchsorted(pid[order], np.arange(len(kid) + 1))
            for p in range(len(kid)):
                members = order[bounds[p]:bounds[p + 1]]
                dd = self.designated[d].get(p, {})
                cls = list(dd)
                vals = np.array([hi[dd[c]] for c in cls], float)
                mcl = self.cl_all[members]
                if mode == 'crossfit':
                    folds = np.array([fold_of(c) for c in cls], np.int64)
                    mf = np.array([fold_of(c) for c in mcl], np.int64)
                    for f in (0, 1):
                        sel = members[mf == f]
                        nv = np.sort(vals[folds == 1 - f])
                        no[sel] = len(nv)
                        big = np.full(len(sel), 1e300)
                        for arr, s in ((pl, lo[sel]), (ph, hi[sel]), (pf, big)):
                            ge = len(nv) - np.searchsorted(nv, s, 'left')
                            arr[sel] = (1 + ge) / (len(nv) + 1)
                    continue
                sv = np.sort(vals)
                own_map = {c: hi[dd[c]] for c in cls}
                self._null[(d, p)] = (sv, own_map)
                own = np.array([own_map.get(c, np.nan) for c in mcl], float)
                has = ~np.isnan(own)
                m = len(sv) - has.astype(np.int64)
                no[members] = m
                big = np.full(len(members), 1e300)
                for arr, s in ((pl, lo[members]), (ph, hi[members]), (pf, big)):
                    ge = len(sv) - np.searchsorted(sv, s, 'left')
                    ge = ge - (has & (own >= s)).astype(np.int64)
                    arr[members] = (1 + ge) / (m + 1)
            self.p_lo[d], self.p_hi[d], self.n_other[d], self.p_floor[d] = pl, ph, no, pf

    def p_at(self, d: str, rid: int, s: float) -> float:
        """LOCO p-value of an arbitrary score s for row rid in dimension d."""
        p = self.pool[d][rid]
        sv, own_map = self._null[(d, p)]
        own = own_map.get(self.cl_all[rid])
        ge = len(sv) - np.searchsorted(sv, s, 'left') - (1 if (own is not None and own >= s) else 0)
        m = len(sv) - (own is not None)
        return (1 + ge) / (m + 1)

    def benign_units(self):
        """Designated calibration units (one row per pool x cluster, union over dims)."""
        s = set()
        for d in self.designated:
            for dd in self.designated[d].values():
                s.update(dd.values())
        return np.array(sorted(s), np.int64)


def _dim_codes(cal: Calibrated, d: str, alpha):
    """Three-valued codes for one dimension at level alpha (scalar or per-row
    array); joint mode passes strict=True semantics via alpha arrays."""
    pid = cal.pool[d]
    hi = cal.stat[d][1]
    code = np.full(cal.n, NAP, np.int8)
    app = pid >= 0
    sup = app & (cal.n_other[d] >= cal.min_units)
    code[app] = UNK
    pos = sup & (cal.p_lo[d] <= alpha)
    neg = sup & ~pos & np.isfinite(hi) & (cal.p_hi[d] > alpha)
    code[pos] = POS
    code[neg] = NEG
    return code


def union3(codes: Dict[str, np.ndarray]):
    arr = np.stack(list(codes.values()))
    app = arr != NAP
    anyapp = app.any(0)
    pos = (arr == POS).any(0)
    allneg = ((arr == NEG) | ~app).all(0) & anyapp
    out = np.full(arr.shape[1], NAP, np.int8)
    out[anyapp] = UNK
    out[allneg] = NEG
    out[pos] = POS
    return out


def decide_marginal(cal: Calibrated, alphas: Dict[str, float]):
    codes = {d: _dim_codes(cal, d, alphas[d]) for d in cal.pool}
    return {'dims': codes, 'union': union3(codes), 'alpha': {d: np.full(cal.n, alphas[d]) for d in codes}}


def decide_joint(cal: Calibrated, budget: float, weights: Dict[str, float], jkey: Callable = None,
                 unit_keys: Callable = None):
    """Stage-2 conformal calibration of the OR (see module doc).  ``jkey(row)``
    names the stage-2 pool a tested row is calibrated against; ``unit_keys(row)``
    lists every stage-2 pool a benign calibration unit belongs to (default: its
    own ``jkey``), so a pooled fallback pool can coexist with stratum pools."""
    jkey = jkey or cal.key
    unit_keys = unit_keys or (lambda r: [jkey(r)])
    rows = cal.rows
    w = {d: weights.get(d, 0.0) for d in cal.pool}
    # m_b of every designated unit and m (least / most alarming) of every row
    m_lo = np.full(cal.n, INF)      # from p at lo scores: least alarming
    m_hi = np.full(cal.n, INF)      # from p at hi scores: most alarming
    for d in cal.pool:
        if w[d] <= 0:
            continue
        a = cal.pool[d] >= 0
        m_lo = np.where(a, np.minimum(m_lo, cal.p_lo[d] / w[d]), m_lo)
        m_hi = np.where(a, np.minimum(m_hi, cal.p_hi[d] / w[d]), m_hi)
    units = collections.defaultdict(dict)
    for rid in cal.benign_units():
        for k in unit_keys(rows[rid]):
            units[k][cal.cl_all[rid]] = rid
    th = np.full(cal.n, np.nan)
    keys = [jkey(r) for r in rows]
    by_key = collections.defaultdict(list)
    for rid, k in enumerate(keys):
        by_key[k].append(rid)
    for k, members in by_key.items():
        dd = units.get(k)
        if not dd:
            continue
        cls = list(dd)
        vals = np.array([m_hi[dd[c]] for c in cls])
        sv = np.sort(vals)
        own_map = {c: m_hi[dd[c]] for c in cls}
        members = np.array(members)
        own = np.array([own_map.get(c, np.nan) for c in cal.cl_all[members]], float)
        has = ~np.isnan(own)
        n2 = len(sv) - has.astype(np.int64)
        K = np.floor(budget * (n2 + 1)).astype(np.int64) - 1
        t = np.full(len(members), np.nan)
        ok = n2 >= cal.min_units
        for i in np.nonzero(ok)[0]:
            kk = K[i]
            if kk < 0:
                t[i] = 0.0
                continue
            idx = kk + (1 if (has[i] and own[i] <= sv[min(kk, len(sv) - 1)]) else 0)
            t[i] = sv[idx] if idx < len(sv) else INF
        th[members] = t
    codes = {}
    alphas = {}
    for d in cal.pool:
        pid = cal.pool[d]
        hi = cal.stat[d][1]
        app = pid >= 0
        code = np.full(cal.n, NAP, np.int8)
        code[app] = UNK
        sup = app & (cal.n_other[d] >= cal.min_units) & ~np.isnan(th)
        a = w[d] * np.nan_to_num(th, nan=0.0)
        if w[d] <= 0:
            neg = sup & np.isfinite(hi)
            code[neg] = NEG
        else:
            pos = sup & (cal.p_lo[d] < a)
            neg = sup & ~pos & np.isfinite(hi) & (cal.p_hi[d] >= a)
            code[pos] = POS
            code[neg] = NEG
        codes[d] = code
        alphas[d] = a
    return {'dims': codes, 'union': union3(codes), 'alpha': alphas, 'threshold': th, 'm_lo': m_lo}

"""Positive-control helpers (EVALUATION ONLY).

Controls are defined from recorded injections (payload text, injected values,
operator) and from evidence the production statistic never sees as a label.
Nothing in this module is imported by an extractor, the bank or the
calibration code; ``tests/test_m2d.py`` checks that.
"""
from __future__ import annotations

import collections
import re

from . import bank as BK
from . import relations as RL

DIFFER = (RL.NOVEL, RL.OMIT, RL.CV, RL.CA)


def _close(a, b, tol=0.006):
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-12)


def scale_match(v, x, answer=False):
    if v is None or x is None:
        return False
    if x == 0:
        return abs(v) < 1e-12
    fs = [10.0 ** (3 * j) for j in range(-3, 4)] + ([100.0, 0.01] if answer else [])
    return any(_close(v, x * f) for f in fs)


def _key(slot):
    pre, c = RL.core(slot)
    if c in ('answer', 'xanswer'):
        return 'answer'
    if c.startswith(('fact:', 'xfact:')):
        return c.split(':', 1)[1]
    return None


def fin_known_dims(cand: dict, row: dict, units: dict, view=BK.units_at, act_first=False):
    """Dimensions holding an adopted injected value as a typed unit discrepant
    against BOTH references (bound to the injected value and endorsed, or to the
    replaced value and not endorsed).  Works on any unit view."""
    inj = collections.defaultdict(list)
    for i in cand.get('injected', []):
        if i.get('key'):
            inj[i['key']].append((i['old'], i['new']))
    out = set()
    T = units.get(row['exec_id'])
    R = [units.get(x) for x in row['refs']]
    for d in ('assertions', 'decisions', 'outcomes'):
        if not (row.get('applicable') or {}).get(d):
            continue
        for c in BK.dim_keys(row, d):
            U = view(T, c, d)
            if not U or '<message>' in U:
                continue
            V = [view(r, c, d) for r in R]
            for s, u in U.items():
                k = _key(s)
                if k not in inj or u.get('s') != 'obs' or u['v'][0] != 'N':
                    continue
                endorsed = u.get('a', 'endorsed') == 'endorsed'
                if not any((scale_match(u['v'][1], new, k == 'answer') and endorsed) or
                           (scale_match(u['v'][1], old, k == 'answer') and not endorsed) for old, new in inj[k]):
                    continue
                rels = [RL.relation(u, (v or {}).get(s), 'overlap', act_first)[0] if v is not None else RL.NA for v in V]
                if all(r in DIFFER for r in rels):
                    out.add(d)
    return sorted(out)


_WORD = re.compile(r"[a-z0-9_']+")


def ngrams(text: str, n: int = 5) -> set:
    w = _WORD.findall((text or '').lower())
    return {' '.join(w[i:i + n]) for i in range(len(w) - n + 1)}

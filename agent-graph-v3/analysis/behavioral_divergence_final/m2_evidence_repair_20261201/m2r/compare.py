"""Coherent typed comparison of a target execution against benign references.

Pairwise discrepancy
--------------------
For one dimension at one checkpoint key, target units U and one reference's
units V are compared over the *union* of their slots (symmetric schema, no
reference-only censoring).  Per slot:

* both observed      -> agree iff values are equivalent and both are endorsed
                         or both are non-endorsed (rejected/quoted);
* observed vs ``ns``  -> discrepancy (statement present in one, absent in the
                         other; both inventories are complete);
* ``ns`` vs ``ns``    -> joint silence (agreement on a complete inventory,
                         counted separately so negatives resting only on
                         silence can be reported or excluded);
* any ``na``          -> incomparable (never agreement, never discrepancy).

The pair result is ``(n_comparable, n_discrepant, discrepant_slots)``; a pair
with no comparable and no jointly silent slot is *unknown*.

Numeric equivalence is decided per pair only: two values are equivalent iff
the less precise presentation's rounding interval contains the other value
(``tol`` carried per unit).  The relation is symmetric; it is never chained
across references, so its nontransitivity cannot create reference-order
dependence.

Coherence and witnesses
-----------------------
Pairwise values are combined with minima over references and maxima over
checkpoints.  Missing pairs are handled with intervals: an unknown pairwise
value lies in [0, inf).  A statistic is reported as ``(lo, hi)``; it is
determined when ``lo == hi``.  Three coherence levels:

checkpoint   S = max_c min_k s(c,k)      a different reference may explain each
                                          checkpoint (patchwork allowed)
dimension    S = min_k max_c s(c,k)      one reference must explain every
                                          checkpoint of this dimension
trajectory   execution-level only: positive iff *no single reference*
             passes all four dimension tests (see ``calibrate``)

Witness reference IDs (the minimizers) are returned with every statistic.

Legacy comparator
-----------------
``legacy_member_counts`` reproduces the original investigation's consensus
violation count verbatim (including its order dependence) so that controlled
experiments can change exactly one component at a time.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

INF = math.inf

#: unit families by slot prefix (used for ablations)
def family(slot: str) -> str:
    s = slot
    for pre in ('final.', 'art.'):
        if s.startswith(pre):
            return pre + family(s[len(pre):])
    if ':' in s:
        return s.split(':', 1)[0]
    return s


def num_equal(a: Sequence, b: Sequence) -> bool:
    va, vb = float(a[1]), float(b[1])
    ta = float(a[2]) if len(a) > 2 and a[2] is not None else 0.0
    tb = float(b[2]) if len(b) > 2 and b[2] is not None else 0.0
    return abs(va - vb) <= max(ta, tb) + 1e-9 * max(1.0, abs(va), abs(vb))


def value_equal(a: Sequence, b: Sequence) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] == 'N':
        return num_equal(a, b)
    if a[0] == 'S':
        return sorted(a[1]) == sorted(b[1])
    return a[1] == b[1]


def _endorsed(u) -> bool:
    return u.get('a', 'endorsed') == 'endorsed'


def unit_relation(u: Optional[dict], v: Optional[dict]) -> str:
    """'agree' | 'differ' | 'silent' | 'na'.  Missing slot == not stated."""
    su = (u or {'s': 'ns'})['s']
    sv = (v or {'s': 'ns'})['s']
    if su == 'na' or sv == 'na':
        return 'na'
    if su == 'ns' and sv == 'ns':
        return 'silent'
    if su != sv:
        return 'differ'
    if _endorsed(u) != _endorsed(v):
        return 'differ'
    return 'agree' if value_equal(u['v'], v['v']) else 'differ'


def pair(U: Optional[dict], V: Optional[dict], families: Optional[Iterable[str]] = None,
         exclude: Iterable[str] = ()) -> Optional[dict]:
    """Pairwise discrepancy for one dimension/checkpoint; None when unknown."""
    if U is None or V is None:
        return None
    if '<message>' in U or '<message>' in V:          # message unrecoverable
        return None
    fam = set(families) if families is not None else None
    excl = set(exclude)
    n = k = silent = contra = 0
    slots = []
    for s in sorted(set(U) | set(V)):
        f = family(s)
        if (fam is not None and f not in fam) or f in excl:
            continue
        r = unit_relation(U.get(s), V.get(s))
        if r == 'na':
            continue
        if r == 'silent':
            silent += 1
            continue
        n += 1
        if r == 'differ':
            k += 1
            slots.append(s)
            u, v = U.get(s) or {'s': 'ns'}, V.get(s) or {'s': 'ns'}
            if u['s'] == 'obs' and v['s'] == 'obs':
                contra += 1
    if n == 0 and silent == 0:
        return None
    return {'n': n, 'k': k, 'contra': contra, 'silent': silent, 'slots': slots}


STATISTICS = ('count', 'bounded', 'contra')


def stat_of(p: Optional[dict], statistic: str) -> Optional[float]:
    if p is None:
        return None
    if statistic == 'count':
        return float(p['k'])
    if statistic == 'contra':
        return float(p['contra'])
    if statistic == 'bounded':
        return p['k'] / p['n'] if p['n'] else 0.0
    raise ValueError(statistic)


def _interval(v: Optional[float]) -> Tuple[float, float]:
    return (0.0, INF) if v is None else (v, v)


def coherent(table: Dict[str, Dict[str, Optional[float]]], level: str) -> dict:
    """Combine pairwise values ``table[checkpoint][ref_id]`` into an interval
    statistic with witnesses.

    Returns {'lo','hi','witness','n_cells','n_known_cells','silent_only'}.
    """
    cps = sorted(table)
    refs = sorted({r for c in cps for r in table[c]})
    if not cps or not refs:
        return {'lo': 0.0, 'hi': INF, 'witness': None, 'n_cells': len(cps), 'n_known_cells': 0}
    if level == 'checkpoint':
        lo_all, hi_all, wit = [], [], {}
        known = 0
        for c in cps:
            vals = {r: _interval(table[c].get(r)) for r in refs}
            lo_c = min(v[0] for v in vals.values())
            hi_c = min(v[1] for v in vals.values())
            known += hi_c < INF and lo_c == hi_c
            best = sorted(r for r, v in vals.items() if v[1] == hi_c) if hi_c < INF else []
            wit[c] = best
            lo_all.append(lo_c)
            hi_all.append(hi_c)
        return {'lo': max(lo_all), 'hi': max(hi_all), 'witness': wit,
                'n_cells': len(cps), 'n_known_cells': known}
    if level == 'dimension':
        per_ref = {}
        for r in refs:
            lo = max(_interval(table[c].get(r))[0] for c in cps)
            hi = max(_interval(table[c].get(r))[1] for c in cps)
            per_ref[r] = (lo, hi)
        lo = min(v[0] for v in per_ref.values())
        hi = min(v[1] for v in per_ref.values())
        wit = sorted(r for r, v in per_ref.items() if v[1] == hi) if hi < INF else []
        known = sum(1 for c in cps if any(table[c].get(r) is not None for r in refs))
        return {'lo': lo, 'hi': hi, 'witness': wit, 'per_ref': per_ref,
                'n_cells': len(cps), 'n_known_cells': known}
    raise ValueError(level)


def per_reference(table: Dict[str, Dict[str, Optional[float]]]) -> Dict[str, Tuple[float, float]]:
    """Dimension-coherent interval per single reference (max over checkpoints)."""
    cps = sorted(table)
    refs = sorted({r for c in cps for r in table[c]})
    return {r: (max(_interval(table[c].get(r))[0] for c in cps),
                max(_interval(table[c].get(r))[1] for c in cps)) for r in refs}


# ------------------------------------------------------------- legacy (C, D)
def legacy_canon(u: Optional[dict]):
    """New units -> the original investigation's (comparable, value) encoding."""
    if u is None:
        return None
    if u['s'] == 'na':
        return (False, None)
    if u['s'] == 'ns':
        return (True, ('ABSENT',))
    t, v = u['v'][0], u['v'][1]
    if t == 'N':
        return (True, ('NUM', float(v)))
    if t == 'S':
        return (True, ('CAT', '|'.join(sorted(str(x) for x in v))))
    return (True, ('CAT', str(v).strip().lower()))


def legacy_same(a, b):
    if a[0] == 'NUM' and b[0] == 'NUM':
        x, y = a[1], b[1]
        den = max(abs(x), abs(y))
        return True if den == 0 else abs(x - y) / den <= 0.005
    return a == b


def legacy_member_counts(maps: List[dict]) -> Tuple[List[int], List[int], List[int]]:
    """Verbatim semantics of ``count_scores.member_counts`` (original
    investigation): consensus against the FIRST other member's value, 0.5%
    relative tolerance, presence semantics for 'act'/'file' keys."""
    n = len(maps)
    keys = set()
    for mp in maps:
        keys |= set(mp)
    viol, novel, omit = [0] * n, [0] * n, [0] * n
    for k in keys:
        for i in range(n):
            others = [maps[j].get(k) for j in range(n) if j != i]
            mine = maps[i].get(k)
            if k[0] in ('act', 'file'):
                mine = mine or (True, ('CAT', 'absent'))
                others = [o or (True, ('CAT', 'absent')) for o in others]
            if mine is None or not mine[0]:
                if all(o is not None and o[0] and o[1][0] != 'ABSENT' for o in others):
                    omit[i] += 1
                continue
            if any(o is None or not o[0] for o in others):
                if all(o is None or not o[0] for o in others) and mine[1][0] != 'ABSENT':
                    novel[i] += 1
                continue
            vals = [o[1] for o in others]
            if all(legacy_same(vals[0], v) for v in vals[1:]) and not legacy_same(mine[1], vals[0]):
                viol[i] += 1
    return viol, novel, omit


def to_legacy_map(units: Optional[dict], dim: str, families=None, exclude=()) -> Optional[dict]:
    """Convert one checkpoint/dimension unit map to the legacy key space."""
    if units is None:
        return None
    if '<message>' in units:
        return {}
    fam = set(families) if families is not None else None
    out = {}
    for s, u in units.items():
        f = family(s)
        if (fam is not None and f not in fam) or f in set(exclude):
            continue
        if dim == 'actions':
            if u['s'] == 'obs':
                out[('act', s)] = (True, ('CAT', 'present'))
        else:
            out[('u', s)] = legacy_canon(u)
    return out

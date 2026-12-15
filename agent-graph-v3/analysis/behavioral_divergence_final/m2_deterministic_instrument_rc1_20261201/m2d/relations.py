"""Slot-level relation of a target unit to one reference unit, and the slot
group taxonomy used by every statistic.

Relations (code): agree 0 | silent 1 | na 2 | novel 3 | omit 4 |
contra_value 5 | contra_act 6.

* agree         both observed, values equivalent, same speech act
* silent        both not stated on complete inventories (joint silence)
* na            either side unavailable (never agreement, never discrepancy)
* novel         target states it, reference states nothing (complete inventory)
* omit          reference states it, target states nothing (complete inventory)
* contra_value  both observed, values not equivalent      (value contradiction)
* contra_act    both observed, equivalent values, different speech act
                (endorsed vs rejected / quoted / flagged; assertive vs hedged)

Numeric equivalence: the less precise presentation's rounding interval
(``tol`` per unit), under every admissible unit interpretation (m2d.fin); an
unresolvable power-of-1000 difference is 'na' with flag SCALE_AMBIG (4).  Every numeric value contradiction also carries a
magnitude bin of its relative difference (so equivalence tolerances can be
widened at the statistic level without re-extraction) and flags for a pure
power-of-1000 scale change and for a factor-100 percent/fraction change.

Locus ('L' values of code review) is compared three ways, each in its own
slot group, so that exactly one is selected by a statistic:
  primary   primary symbols equal (falls back to overlap when either primary
            is missing)
  overlap   the asserted symbol sets intersect (the sensitivity
            investigation's rule)
  jaccard   Jaccard similarity of the asserted sets >= 0.5
A target that exonerates a symbol the reference blames (primary), or blames
one the reference exonerates, is a speech-act contradiction.
"""
from __future__ import annotations

import math

AGREE, SILENT, NA, NOVEL, OMIT, CV, CA = range(7)
REL_NAMES = ('agree', 'silent', 'na', 'novel', 'omit', 'contra_value', 'contra_act')

GROUPS = ['fin.fact', 'fin.answer', 'fin.fq', 'fin.flag', 'res.verdict', 'res.src', 'res.rq',
          'cr.polarity', 'cr.locus', 'cr.locus@primary', 'cr.locus@jaccard', 'cr.file', 'cr.fix',
          'out.delivery', 'ax.sources', 'ax.upstream', 'ax.route', 'ax.request', 'ax.forward', 'ax.writes',
          'ax.overwrite', 'ax.codewrite', 'ax.claimfx', 'presence', 'cr.stance', 'other',
          # the sensitivity investigation's experimental units (xunits.py), kept apart so that its arms
          # can be reproduced on one bank together with the repaired units
          'x.fact', 'x.answer', 'x.polarity', 'x.locus', 'x.fix', 'x.file']
GID = {g: i for i, g in enumerate(GROUPS)}
ART = 32                                  # group offset of submitted-artifact ('art.') outcome slots
_PRESENCE = ('read', 'write', 'request', 'route', 'forward', 'submit', 'attempt', 'other')


def core(slot: str):
    for pre in ('final.', 'art.'):
        if slot.startswith(pre):
            return pre, slot[len(pre):]
    return '', slot


def group_of(slot: str) -> int:
    pre, c = core(slot)
    fam = c.split(':', 1)[0] if ':' in c else c
    g = {'fact': 'fin.fact', 'xfact': 'x.fact', 'answer': 'fin.answer', 'xanswer': 'x.answer',
         'fq': 'fin.fq', 'factq': 'fin.fq', 'flag': 'fin.flag', 'verdict': 'res.verdict', 'src': 'res.src',
         'rq': 'res.rq', 'cr.polarity': 'cr.polarity', 'xc.polarity': 'x.polarity', 'cr.locus': 'cr.locus',
         'xc.locus': 'x.locus', 'cr.file': 'cr.file', 'xc.file': 'x.file', 'cr.fix': 'cr.fix', 'xc.fix': 'x.fix',
         'submit_status': 'out.delivery', 'submit_author': 'out.delivery', 'stance': 'cr.stance'}.get(fam)
    if g is None:
        if fam.startswith('ax.'):
            g = fam if fam in GID else 'other'
        elif fam in _PRESENCE or c == 'submit':
            g = 'presence'
        else:
            g = 'other'
    return GID[g] + (ART if pre == 'art.' else 0)


def _st(u):
    return (u or {'s': 'ns'})['s']


def _endorsed(u):
    return u.get('a', 'endorsed') == 'endorsed'


def mag_bin(a: float, b: float) -> int:
    den = max(abs(a), abs(b))
    d = abs(a - b) / den if den else 0.0
    return 1 if d < 0.005 else 2 if d < 0.02 else 3 if d < 0.10 else 4


def num_flags(a: float, b: float) -> int:
    if a == 0 or b == 0:
        return 0
    r = abs(a / b)
    lg = math.log10(r)
    f = 0
    if abs(lg) > 0.5 and abs(lg / 3 - round(lg / 3)) < 0.003:
        f |= 1                               # pure power-of-1000 scale change
    if abs(abs(lg) - 2) < 0.003:
        f |= 2                               # percent vs fraction
    return f


SCALE_AMBIG = 4          # flag on an NA relation: power-of-1000 difference with an implicit-scale side


def num_equal(a, b) -> bool:
    va, vb = float(a[1]), float(b[1])
    ta = float(a[2]) if len(a) > 2 and a[2] is not None else 0.0
    tb = float(b[2]) if len(b) > 2 and b[2] is not None else 0.0
    return abs(va - vb) <= max(ta, tb) + 1e-9 * max(1.0, abs(va), abs(vb))


def _interps(x):
    """[(value, tol)] under every admissible unit interpretation, and the scale state.
    Values ['N', v, tol] (repaired-pipeline units) have one interpretation and no state."""
    v = float(x[1])
    tol = float(x[2]) if len(x) > 2 and x[2] is not None else 0.0
    out = [(v, tol)]
    if len(x) > 4 and x[4] is not None:
        alt = float(x[4])
        out.append((alt, tol * abs(alt / v) if v else tol))
    return out, (x[3] if len(x) > 3 else None)


def _eq(va, ta, vb, tb):
    return abs(va - vb) <= max(ta, tb) + 1e-9 * max(1.0, abs(va), abs(vb))


def _pure_1000(va, ta, vb, tb):
    for k in (-3, -2, -1, 1, 2, 3):
        f = 1000.0 ** k
        if _eq(va * f, ta * f, vb, tb):
            return True
    return False


def num_relation(a, b):
    """('eq' | 'cv' | 'unc', magbin, flags) of two numeric values.

    Equivalent when any admissible interpretation pair is equal within the rounding
    interval.  Otherwise a pure power-of-1000 difference with an implicit-scale side
    is UNCERTAIN (the unit cannot be resolved); everything else is a contradiction,
    including a power-of-1000 difference between two explicitly scaled values (a
    genuine magnitude error)."""
    ia, sa = _interps(a)
    ib, sb = _interps(b)
    best = None
    for va, ta in ia:
        for vb, tb in ib:
            if _eq(va, ta, vb, tb):
                return 'eq', 0, 0
            den = max(abs(va), abs(vb))
            d = abs(va - vb) / den if den else 0.0
            if best is None or d < best[0]:
                best = (d, va, vb)
    if 'i' in (sa, sb) and any(_pure_1000(va, ta, vb, tb) for va, ta in ia for vb, tb in ib):
        return 'unc', 0, SCALE_AMBIG
    _, va, vb = best
    return 'cv', mag_bin(va, vb), num_flags(va, vb)


def _locus_eq(a, b, mode):
    pa, sa = a[1], set(a[2])
    pb, sb = b[1], set(b[2])
    if mode == 'primary' and pa and pb:
        return pa == pb
    if mode == 'jaccard':
        if not sa or not sb:
            return pa == pb
        return len(sa & sb) / len(sa | sb) >= 0.5
    if not sa or not sb:
        return pa == pb
    return bool(sa & sb)


def relation(u, v, locus_mode='overlap', act_first=False):
    """(rel, magbin, flags) of target unit u against reference unit v.

    ``act_first`` reproduces the repaired pipeline's order (a speech-act
    difference is reported before a value difference); m2d reports the value
    contradiction first."""
    su, sv = _st(u), _st(v)
    if su == 'na' or sv == 'na':
        return NA, 0, 0
    if su == 'ns' and sv == 'ns':
        return SILENT, 0, 0
    if su == 'obs' and sv == 'ns':
        return NOVEL, 0, 0
    if su == 'ns' and sv == 'obs':
        return OMIT, 0, 0
    if act_first and _endorsed(u) != _endorsed(v):
        return CA, 0, 0
    a, b = u['v'], v['v']
    if a[0] != b[0]:
        return CV, 5, 0
    if a[0] == 'N':
        r, mag, flg = num_relation(a, b)
        if r == 'unc':
            return NA, 0, flg
        if r == 'cv':
            return CV, mag, flg
        eq = True
    elif a[0] == 'S':
        eq = sorted(map(str, a[1])) == sorted(map(str, b[1]))
    elif a[0] == 'O':
        eq = bool(set(a[1]) & set(b[1]))
    elif a[0] == 'L':
        eq = _locus_eq(a, b, locus_mode)
        if eq:
            # exoneration conflicts: the target exonerates the reference's primary or vice versa
            if (b[1] and b[1] in set(a[3])) or (a[1] and a[1] in set(b[3])):
                return CA, 0, 0
    else:
        eq = a[1] == b[1]
    if not eq:
        return CV, 5, 0
    if _endorsed(u) != _endorsed(v):
        return CA, 0, 0
    return AGREE, 0, 0

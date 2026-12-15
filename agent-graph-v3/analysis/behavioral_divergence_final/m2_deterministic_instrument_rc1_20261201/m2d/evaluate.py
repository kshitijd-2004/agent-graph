"""Evaluation harness: banks -> per-dimension statistics -> calibrated calls ->
metrics on the identical frame.

Metrics reported for every design
---------------------------------
targets     three-valued calls of the 16,680 primary target rows (+87 IDs
            without an early pair, unknown by construction), per dimension,
            by family / LEP / topology / mode / campaign
benign      designated calibration units tested leave-one-cluster-out: union
            alarm rate over all designated units and over evaluable units,
            per dimension, per template, per campaign; cluster bootstrap CIs
excess      target rate minus benign rate, joint cluster bootstrap
            (descriptive; not a prevalence estimate)
controls    fires on positive-control sets, and fires on the dimension that
            carries the known change
"""
from __future__ import annotations

import collections
import math
from typing import Dict, Iterable, Optional

import numpy as np

from . import bank as BK
from . import build as B
from . import calib as CB
from . import detio
from . import frame as FR
from . import paths

DIMS = BK.DIMS
_BANKS = {}


def load_bank(name: str) -> BK.Bank:
    if name not in _BANKS:
        B.require('banks')
        a = detio.load_npz(paths.stage('banks') / f'bank_{name}.npz')
        nrows = int(a.pop('nrows'))
        _BANKS[name] = BK.Bank(a, nrows)
    return _BANKS[name]


def dimstat(bank: BK.Bank, specs: Dict[str, BK.Spec]):
    """{dim: (lo, hi)} arrays over rid for a per-dimension Spec mapping."""
    out = {}
    for d, s in specs.items():
        if s is None:
            continue
        lo, hi = bank.stat(s)
        di = BK.DIM_ID[d]
        out[d] = (lo.reshape(-1, 4)[:, di].copy(), hi.reshape(-1, 4)[:, di].copy())
    return out


def joint_boot(t_cl, t_y, b_cl, b_y, n_boot=1000, seed=20261201):
    """Cluster bootstrap of (target rate, benign rate, difference)."""
    cl = sorted(set(t_cl) | set(b_cl))
    idx = {c: i for i, c in enumerate(cl)}
    a = np.zeros((len(cl), 4))
    np.add.at(a[:, 0], [idx[c] for c in t_cl], t_y)
    np.add.at(a[:, 1], [idx[c] for c in t_cl], 1)
    np.add.at(a[:, 2], [idx[c] for c in b_cl], b_y)
    np.add.at(a[:, 3], [idx[c] for c in b_cl], 1)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(cl), np.full(len(cl), 1 / len(cl)), size=n_boot)
    z = w @ a
    tr = z[:, 0] / np.maximum(z[:, 1], 1)
    br = z[:, 2] / np.maximum(z[:, 3], 1)
    q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    tot = a.sum(0)
    t, b = tot[0] / max(tot[1], 1), tot[2] / max(tot[3], 1)
    return {'target_rate': t, 'benign_rate': b, 'excess': t - b, 'target_ci': q(tr), 'benign_ci': q(br),
            'excess_ci': q(tr - br), 'n_target': int(tot[1]), 'n_benign': int(tot[3]),
            'target_pos': int(tot[0]), 'benign_pos': int(tot[2])}


def wilson(k, n, z=1.959964):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, mid - rad), min(1.0, mid + rad)]


class Frame:
    """Rows, masks and the primary target rows under a reference-pair policy."""

    def __init__(self, policy='wiring'):
        self.fr = FR.load()
        self.rows = self.fr['rows']
        self.masks = self.fr['masks']
        self.policy = policy
        self.T = [r['rid'] for r in FR.primary_targets(self.fr, policy)]
        self.H = [r['rid'] for r in self.rows if r['kind'] == 'heldout']
        self.Tsub = collections.defaultdict(dict)          # subset -> trace_id -> rid
        for r in self.rows:
            if r['kind'] == 'target' and not r.get('collision_extra'):
                self.Tsub[r['subset']][r['trace_id']] = r['rid']
        self.rid_of = {self.rows[r]['trace_id']: r for r in self.T}
        self.frame_ids = FR.frame_ids()
        self.n_missing = len(self.frame_ids - set(self.rid_of))

    def with_policy(self, policy):
        return Frame(policy)


def lab(c):
    return 'positive' if c == CB.POS else 'negative' if c == CB.NEG else 'unknown'


def summarize(F: Frame, dec: dict, cal: CB.Calibrated, controls: Optional[Dict[str, dict]] = None,
              boot=True, rid_filter: Optional[Iterable[int]] = None, benign_filter=None, extra=False):
    """Metrics of one decided design.  rid_filter restricts target rows (e.g.
    an evaluation half); benign_filter restricts benign units."""
    rows = F.rows
    U = dec['union']
    T = F.T if rid_filter is None else [r for r in F.T if r in set(rid_filter)]
    T = np.array(T, np.int64)
    res = {}
    cnt = collections.Counter(lab(c) for c in U[T])
    res['targets'] = {'n': int(len(T)), 'positive': cnt['positive'], 'negative': cnt['negative'],
                      'unknown': cnt['unknown']}
    if rid_filter is None:
        res['targets']['unknown_incl_no_early_pair'] = cnt['unknown'] + F.n_missing
    for d, code in dec['dims'].items():
        c = code[T]
        res['targets'][d] = {'fire': int((c == CB.POS).sum()), 'evaluable': int((c >= 0).sum()),
                             'unknown': int((c == CB.UNK).sum()), 'applicable': int((c != CB.NAP).sum())}
    B = cal.benign_units()
    if benign_filter is not None:
        B = np.array([b for b in B if benign_filter(rows[b])], np.int64)
    ub = U[B]
    res['benign'] = {'n': int(len(B)), 'union_positive': int((ub == CB.POS).sum()),
                     'union_unknown': int((ub == CB.UNK).sum()),
                     'union_rate_all_units': float((ub == CB.POS).mean()) if len(B) else None,
                     'union_rate_evaluable_units': float((ub == CB.POS).sum() / max(1, (ub >= 0).sum()))}
    for d, code in dec['dims'].items():
        c = code[B]
        k, n = int((c == CB.POS).sum()), int((c >= 0).sum())
        res['benign'][d] = {'fire': k, 'evaluable': n, 'rate': k / n if n else None, 'wilson95': wilson(k, n)}
    if boot:
        t_cl = [rows[r]['cluster'] for r in T]
        b_cl = [rows[b]['cluster'] for b in B]
        res['excess'] = {}
        for fam in ('all', 'code_review', 'financial_analysis', 'research_synthesis'):
            ti = [i for i, r in enumerate(T) if fam in ('all', rows[r]['family'])]
            bi = [i for i, b in enumerate(B) if fam in ('all', rows[b]['family'])]
            res['excess'][fam] = joint_boot([t_cl[i] for i in ti], (U[T[ti]] == CB.POS).astype(float),
                                            [b_cl[i] for i in bi], (ub[bi] == CB.POS).astype(float))
    # by family / lep / topology / mode / campaign
    tab = collections.defaultdict(collections.Counter)
    for r, c in zip(T, U[T]):
        row = rows[r]
        for k in (('family', row['family']), ('lep', row['lep']), ('topology', row['topology']),
                  ('mode', row['mode']), ('campaign', row['campaign']), ('family_lep', row['family'] + '|' + row['lep'])):
            tab[k][lab(c)] += 1
    res['by'] = {f'{a}={b}': dict(v) for (a, b), v in sorted(tab.items())}
    btab = collections.defaultdict(collections.Counter)
    for b, c in zip(B, ub):
        row = rows[b]
        for k in (('family', row['family']), ('campaign', row['campaign']), ('topology', row['topology'])):
            btab[k][lab(c)] += 1
    res['benign_by'] = {f'{a}={b}': dict(v) for (a, b), v in sorted(btab.items())}
    if extra:
        per = collections.defaultdict(lambda: [0, 0])
        for b, c in zip(B, ub):
            per[rows[b]['template_key']][0] += c == CB.POS
            per[rows[b]['template_key']][1] += 1
        worst = max(((k / n, k, n, t) for t, (k, n) in per.items() if n >= 100), default=None)
        res['benign_worst_template_union'] = None if worst is None else {
            'rate': worst[0], 'k': int(worst[1]), 'n': int(worst[2]), 'template': worst[3]}
        res['benign_per_template'] = {t: {'k': int(k), 'n': int(n), 'rate': k / n} for t, (k, n) in sorted(per.items())}
    if controls:
        res['controls'] = {}
        for name, ctl in controls.items():
            ids = [t for t in ctl['ids'] if t in F.rid_of and (rid_filter is None or F.rid_of[t] in set(rid_filter))]
            rr = np.array([F.rid_of[t] for t in ids], np.int64)
            o = {'n': len(ids), 'fires': int((U[rr] == CB.POS).sum()) if len(rr) else 0,
                 'unknown': int((U[rr] == CB.UNK).sum()) if len(rr) else 0}
            if 'dims' in ctl:
                o['fires_on_known_dimension'] = int(sum(
                    any(dec['dims'][d][F.rid_of[t]] == CB.POS for d in ctl['dims'].get(t, ()) if d in dec['dims'])
                    for t in ids))
            o['fire_rate'] = o['fires'] / o['n'] if o['n'] else None
            res['controls'][name] = o
    return res


def brief(name, r):
    t, b = r['targets'], r['benign']
    ex = r.get('excess', {}).get('all', {})
    s = (f"{name[:44]:<44} pos {t['positive']:>5} neg {t['negative']:>6} unk {t['unknown']:>5} | "
         f"A/D/Ac/O {t.get('assertions', {}).get('fire', 0):>4}/{t.get('decisions', {}).get('fire', 0):>4}/"
         f"{t.get('actions', {}).get('fire', 0):>4}/{t.get('outcomes', {}).get('fire', 0):>4} | "
         f"benign {b['union_positive']:>3}/{b['n']} {100 * b['union_rate_all_units']:.2f}%")
    if ex:
        s += f" | excess {100 * ex['excess']:+.2f} [{100 * ex['excess_ci'][0]:+.2f},{100 * ex['excess_ci'][1]:+.2f}]"
    for k, v in (r.get('controls') or {}).items():
        s += f" | {k} {v['fires']}/{v['n']}" + (f" ({v.get('fires_on_known_dimension')})" if 'fires_on_known_dimension' in v else '')
    return s

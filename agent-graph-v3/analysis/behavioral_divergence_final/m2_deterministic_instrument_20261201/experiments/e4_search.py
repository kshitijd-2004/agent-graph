"""Nested, cluster-disjoint configuration search (DEVELOPMENT half only).

Clusters are split by a salted hash into a development half D and an
evaluation half E.  Every choice below (statistic per dimension, reference and
checkpoint aggregation, tolerance, grounding order, action representation,
allocation weights) is made on D targets and D benign units only.  E is
touched only by e5_evaluate.py, after this script has written its selection.

Objective on D (joint calibration of the OR at budget B = 0.10, LOCO template
pools): mean, over the three payload-defined control sets (financial
adoption, code-review injected-note echo, research verdict adoption), of the
share detected ON THE DIMENSION CARRYING THE KNOWN CHANGE.  Secondary: D
target-minus-benign excess.  Constraint: D benign union rate <= B.
Lexicon-sharing controls (code_denial_lex) and the thin action / flag
controls are reported, never optimized.

Output: out/search.json (every evaluated configuration, D metrics only)
"""
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2d import bank as BK  # noqa: E402
from m2d import calib as CB  # noqa: E402
from m2d import design as DS  # noqa: E402
from m2d import evaluate as EV  # noqa: E402
from m2d import paths  # noqa: E402

SALT = 'm2d-split-20261201'
OBJ_SETS = ('fin_adoption', 'code_ipi_echo', 'res_ipi_verdict')
B0 = 0.10


def half(cluster):
    return CB.digest(SALT + '|' + cluster) % 2          # 0 = development D, 1 = evaluation E


def load_controls():
    ctl = json.load(open(paths.OUT / 'controls.json'))
    out = {}
    for k, v in ctl.items():
        dims = v.get('dims_m2d') if k == 'fin_adoption' else v.get('dims')
        out[k] = {'ids': v['ids'], 'dims': dims or {}}
    return out


class Ctx:
    def __init__(self, bank='m2d'):
        self.F = EV.Frame()
        self.bank = EV.load_bank(bank)
        self.controls = load_controls()
        rows = self.F.rows
        self.D = [r for r in self.F.T if half(rows[r]['cluster']) == 0]
        self.E = [r for r in self.F.T if half(rows[r]['cluster']) == 1]
        self.bD = lambda r: half(r['cluster']) == 0
        self.bE = lambda r: half(r['cluster']) == 1

    def run(self, cfg, cal_cfg, part='D', boot=False, extra=False):
        cal, dec = DS.decide(self.bank, self.F.rows, cfg, cal_cfg)
        rf = self.D if part == 'D' else self.E if part == 'E' else None
        bf = self.bD if part == 'D' else self.bE if part == 'E' else None
        r = EV.summarize(self.F, dec, cal, controls=self.controls, boot=boot, rid_filter=rf, benign_filter=bf,
                         extra=extra)
        return r, cal, dec


def objective(r, B=B0):
    c = r['controls']
    rates = [c[k]['fires_on_known_dimension'] / c[k]['n'] for k in OBJ_SETS if c[k]['n']]
    obj = sum(rates) / len(rates)
    t, b = r['targets'], r['benign']
    exc = t['positive'] / max(1, t['n']) - b['union_rate_all_units']
    ok = b['union_rate_all_units'] <= B + 1e-12
    return {'objective': obj, 'excess': exc, 'feasible': ok, 'benign': b['union_rate_all_units'],
            'per_set': {k: [c[k]['fires_on_known_dimension'], c[k]['n']] for k in c}}


OPTIONS = {
    'typed': ['all', 'nosrc', 'nopres', 'content'],
    'locus': ['overlap', 'primary', 'jaccard'],
    'rels': ['contra', 'lex', 'count'],
    'ground': ['none', 'absent', 'tiered'],
    'res': ['none', 'sum'],
    'agg': ['refmax_min', 'cpfirst_min', 'joint', 'refmax_sum', 'refmax_max'],
    'min_mag': [1, 2, 3],
    'actions': ['presence', 'typed_contra', 'typed_count', 'typed_lex'],
}


def main():
    ctx = Ctx()
    log = []
    cal_cfg = {'mode': 'joint', 'B': B0, 'w': {d: 1.0 for d in BK.DIMS}, 'pool': 'template'}
    best = dict(DS.BASE)
    seen = {}

    def ev(cfg, cc=cal_cfg, tag=''):
        key = json.dumps([cfg, cc], sort_keys=True)
        if key in seen:
            return seen[key]
        t0 = time.time()
        r, _, _ = ctx.run(cfg, cc, 'D')
        o = objective(r, cc.get('B', B0))
        o.update({'cfg': dict(cfg), 'cal': cc, 'tag': tag, 'targets_D': r['targets'], 'benign_D': r['benign'],
                  'seconds': round(time.time() - t0, 2)})
        log.append(o)
        seen[key] = o
        print(f"{tag:<10} obj {o['objective']:.4f} exc {100 * o['excess']:+.2f} benign {100 * o['benign']:.2f}% "
              f"{'' if o['feasible'] else 'INFEASIBLE '}{json.dumps(cfg, sort_keys=True)} "
              f"{ {k: v[0] for k, v in o['per_set'].items()} }", flush=True)
        return o

    def score(o):
        return (o['feasible'], round(o['objective'], 4), o['excess'])
    cur = ev(best, tag='base')
    for rnd in range(2):
        changed = False
        for fac, opts in OPTIONS.items():
            for v in opts:
                if v == best[fac]:
                    continue
                cand = dict(best, **{fac: v})
                o = ev(cand, tag=f'r{rnd}:{fac}')
                if score(o) > score(cur):
                    best, cur, changed = cand, o, True
        if not changed:
            break
    # allocation weights (relative; every dimension keeps a positive allocation)
    wbest, wcur = {d: 1.0 for d in BK.DIMS}, cur
    for w in itertools.product((0.5, 1.0, 2.0), repeat=4):
        wd = dict(zip(BK.DIMS, w))
        cc = dict(cal_cfg, w=wd)
        o = ev(best, cc, tag='weights')
        if score(o) > score(wcur):
            wbest, wcur = wd, o
    sel = {'cfg': best, 'cal': dict(cal_cfg, w=wbest), 'D_metrics': wcur, 'salt': SALT,
           'objective_sets': OBJ_SETS, 'budget': B0}
    paths.jdump({'selected': sel, 'evaluated': log, 'options': OPTIONS}, 'search.json')
    print('SELECTED', json.dumps(sel['cfg']), json.dumps(sel['cal']))


if __name__ == '__main__':
    main()

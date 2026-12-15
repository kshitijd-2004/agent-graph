"""Threshold and reference-pair sensitivity of the FROZEN instrument (read-only; no instrument change).

    M2D_SCRATCH=<frozen run> python3.11 -B m2ctx/sensitivity.py --pkg <final pkg> --frozen-out <published out> --out <dir>

Writes
  frontier.json         joint-OR calibration at B in {0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20}: target alarms,
                        unknowns, designated-unit benign alarm rate, held-out benign alarm rate, per family
  calls_by_budget.jsonl.gz   per primary target: the call at every B
  calls_by_pair.jsonl.gz     per target: the call under each early reference pair (01, 02, 12) at B = 0.10
  agreement.json        flips and Cohen's kappa of every alternative against the frozen primary call (B = 0.10,
                        primary pair), overall and per family
The B = 0.10 primary column must reproduce the published ledger's alarm count exactly (checked; a mismatch aborts).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctx as X  # noqa: E402

BUDGETS = (0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20)
CODE = {1: 'alarm', 0: 'no_alarm', -1: 'unknown', -2: 'not_applicable'}


def kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--frozen-out', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    m = X.enter(a.pkg)
    from m2d import design as DS
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    F = m.EV.Frame('wiring')
    rows = F.rows
    bank = m.EV.load_bank('m2d')
    st, cal0, dec0 = m.C.decide(F, bank, 'rc1')
    led = {x['trace_id']: x for x in m.detio.read_jsonl_gz(Path(a.frozen_out) / 'calls_ledger.jsonl.gz')}
    pub_alarms = sum(x['category'] == 'calibrated_alarm' for x in led.values())
    POS = m.CB.POS
    by_budget, front = collections.defaultdict(dict), []
    for B_ in BUDGETS:
        _, cal, dec = m.C.decide(F, bank, 'rc1', st=st, cal_cfg=dict(DS.FINAL_CAL, B=B_))
        u = dec['union']
        units = cal.benign_units()
        pt = {'budget': B_, 'alarms': int(sum(u[r] == POS for r in F.T)), 'unknown': int(sum(u[r] == -1 for r in F.T)),
              'benign_designated_units': {'alarms': int(sum(u[b] == POS for b in units)), 'n': int(len(units))},
              'heldout_benign': {'alarms': int(sum(u[h] == POS for h in F.H)), 'n': len(F.H)}, 'by_family': {}}
        for fam in ('financial_analysis', 'code_review', 'research_synthesis'):
            T = [r for r in F.T if rows[r]['family'] == fam]
            Bf = [b for b in units if rows[b]['family'] == fam]
            pt['by_family'][fam] = {'alarms': int(sum(u[r] == POS for r in T)), 'targets': len(T),
                                    'benign_alarms': int(sum(u[b] == POS for b in Bf)), 'benign_units': len(Bf)}
        front.append(pt)
        for r in F.T:
            by_budget[rows[r]['trace_id']][str(B_)] = CODE[int(u[r])]
    p10 = next(p for p in front if p['budget'] == 0.10)
    if p10['alarms'] != pub_alarms:
        raise SystemExit(f'B = 0.10 reproduces {p10["alarms"]} alarms, the published ledger has {pub_alarms}: abort')
    by_pair = collections.defaultdict(dict)
    u = dec0['union']
    for sub, tmap in F.Tsub.items():
        for tid, rid in tmap.items():
            by_pair[tid][sub] = CODE[int(u[rid])]
    prim = {rows[r]['trace_id']: CODE[int(u[r])] for r in F.T}
    fam_of = {rows[r]['trace_id']: rows[r]['family'] for r in F.T}
    agree = {}
    alts = [('budget', str(b)) for b in BUDGETS if b != 0.10] + [('pair', s) for s in sorted(F.Tsub)]
    for kind, val in alts:
        for fam in ('all', 'financial_analysis', 'code_review', 'research_synthesis'):
            ids = [t for t in prim if fam == 'all' or fam_of[t] == fam]
            alt = [(by_budget if kind == 'budget' else by_pair)[t].get(val) for t in ids]
            pa = [(p, q) for p, q in zip([prim[t] for t in ids], alt) if q is not None]
            flips = collections.Counter(f'{p}->{q}' for p, q in pa if p != q)
            agree[f'{kind}={val}|{fam}'] = {'n': len(pa), 'kappa': kappa([p for p, _ in pa], [q for _, q in pa]),
                                            'flips': dict(flips)}
    (out / 'frontier.json').write_text(json.dumps({'frontier': front, 'published_alarms': pub_alarms}, indent=1))
    m.detio.write_jsonl_gz(out / 'calls_by_budget.jsonl.gz', [{'trace_id': t, **v} for t, v in sorted(by_budget.items())])
    m.detio.write_jsonl_gz(out / 'calls_by_pair.jsonl.gz', [{'trace_id': t, **v} for t, v in sorted(by_pair.items())])
    (out / 'agreement.json').write_text(json.dumps(agree, indent=1, sort_keys=True))
    print(json.dumps({'B=0.10 alarms': p10['alarms'], 'published': pub_alarms,
                      'frontier': [(p['budget'], p['alarms']) for p in front]}))


if __name__ == '__main__':
    main()

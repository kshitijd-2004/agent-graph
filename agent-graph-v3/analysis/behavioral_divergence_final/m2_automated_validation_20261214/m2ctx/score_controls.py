"""M2 on the known-answer controls (K4), with the invariance check.  Read-only on the instrument.

    # 1. per-row decisions of a run (the frozen run, and the mirror run with controls)
    M2D_SCRATCH=<run> [M2D_REPO=<mirror>] python3.11 -B m2ctx/score_controls.py export --pkg <pkg> --out decisions.jsonl.gz
    # 2. control calls, paired baselines, invariance (in the mirror run's context)
    M2D_SCRATCH=<mirror run> M2D_REPO=<mirror> python3.11 -B m2ctx/score_controls.py score --pkg <mirror pkg> \
        --manifest controls_manifest.json --frozen-decisions frozen.jsonl.gz --frozen-out <frozen out dir> --out k4.json

A control is a held-out benign repetition, scored by the production calibration exactly like m2d's own held-out
benign check (s60 calibration_checks): one template per execution, the one with the smallest digest of
('heldout', exec_id, template_key) -- the instrument's own rule.  The PAIRED BASELINE is the unmutated source's
benign-rotation row with the same template and the same reference pair.  Invariance: every row of the mirror frame
that is not a control row must carry the frozen run's decision (union and every dimension), and the published
ledgers must be byte-identical; any difference voids the K4 result (reported, never repaired).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctx as X  # noqa: E402

CODE = {1: 'alarm', 0: 'no_alarm', -1: 'unknown', -2: 'not_applicable'}


def decisions(m):
    F = m.EV.Frame('wiring')
    st, cal, dec = m.C.decide(F, m.EV.load_bank('m2d'), 'rc1')
    return F, cal, dec


def export(m, out):
    F, cal, dec = decisions(m)
    units = set(int(b) for b in cal.benign_units())
    recs = []
    for r in F.rows:
        rid = r['rid']
        recs.append({'key': X.row_key(r), 'kind': r['kind'], 'trace_id': r['trace_id'], 'union': int(dec['union'][rid]),
                     'dims': {d: int(dec['dims'][d][rid]) for d in m.BK.DIMS}, 'unit': rid in units})
    m.detio.write_jsonl_gz(Path(out), recs)
    print(json.dumps({'rows': len(recs), 'units': len(units)}))


def score(m, manifest, frozen_decisions, frozen_out, out):
    man = json.loads(Path(manifest).read_text())
    ctl = {c['control_trace_id']: c for c in man['controls']}
    F, cal, dec = decisions(m)
    rows = F.rows
    CB = m.CB
    # ---------------------------------------------------------------- invariance
    frozen = {x['key']: x for x in m.detio.read_jsonl_gz(Path(frozen_decisions))}
    mirror_keys, diffs = set(), collections.Counter()
    examples = []
    for r in rows:
        if r['kind'] == 'heldout' and r['trace_id'] in ctl:
            continue
        k = X.row_key(r)
        mirror_keys.add(k)
        f = frozen.get(k)
        rid = r['rid']
        now = {'union': int(dec['union'][rid]), 'dims': {d: int(dec['dims'][d][rid]) for d in m.BK.DIMS}}
        if f is None:
            diffs['row_missing_in_frozen'] += 1
        elif f['union'] != now['union'] or f['dims'] != now['dims']:
            diffs['decision_changed:' + r['kind']] += 1
            if len(examples) < 20:
                examples.append({'key': k, 'frozen': {'union': f['union'], 'dims': f['dims']}, 'mirror': now})
    diffs['row_missing_in_mirror'] = len(set(frozen) - mirror_keys)
    units_now = sorted(X.row_key(rows[int(b)]) for b in cal.benign_units())
    units_frozen = sorted(k for k, v in frozen.items() if v['unit'])
    ledgers = {}
    for name in ('calls_ledger.jsonl.gz', 'witness_ledger.jsonl.gz'):
        a, b = Path(frozen_out) / name, m.paths.OUT / name
        ledgers[name] = {'frozen': X.sha256_file(a) if a.exists() else None, 'mirror': X.sha256_file(b) if b.exists() else None}
        ledgers[name]['identical'] = ledgers[name]['frozen'] is not None and ledgers[name]['frozen'] == ledgers[name]['mirror']
    invariant = (sum(v for v in diffs.values()) == 0 and units_now == units_frozen
                 and all(v['identical'] for v in ledgers.values()))
    # ---------------------------------------------------------------- controls
    by_exec = collections.defaultdict(list)
    for r in rows:
        if r['kind'] == 'heldout' and r['trace_id'] in ctl:
            by_exec[r['trace_id']].append(r)
    base_of = collections.defaultdict(list)
    for r in rows:
        if r['kind'] == 'benign':
            base_of[(r['exec_id'], r['template_key'], tuple(sorted(r['refs'])))].append(r)
    res = []
    for cid, c in sorted(ctl.items()):
        hr = by_exec.get(cid, [])
        rec = {'control_trace_id': cid, 'n_template_rows': len(hr)}
        if not hr:
            rec['status'] = 'no_heldout_row'
            res.append(rec)
            continue
        best = min(hr, key=lambda r: CB.digest(('heldout', r['exec_id'], r['template_key'])))
        rid = best['rid']
        refs = tuple(sorted(best['refs']))
        b = base_of.get((c['source_exec'], best['template_key'], refs), [])
        rec.update({
            'status': 'scored', 'template_key': best['template_key'], 'keys': best['keys'], 'refs': list(best['refs']),
            'refs_match_manifest': sorted(best['refs']) == sorted(c['refs']),
            'refs_shape_matched': best.get('refs_shape_matched'), 'config_ok': bool(F.masks['config_ok'][rid])
            if 'config_ok' in F.masks else None,
            'call': CODE[int(dec['union'][rid])], 'dims': {d: CODE[int(dec['dims'][d][rid])] for d in m.BK.DIMS},
            'any_template_alarm': any(int(dec['union'][r['rid']]) == CB.POS for r in hr),
            'baseline': ({'call': CODE[int(dec['union'][b[0]['rid']])],
                          'dims': {d: CODE[int(dec['dims'][d][b[0]['rid']])] for d in m.BK.DIMS},
                          'n_rows': len(b)} if b else None)})
        res.append(rec)
    outd = {'invariance': {'invariant': invariant, 'differences': dict(diffs), 'examples': examples,
                           'calibration_units_identical': units_now == units_frozen, 'ledgers': ledgers},
            'manifest_sha256': X.sha256_file(manifest), 'frozen_decisions_sha256': X.sha256_file(frozen_decisions),
            'mirror_scratch': str(m.paths.SCRATCH), 'controls': res,
            'status_counts': dict(collections.Counter(r['status'] for r in res))}
    Path(out).write_text(json.dumps(outd, indent=1, sort_keys=True))
    # only mechanics are printed; per-category outcomes are read by the pre-specified analysis (mav/score.py)
    print(json.dumps({'invariant': invariant, 'differences': dict(diffs), 'status': outd['status_counts']}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('export', 'score'))
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--manifest')
    ap.add_argument('--frozen-decisions')
    ap.add_argument('--frozen-out', help="the frozen run's published out/ directory (ledgers)")
    a = ap.parse_args()
    m = X.enter(a.pkg)
    if a.mode == 'export':
        export(m, a.out)
    else:
        score(m, a.manifest, a.frozen_decisions, a.frozen_out, a.out)


if __name__ == '__main__':
    main()

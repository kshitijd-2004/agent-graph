"""Export the control-source table from a frozen M2 run (read-only).

    M2D_SCRATCH=<frozen run> [M2D_REPO=<mirror root>] python3.11 -B m2ctx/sources.py --pkg <package> --out sources.json

For every benign fixture x topology group with a complete early triple (repetitions 0, 1, 2; no unresolved trace-id
collision), the table gives the three members, the PRIMARY PAIR that M2 uses for held-out repetitions of that group
(s20_frame: the first shape-matched pair among (0,1), (0,2), (1,2), else (0,1)), the member NOT in that pair (the
control SOURCE: its own benign-rotation row is scored against exactly that pair, which makes it the paired baseline of
every control built from it), the related-document cluster and its development / evaluation half (m2d's salted split),
and whether the source's benign-rotation row on that pair exists in the frame.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctx as X  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    m = X.enter(a.pkg)
    F = m.EV.Frame('wiring')
    rows = F.rows
    cluster_of = {r['fixture']: r['cluster'] for r in rows}
    ident = m.identity.build_identity()
    U = {}
    with gzip.open(m.paths.stage('units') / 'units.jsonl.gz', 'rt') as fh:
        for line in fh:
            g = json.loads(line)
            for eid, rec in g['records'].items():
                if rec['condition'] != 'benign' or rec['rep'] not in (0, 1, 2):
                    continue
                if rec['collision'] and not rec['last_wins']:
                    continue
                U[eid] = {'shape': json.dumps(rec.get('shape'), sort_keys=True), 'rep': rec['rep'],
                          'family': rec['family'], 'fixture': rec['fixture_id'], 'topology': rec['topology'],
                          'month': rec['meta']['month']}
    benign_rows = collections.defaultdict(list)
    for r in rows:
        if r['kind'] == 'benign':
            benign_rows[r['exec_id']].append(r)
    groups = collections.defaultdict(dict)
    for eid, u in U.items():
        groups[(u['fixture'], u['topology'])][u['rep']] = eid
    out = []
    for (fx, topo), trip in sorted(groups.items()):
        if not all(i in trip for i in (0, 1, 2)) or fx not in cluster_of:
            continue
        t = [trip[i] for i in (0, 1, 2)]
        pair, matched = (0, 1), False
        for i, j in ((0, 1), (0, 2), (1, 2)):
            if U[t[i]]['shape'] == U[t[j]]['shape']:
                pair, matched = (i, j), True
                break
        src_i = ({0, 1, 2} - set(pair)).pop()
        refs = [t[pair[0]], t[pair[1]]]
        src = t[src_i]
        base = [r for r in benign_rows.get(src, []) if sorted(r['refs']) == sorted(refs)]
        member = lambda e: {'exec_id': e, 'trace_id': ident[e]['trace_id'], 'path': ident[e]['path'], 'rep': U[e]['rep']}
        out.append({'fixture': fx, 'topology': topo, 'family': U[src]['family'], 'cluster': cluster_of[fx],
                    'half': int(m.C.half(cluster_of[fx])), 'members': [member(e) for e in t], 'primary_pair': list(pair),
                    'refs_shape_matched': matched, 'source': member(src), 'refs': [member(e) for e in refs],
                    'baseline_templates': sorted({r['template_key'] for r in base}),
                    'source_shape_matches_refs': U[src]['shape'] == U[refs[0]]['shape'],
                    'month': U[src]['month']})
    res = {'package': str(m.pkg), 'scratch': str(m.paths.SCRATCH), 'n_groups': len(out),
           'by_half': dict(collections.Counter(g['half'] for g in out)),
           'with_baseline_row': sum(bool(g['baseline_templates']) for g in out), 'groups': out}
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in res.items() if k != 'groups'}))


if __name__ == '__main__':
    main()

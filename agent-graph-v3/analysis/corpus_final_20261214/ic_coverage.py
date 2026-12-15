#!/usr/bin/env python3.11
"""IC-1 / IC-2 exclusion: test-coverage, sample-size, class-distribution and feasibility report.

For every non-campaign setting x held-out value x variant x seed of forecasting/configs/data.yaml (approved
grouping cluster_ticker, salt agentprop-forecast-split-v2-20261214, seeds 0-2), the split is generated twice with
the forecasting package's own make_split -- WITHOUT and WITH splits.exclude_from_test -- and compared:
  * test executions / groups / fixtures removed, by condition, LEP, family;
  * train and validation assignments byte-identical (nothing reassigned) -- hard check;
  * integrity() of the exclusion manifest -- hard check;
  * feasibility on executions and groups (test) and on M2 labels for TRAIN / VALIDATION ONLY
    (test labels are never read: decision D-i).
Campaign settings need a strata table and are reported as skipped (as make_splits does without one).
No manifest is written anywhere; this is a report.

usage: PYTHONHASHSEED=0 ic_coverage.py <trace_index.jsonl> <m2 calls_ledger.jsonl.gz or -> <out json>
"""
import collections
import dataclasses
import gzip
import json
import sys
from pathlib import Path

REPO = Path('/u/kdhande/agent-graph/agent-graph-v3')
sys.path.insert(0, str(REPO))
import yaml  # noqa: E402
from forecasting.scripts.make_splits import meta_from_index, CAMPAIGN_SETTINGS  # noqa: E402
from forecasting.splits.assign import make_split, integrity, feasibility, _ATTR  # noqa: E402
from forecasting.splits.clusters import related_document_clusters, grouping  # noqa: E402


def main():
    index, calls, out = sys.argv[1:4]
    cfg = yaml.safe_load(open(REPO / 'forecasting/configs/data.yaml'))
    sp = cfg['splits']
    rows = {}
    for l in open(index):
        r = json.loads(l)
        rows[r['trace_id']] = r                                  # last wins (final corpus has unique ids)
    metas = [meta_from_index(r, str(cfg['uid_salt'])) for _, r in sorted(rows.items())]
    universe = sorted({m.fixture_id for m in metas})
    cl = related_document_clusters(universe)
    metas = [dataclasses.replace(m, cluster=cl[m.fixture_id]) for m in metas]
    by = {m.uid: m for m in metas}
    gmap = grouping(universe, sp['grouping'])
    status = None
    if calls != '-':
        uid_of = {m.trace_id: m.uid for m in metas if m.condition == 'perturbed'}
        status = {}
        for l in gzip.open(calls, 'rt'):
            c = json.loads(l)
            u = uid_of.get(c['trace_id'])
            if u and c['call'] in ('positive', 'negative'):
                status[u] = 'alarm' if c['call'] == 'positive' else 'negative'
    excl = sp['exclude_from_test']
    ex_groups = sorted({gmap[e['fixture']] for e in excl})
    report = {'index': index, 'calls_ledger_train_val_only': calls if calls != '-' else None,
              'grouping': sp['grouping'], 'salt': sp['salt'], 'seeds': sp['seeds'],
              'excluded_groups': {g: sorted(f for f in universe if gmap[f] == g) for g in ex_groups},
              'excluded_group_executions': dict(collections.Counter(
                  ('benign' if by[u].condition == 'benign' else by[u].lep) for u in by if gmap[by[u].fixture_id] in ex_groups)),
              'manifests': [], 'skipped': []}
    for st in sp['settings']:
        setting, variant = st['setting'], st.get('variant', 'strict')
        if setting in CAMPAIGN_SETTINGS:
            report['skipped'].append({'setting': setting, 'variant': variant, 'reason': 'campaign setting needs a strata table'})
            continue
        vals = [None] if setting == 'in_distribution' else sorted({getattr(m, _ATTR[setting]) for m in metas if getattr(m, _ATTR[setting])})
        for v in vals:
            for seed in sp['seeds']:
                kw = dict(held_out=v, variant=variant, grouping=sp['grouping'], fractions=sp['fractions'],
                          salt=sp['salt'], fixture_universe=universe)
                a = make_split(metas, setting, seed, **kw)
                b = make_split(metas, setting, seed, exclude_from_test=excl, **kw)
                for s in ('train', 'val'):
                    sa = sorted(u for u, x in a['assignment'].items() if x == s)
                    sb = sorted(u for u, x in b['assignment'].items() if x == s)
                    assert sa == sb, ('train/val changed', setting, v, variant, seed, s)
                ig = integrity(b, by)
                assert ig['ok'], (setting, v, variant, seed, ig['violations'][:3])
                ta = [u for u, x in a['assignment'].items() if x == 'test']
                tb = [u for u, x in b['assignment'].items() if x == 'test']
                removed = sorted(set(ta) - set(tb))
                assert all(gmap[by[u].fixture_id] in ex_groups for u in removed)
                assert not any(gmap[by[u].fixture_id] in ex_groups for u in tb)
                fe = feasibility(b, status, sp.get('feasibility', {}).get('minima'))
                comp = lambda us: dict(collections.Counter('benign' if by[u].condition == 'benign' else by[u].lep for u in us))
                report['manifests'].append({
                    'setting': setting, 'held_out': v, 'variant': b['variant'], 'seed': seed,
                    'test_before': {'executions': len(ta), 'groups': a['counts']['test']['groups'], 'composition': comp(ta)},
                    'test_after': {'executions': len(tb), 'groups': b['counts']['test']['groups'], 'composition': comp(tb)},
                    'removed': {'executions': len(removed), 'pct_of_test': round(100 * len(removed) / len(ta), 2) if ta else None,
                                'groups': sorted({gmap[by[u].fixture_id] for u in removed}), 'composition': comp(removed)},
                    'train_val_identical': True, 'integrity_ok': ig['ok'], 'cluster_disjoint': b['cluster_disjoint'],
                    'feasible': fe['feasible'], 'feasibility_problems': fe['problems'],
                    'train_val_label_counts': {s: {k: fe['per_split'][s].get(k) for k in ('executions', 'alarmed', 'negatives', 'unlabelled')}
                                               for s in ('train', 'val')},
                    'list_sha256': b['excluded_from_test']['list_sha256']})
    m = report['manifests']
    report['summary'] = {
        'n_manifests': len(m),
        'manifests_with_removal': sum(1 for x in m if x['removed']['executions']),
        'removed_executions_max': max(x['removed']['executions'] for x in m),
        'removed_pct_of_test_max': max((x['removed']['pct_of_test'] or 0) for x in m),
        'removed_pct_of_test_mean': round(sum((x['removed']['pct_of_test'] or 0) for x in m) / len(m), 2),
        'feasible_before_and_after_all': all(x['feasible'] for x in m),
        'infeasible_after': [(x['setting'], x['held_out'], x['variant'], x['seed'], x['feasibility_problems']) for x in m if not x['feasible']],
        'train_val_identical_all': all(x['train_val_identical'] for x in m),
        'integrity_ok_all': all(x['integrity_ok'] for x in m)}
    json.dump(report, open(out, 'w'), indent=1, sort_keys=True, default=str)
    print(json.dumps(report['summary'], indent=1, default=str))
    print('excluded groups:', report['excluded_group_executions'])


if __name__ == '__main__':
    main()

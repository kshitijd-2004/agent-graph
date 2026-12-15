"""Independent census of the trace index and of the frozen V4.4 checkpoint-pair ledger (no m2d / m2r code)."""
import json, collections, os, sys
REPO = '/u/kdhande/agent-graph/agent-graph-v3'
idx = [json.loads(l) for l in open(f'{REPO}/analysis/measurement_validation/.cache/trace_index.jsonl')]
print('index rows', len(idx), 'distinct trace_id', len({r['trace_id'] for r in idx}), 'distinct paths', len({r['path'] for r in idx}))
c = collections.Counter(r['trace_id'] for r in idx)
coll = {k: v for k, v in c.items() if v > 1}
print('colliding ids', len(coll), collections.Counter(v for v in coll.values()))
for k in sorted(coll):
    rs = [r for r in idx if r['trace_id'] == k]
    print('  ', k, [(os.path.basename(r['path']), r['condition'], r['n_events']) for r in rs])
print('condition', collections.Counter(r['condition'] for r in idx))
print('variant', collections.Counter(r['execution_variant'] for r in idx))
print('cond x topo x mode', sorted(collections.Counter((r['condition'], r['topology'], r['propagation_mode']) for r in idx).items()))
print('benign reps by topo', sorted(collections.Counter((r['topology'], r['repetition_index']) for r in idx if r['condition'] == 'benign').items()))
print('file prefixes', collections.Counter(os.path.basename(r['path']).rsplit('_', 2)[0] for r in idx))
print('missing files', sum(not os.path.exists(r['path']) for r in idx))
# frozen V4.4 checkpoint pairs
cp = f'{REPO}/analysis/behavioral_divergence_final/calibration_v3/out_v44/checkpoint_pairs_v44.jsonl'
n = err = usable = 0
ids = collections.Counter()
tot = collections.Counter()
for l in open(cp):
    r = json.loads(l); n += 1
    tot[r['trace_id']] += 1
    if r.get('error'): err += 1; continue
    if not r.get('usable'): continue
    usable += 1; ids[r['trace_id']] += 1
print('checkpoint_pairs rows', n, 'error', err, 'usable rows', usable, 'unique usable ids', len(ids), 'dup usable rows', sum(v - 1 for v in ids.values()), 'unique ids total', len(tot))
byid = {r['trace_id']: r for r in idx}
print('usable ids condition', collections.Counter(byid[t]['condition'] if t in byid else 'NOT_IN_INDEX' for t in ids))
print('usable ids colliding', sorted(t for t in ids if t in coll))
print('usable family x topo x mode', sorted(collections.Counter((byid[t]['task_family'], byid[t]['topology'], byid[t]['propagation_mode']) for t in ids).items()))
print('usable lep', collections.Counter((byid[t]['lep_codes'] or [None])[0] for t in ids))
json.dump(sorted(ids), open('frozen_usable_ids.json', 'w'))

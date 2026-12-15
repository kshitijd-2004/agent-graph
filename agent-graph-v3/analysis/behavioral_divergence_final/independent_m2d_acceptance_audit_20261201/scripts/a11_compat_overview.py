import gzip, json, collections, os
A = [json.loads(l) for l in gzip.open('trace_audit.jsonl.gz', 'rt')]
sysx = json.load(open('trace_audit_systext.json'))
print('records', len(A))
def grp(a):
    c = 'benign' if a['condition'] == 'benign' else 'target'
    return (a['topology'][:5], c, a['propagation_mode'] if c == 'target' else ('rep0-2' if a['repetition_index'] <= 2 else 'rep3+'))
mon = lambda a: (a['t0'] or '')[:7]
# 1. dates
print('\n== month x group')
t = collections.Counter((grp(a), mon(a)) for a in A)
for k in sorted(t): print('  ', k, t[k])
print('\n== day histogram (benign cw / o2m targets)')
for name, f in (('cw benign', lambda a: a['topology'] == 'coordinator_workers' and a['condition'] == 'benign'),
                ('cw o2m target', lambda a: a['propagation_mode'] == 'one_to_many'),
                ('cw single target', lambda a: a['topology'] == 'coordinator_workers' and a['condition'] != 'benign' and a['propagation_mode'] == 'single_origin'),
                ('bv/rl benign', lambda a: a['topology'] != 'coordinator_workers' and a['condition'] == 'benign'),
                ('bv/rl target', lambda a: a['topology'] != 'coordinator_workers' and a['condition'] != 'benign')):
    d = collections.Counter((a['t0'] or '')[:10] for a in A if f(a))
    print('  ', name, sorted(d.items()))
# 2. workflow config variants
print('\n== workflow_config variants (excluding seed)')
def wkey(a):
    w = a['wc']
    return json.dumps({k: v for k, v in sorted(w.items()) if k != 'seed'}) if w else 'NO_CONFIG_RECORDED'
wv = collections.defaultdict(collections.Counter)
for a in A: wv[wkey(a)][(grp(a), mon(a))] += 1
for k, v in wv.items():
    print('  ', k[:330]); print('       ', sorted(v.items()))
print('seeds', collections.Counter(a['wc'].get('seed') for a in A if a['wc']))
print('adm variants', collections.Counter((tuple(a['adm']), mon(a)) for a in A))
# 3. system prompt heads by role/topology/stage-ordinal
print('\n== system prompt heads: id -> first 150 chars')
ids = {h: i for i, h in enumerate(sorted(sysx))}
for h, i in ids.items(): print(f'  P{i:02d} {sysx[h][:230]!r}')
print('\n== prompt usage by (topology, role, occurrence-of-role) x group x month')
use = collections.defaultdict(collections.Counter)
for a in A:
    occ = collections.Counter()
    for s in a['stages']:
        occ[s['role']] += 1
        use[(a['topology'][:5], s['role'], occ[s['role']])][(f"P{ids.get(s.get('sys'), -1):02d}", grp(a)[1:], mon(a))] += 1
for k in sorted(use):
    print('  ', k, sorted(use[k].items()))

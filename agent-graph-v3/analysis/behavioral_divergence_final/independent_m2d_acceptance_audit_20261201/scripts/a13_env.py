"""Environment equality across campaigns from the auditor's raw-trace audit, and an independent
reconstruction of the admissibility mask."""
import gzip, json, collections, pickle, os, sys
import numpy as np
A = [json.loads(l) for l in gzip.open('trace_audit.jsonl.gz', 'rt')]
mon = lambda a: (a['t0'] or '')[:7]
# 1. task prompt per fixture
t = collections.defaultdict(set)
for a in A: t[a['fixture_id']].add(a['task_sha'])
print('fixtures', len(t), 'with >1 task prompt hash', sum(len(v) > 1 for v in t.values()))
# 2. system_init descriptor per topology
print('system_init variants', collections.Counter((a['topology'][:5], a['system_init']) for a in A).most_common(8))
# 3. workspace listing per (fixture, topology, role, occurrence)
ws = collections.defaultdict(lambda: collections.defaultdict(set))
for a in A:
    occ = collections.Counter()
    for s in a['stages']:
        occ[s['role']] += 1
        if 'ws' in s: ws[(a['fixture_id'], a['topology'], s['role'])][s['ws']].add((mon(a), a['condition'] == 'benign'))
multi = {k: v for k, v in ws.items() if len(v) > 1}
print('(fixture, topology, role) workspace listings', len(ws), 'with >1 variant', len(multi))
c = collections.Counter()
for k, v in multi.items():
    c[(k[1][:5], k[2], tuple(sorted(tuple(sorted(x)) for x in v.values())))] += 1
for k, n in c.most_common(8): print('    ', n, str(k)[:300])
# 4. clean document contents per (fixture, path)
dc = collections.defaultdict(set)
for a in A:
    for p, h in a['reads'].items(): dc[(a['fixture_id'], p)].add(h)
print('(fixture, path) clean documents', len(dc), 'one content', sum(len(v) == 1 for v in dc.values()), 'several', sum(len(v) > 1 for v in dc.values()))
sev = [k for k, v in dc.items() if len(v) > 1]
print('   several-content examples', sev[:8])
# which paths are those: generated artifacts read before written? count by suffix
print('   by path', collections.Counter(k[1] for k in sev).most_common(8))
# 5. tools
print('tool sets by month', collections.Counter((mon(a), tuple(sorted(a['tools']))) for a in A).most_common(10))
print('tool-arg signature variants', collections.Counter((mon(a), a['targs']) for a in A).most_common(6))
# 6. termination / stage counts by group
print('termination', collections.Counter((a['md'].get('termination_reason'), mon(a)) for a in A))
print('first-turn message role patterns', collections.Counter((a['topology'][:5], mon(a), tuple(tuple(s.get('msg_roles') or [])[:4] for s in a['stages'][:2])) for a in A).most_common(12))
# 7. hidden keys in benign executions (should be none) and origin counts
print('benign with hidden keys', sum(1 for a in A if a['condition'] == 'benign' and a['hidden_keys']), 'benign with origins', sum(1 for a in A if a['condition'] == 'benign' and a['origins']))
print('target origin count distribution', collections.Counter((a['propagation_mode'], len(a['origins'])) for a in A if a['condition'] != 'benign').most_common(12))
print('finals per execution', collections.Counter(len(a['finals']) for a in A))
# ---------------- independent admissibility
S = sys.argv[1]
rows = pickle.load(open(S + '/frame.pkl', 'rb'))['rows']
EX = pickle.load(open('exec_audit.pkl', 'rb'))
SUB = ('model_name', 'temperature', 'sharing_policy', 'memory_mode', 'verification_mode', 'max_events', 'max_agent_turns',
       'timeout_seconds', 'allow_parallel_agents', 'allow_retries', 'topology')
def why(r):
    a = EX[r['exec_id']]; out = set()
    for x in r['refs']:
        b = EX[x]
        if not a['wc'] or not b['wc']: out.add('unverifiable_metadata')
        elif any(a['wc'].get(k) != b['wc'].get(k) for k in SUB): out.add('workflow_config')
        if a['system_init'] != b['system_init']: out.add('system_descriptor')
        if a['task_sha'] != b['task_sha']: out.add('task_prompt')
        fa = a['stages'][0]['role'] if a['stages'] else None
        fb = b['stages'][0]['role'] if b['stages'] else None
        if fa != fb: out.add('first_role')
        if any(a['reads'][p] != b['reads'][p] for p in set(a['reads']) & set(b['reads'])): out.add('document_content')
        if a['wc'] and b['wc'] and a['wc'].get('propagation_mode') != b['wc'].get('propagation_mode'): out.add('(propagation_mode differs)')
        sa = {(s['role'], i): s.get('sys') for i, s in enumerate(a['stages'])}
        sb = {(s['role'], i): s.get('sys') for i, s in enumerate(b['stages'])}
        if any(sa[k] != sb[k] for k in set(sa) & set(sb)): out.add('(role system prompt differs at same stage)')
    return out
mine_adm = np.zeros(len(rows), bool); mine_ver = np.zeros(len(rows), bool)
rc = collections.defaultdict(collections.Counter)
for r in rows:
    w = why(r)
    core = {x for x in w if not x.startswith('(')}
    mine_ver[r['rid']] = not core
    mine_adm[r['rid']] = not (core - {'unverifiable_metadata'})
    key = (r['kind'], r['topology'][:5], r.get('mode') or '', r['campaign'])
    rc[key]['n'] += 1
    for x in w: rc[key][x] += 1
z = np.load(S + '/admissibility.npz')
print('\nadmissibility: mine vs package  admissible equal', bool((mine_adm == z['admissible']).all()), int((mine_adm != z['admissible']).sum()),
      '| verified equal', bool((mine_ver == z['verified']).all()), int((mine_ver != z['verified']).sum()))
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
print('primary targets: inadmissible', sum(not mine_adm[r['rid']] for r in prim), 'unverifiable metadata (admitted)', sum(mine_adm[r['rid']] and not mine_ver[r['rid']] for r in prim))
for k in sorted(rc):
    print('  ', k, dict(rc[k]))
np.savez('admissibility_mine.npz', admissible=mine_adm, verified=mine_ver)

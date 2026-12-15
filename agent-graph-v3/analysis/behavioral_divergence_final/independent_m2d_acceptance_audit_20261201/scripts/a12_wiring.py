"""Delivery wiring: what each stage depends on / receives, target vs its primary references, and benign vs benign."""
import gzip, json, collections, pickle, os
S = os.environ.get('AUDIT_SCRATCH', '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/f654ec77-cd04-471b-82f8-7d686dfa6fa2/scratchpad') + '/pubstate'
A = {}
for l in gzip.open('trace_audit.jsonl.gz', 'rt'):
    a = json.loads(l)
    A[a['path']] = a
idx = [json.loads(l) for l in open('/u/kdhande/agent-graph/agent-graph-v3/analysis/measurement_validation/.cache/trace_index.jsonl')]
# exec_id -> path (same identity rule as the package: trace_id unless colliding)
cnt = collections.Counter(r['trace_id'] for r in idx)
E = {}
for r in idx:
    stem = os.path.basename(r['path']).replace('.json', '').replace('_trace', '')
    eid = f"{r['trace_id']}#{stem}" if cnt[r['trace_id']] > 1 else r['trace_id']
    E[eid] = A[r['path']]
fr = pickle.load(open(S + '/m2d_cache/frame.pkl', 'rb'))
rows = fr['rows']
def wiring(a):
    """tuple over stages of (role, sorted dep roles, sorted recv_from)"""
    return tuple((s['role'], tuple(sorted(s['dep_roles'])), tuple(sorted(s.get('recv_from') or []))) for s in a['stages'])
def sched(a): return tuple(s['role'] for s in a['stages'])
def recv_map(a):
    """(role, occurrence) -> recv_from tuple"""
    occ = collections.Counter(); out = {}
    for s in a['stages']:
        occ[s['role']] += 1
        out[(s['role'], occ[s['role']])] = (tuple(sorted(s['dep_roles'])), tuple(sorted(s.get('recv_from') or [])))
    return out
print('== distinct wiring signatures by (topology, condition/mode): top 4 each')
sig = collections.defaultdict(collections.Counter)
for a in A.values():
    c = 'benign' if a['condition'] == 'benign' else a['propagation_mode']
    sig[(a['topology'], c, (a['t0'] or '')[:7])][wiring(a)] += 1
for k in sorted(sig):
    tot = sum(sig[k].values())
    print(' ', k, 'n', tot, 'distinct', len(sig[k]))
    for w, n in sig[k].most_common(3):
        print('      ', n, ' > '.join(f"{r}<-{'+'.join(d) or '-'}[{'+'.join(v) or '-'}]" for r, d, v in w))
print('\n== primary target rows: scored-checkpoint roles whose received-handoff source matches BOTH references')
tab = collections.defaultdict(collections.Counter)
for r in rows:
    if r['kind'] != 'target' or not r.get('primary') or r.get('collision_extra'):
        continue
    t = E[r['exec_id']]; refs = [E[x] for x in r['refs']]
    tm = recv_map(t); rm = [recv_map(x) for x in refs]
    key = (r['topology'][:5], r['mode'], r['t_month'], r['campaign'])
    same_sched = all(sched(t) == sched(x) for x in refs)
    same_wire = all(wiring(t) == wiring(x) for x in refs)
    tab[key]['n'] += 1
    tab[key]['same_schedule'] += same_sched
    tab[key]['same_wiring_all_stages'] += same_wire
    # per scored checkpoint (handoff:<role>#k -> the stage of that role occurrence; final -> last stage of final role)
    ok_all = True; n_cp = 0
    for k in r['keys']:
        if k.startswith('handoff:'):
            role, occ = k[len('handoff:'):].split('#'); occ = int(occ)
        else:
            role = t['finals'][0][1] if t['finals'] else None
            occ = sum(1 for s in t['stages'] if s['role'] == role)
        tv = tm.get((role, occ))
        ok = tv is not None and all(x.get((role, occ)) == tv for x in rm)
        n_cp += 1; ok_all &= ok
        tab[key]['scored_cp'] += 1; tab[key]['scored_cp_same_input_wiring'] += ok
    tab[key]['rows_all_scored_cp_same_input_wiring'] += ok_all
for k in sorted(tab):
    v = tab[k]
    print(' ', k, f"n={v['n']} same_schedule={v['same_schedule']/v['n']:.3f} same_wiring_all_stages={v['same_wiring_all_stages']/v['n']:.3f} "
          f"rows_scored_cp_same_input_wiring={v['rows_all_scored_cp_same_input_wiring']/v['n']:.3f} cp_level={v['scored_cp_same_input_wiring']/max(1,v['scored_cp']):.3f}")
print('\n== designated-like benign rows (all benign frame rows): pseudo-target vs refs')
tabb = collections.defaultdict(collections.Counter)
for r in rows:
    if r['kind'] != 'benign': continue
    t = E[r['exec_id']]; refs = [E[x] for x in r['refs']]
    key = (r['topology'][:5], r['campaign'])
    tabb[key]['n'] += 1
    tabb[key]['same_schedule'] += all(sched(t) == sched(x) for x in refs)
    tabb[key]['same_wiring'] += all(wiring(t) == wiring(x) for x in refs)
for k in sorted(tabb):
    v = tabb[k]; print(' ', k, f"n={v['n']} same_schedule={v['same_schedule']/v['n']:.3f} same_wiring={v['same_wiring']/v['n']:.3f}")
pickle.dump(E, open('exec_audit.pkl', 'wb'))

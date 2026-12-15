"""(H) Held-out benign executions as null targets.  Benign repetitions >= 3 were never used as references or
calibration units.  Each is scored exactly like a perturbed target: against the primary early reference pair of
its fixture x topology (lowest-indexed shape-matched pair of reps 0-2), under every checkpoint template of its
family x topology whose keys exist in all three runs, with the published calibration units (LOCO by cluster)."""
import collections, gzip, json, math, os, pickle, sys
import aud, a20_stat as ST
cache, eng, m2r_cache = sys.argv[1], sys.argv[2], sys.argv[3]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
E = pickle.load(open(eng, 'rb'))
st, U = E['st'], E['units']
with gzip.open(f'{cache}/docs.jsonl.gz', 'rt') as fh:
    for line in fh:
        d = json.loads(line); ST.DOCS[d['sha']] = d['text']
templates = json.load(open(f'{m2r_cache}/templates.json'))
cluster_of = {r['fixture']: r['cluster'] for r in rows}
EX = pickle.load(open('exec_audit.pkl', 'rb'))
def wt(eid):
    a = EX[eid]
    if a['topology'] != 'coordinator_workers': return 'n/a'
    if a['stages'] and a['stages'][0]['role'] != 'coordinator': return 'workers_first'
    m = {}
    for s in a['stages'][:5]: m.setdefault(s['role'], tuple(sorted(s['dep_roles'])))
    return 'fanout' if m.get('specialist_b') == ('coordinator',) else 'chain' if m.get('specialist_b') == ('specialist_a',) else 'other'
new_rows, tables = [], {}
rid = 10 ** 6
with gzip.open(f'{cache}/units.jsonl.gz', 'rt') as fh:
    for line in fh:
        g = json.loads(line)
        recs = g['records']
        fx, topo = g['group'].split('__')
        ben = {r['rep']: eid for eid, r in recs.items() if r['condition'] == 'benign' and not (r['collision'] and not r['last_wins'])}
        if not all(i in ben for i in (0, 1, 2)) or fx not in cluster_of:
            continue
        held = [eid for eid, r in recs.items() if r['condition'] == 'benign' and r['rep'] >= 3]
        if not held:
            continue
        trip = [ben[i] for i in (0, 1, 2)]
        shape = lambda e: json.dumps(recs[e].get('shape'), sort_keys=True)
        pair, matched = (0, 1), False
        for a, b in ((0, 1), (0, 2), (1, 2)):
            if shape(trip[a]) == shape(trip[b]):
                pair, matched = (a, b), True
                break
        refs = [trip[pair[0]], trip[pair[1]]]
        fam = recs[trip[0]]['family']
        labels = {}
        p = f'{ST.SPECROOT}/{fx}/manifest.json'
        if os.path.isfile(p):
            for k, md in (json.load(open(p)).get('required_facts') or {}).items():
                if isinstance(md, dict) and md.get('label'): labels[k] = md['label']
        for eid in held:
            for tpl in templates.get(f'{fam}|{topo}', []):
                keys = tpl['keys']
                if not all(k in recs[m]['checkpoints'] for m in [eid] + refs for k in keys):
                    continue
                row = {'rid': rid, 'kind': 'heldout', 'exec_id': eid, 'trace_id': eid, 'fixture': fx, 'topology': topo, 'family': fam,
                       'cluster': cluster_of[fx], 'refs': refs, 'keys': keys, 'template': tpl['id'], 'template_key': tpl['id'],
                       'rotation': -1, 'refs_shape_matched': matched, 'campaign': 'same_month' if len({recs[x]['meta']['month'] for x in [eid] + refs}) == 1 else 'mixed_month',
                       'applicable': {d: (('final' in keys) if d == 'outcomes' else bool(keys)) for d in aud.DIMS},
                       'rep': recs[eid]['rep'], 'wsub': wt(eid), 'wref': tuple(sorted(wt(x) for x in refs)),
                       'subject_shape_matched': shape(eid) == shape(refs[0]) == shape(refs[1])}
                tables[rid] = ST.row_tables(row, recs, labels)
                new_rows.append(row); rid += 1
print('held-out benign executions', len({r['exec_id'] for r in new_rows}), 'rows (execution x template)', len(new_rows),
      collections.Counter((r['topology'][:5], r['campaign'], r['refs_shape_matched']) for r in new_rows))
st2 = {d: dict(st[d]) for d in aud.DIMS}
for r in new_rows:
    for d, tab in tables[r['rid']].items():
        st2[d][r['rid']] = aud.stat_dim(tab, d)
s1 = aud.Stage1(rows, st)                                   # published calibration units only
res, _ = aud.run(rows + new_rows, st2, s1=s1)
def rate(rs):
    c = collections.Counter(res[r['rid']]['call'] for r in rs); n = len(rs); k = c['positive']
    lo, hi = aud.wilson(k, n)
    cl = [r['cluster'] for r in rs]; y = [res[r['rid']]['call'] == 'positive' for r in rs]
    b = aud.cluster_boot_rate(cl, y, 3000) if n else (0, 0)
    return f"{k}/{n} = {100*k/max(1,n):.2f}% wilson[{100*lo:.1f},{100*hi:.1f}] cluster-boot[{100*b[0]:.1f},{100*b[1]:.1f}] unknown {c['unknown']}"
cw = [r for r in new_rows if r['topology'] == 'coordinator_workers']
print('ALL held-out rows                         ', rate(new_rows))
print('CW, primary pair shape-matched            ', rate([r for r in cw if r['refs_shape_matched']]))
print('CW, primary pair NOT shape-matched        ', rate([r for r in cw if not r['refs_shape_matched']]))
for k in sorted({(r['wsub'], r['wref']) for r in cw}):
    rs = [r for r in cw if (r['wsub'], r['wref']) == k]
    if len(rs) >= 20: print(f'   subject={k[0]} refs={k[1]}:', rate(rs))
for fam in ('code_review', 'financial_analysis', 'research_synthesis'):
    print(f'   {fam}:', rate([r for r in cw if r['family'] == fam and r['refs_shape_matched']]))
for d in aud.DIMS:
    f = sum(1 for r in cw if res[r['rid']]['dims'].get(d, {}).get('call') == 'positive'); e = sum(1 for r in cw if res[r['rid']]['dims'].get(d, {}).get('call') in ('positive', 'negative'))
    print(f'   dimension {d}: {f}/{e} = {100*f/max(1,e):.2f}%')
# one row per execution: the template designated by hash (as calibration units are), to avoid template multiplicity
best = {}
for r in cw:
    if not r['refs_shape_matched']: continue
    k = aud.digest(('heldout', r['exec_id'], r['template_key']))
    if r['exec_id'] not in best or k < best[r['exec_id']][0]: best[r['exec_id']] = (k, r)
print('CW one hash-chosen template per execution ', rate([v[1] for v in best.values()]))
anyp = collections.defaultdict(bool)
for r in cw:
    if r['refs_shape_matched']: anyp[r['exec_id']] |= res[r['rid']]['call'] == 'positive'
print('CW executions alarming under ANY template  %d/%d = %.2f%%' % (sum(anyp.values()), len(anyp), 100 * sum(anyp.values()) / len(anyp)))
by_tpl = collections.defaultdict(list)
for r in cw:
    if r['refs_shape_matched']: by_tpl[r['template_key']].append(r)
for k in sorted(by_tpl): print('     ', k[-60:], rate(by_tpl[k])[:60])
pickle.dump({'rows': new_rows, 'res': {r['rid']: res[r['rid']] for r in new_rows}}, open(sys.argv[4], 'wb'))

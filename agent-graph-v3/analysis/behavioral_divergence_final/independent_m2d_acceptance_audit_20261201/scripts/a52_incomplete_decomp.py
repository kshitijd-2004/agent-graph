import collections, json, math, pickle, sys
import aud
cache, eng, miss_p, tag = sys.argv[1:5]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
E = pickle.load(open(eng, 'rb')); res, U, st, sth = E['res'], E['units'], E['st'], E['sth']
M = pickle.load(open(miss_p, 'rb'))
byrid = {r['rid']: r for r in rows}
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
s1 = aud.Stage1(rows, st)
print(f'##### state: {tag}: decision-relevant incomplete negatives -- which dimension, which unavailable slots')
dimc = collections.Counter(); reasons = collections.defaultdict(collections.Counter); nrel = 0; byfam = collections.Counter()
side = collections.Counter()
for r in prim:
    x = res.get(r['rid'])
    if not x or x['call'] != 'negative': continue
    rel_dims = []
    for d, y in x['dims'].items():
        hh = sth[d][r['rid']][1]
        if math.isfinite(y['hi']) and hh > y['hi'] and ((not math.isfinite(hh)) or s1.p(d, r, hh)[0] < y['alpha']):
            rel_dims.append(d)
    if not rel_dims: continue
    nrel += 1; byfam[r['family'][:4]] += 1
    dimc[(r['family'][:4], tuple(sorted(rel_dims)))] += 1
    for d in rel_dims:
        c = M.get(r['rid'], {}).get(d, {})
        sn = sum(v for k, v in c.items() if k.startswith('subj_na:')); rn = sum(v for k, v in c.items() if k.startswith('ref_na:'))
        side[(r['family'][:4], 'subject only' if sn and not rn else 'reference only' if rn and not sn else 'both' if sn and rn else 'none?')] += 1
        for k, v in c.items():
            if k.startswith(('subj_na:', 'ref_na:')):
                reasons[(r['family'][:4], d)][k.split(':', 1)[1]] += v
print('   decision-relevant incomplete negatives', nrel, dict(byfam))
for k, v in sorted(dimc.items(), key=lambda kv: -kv[1])[:14]: print('     ', v, k)
print('   which side carries the unavailable slots (per relevant dimension):', dict(sorted(side.items())))
for k in sorted(reasons, key=lambda k: -sum(reasons[k].values()))[:9]:
    tot = sum(reasons[k].values())
    print('     ', k, 'na slots', tot, [(a, f'{100*b/tot:.0f}%') for a, b in reasons[k].most_common(5)])
if tag == 'published':
    print('== code-review unavailable SUBJECT slot reasons: benign units vs targets by perturbation (share of compared typed slots)')
    groups = {'benign': [u for u in U if byrid[u]['family'] == 'code_review']}
    for lep in ('LEP_HANDOFF_CORRUPTION', 'LEP_INPUT_DISREGARD', 'LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION'):
        groups[lep[4:8]] = [r['rid'] for r in prim if r['family'] == 'code_review' and r['lep'] == lep]
    acc = {}
    for g, rids in groups.items():
        a = collections.Counter(); tot = 0
        for rid in rids:
            for d, c in M.get(rid, {}).items():
                tot += c.get('slots', 0)
                for k, v in c.items():
                    if k.startswith('subj_na:'): a[k[8:]] += v
        acc[g] = (a, tot)
    allk = sum((a for a, _ in acc.values()), collections.Counter())
    for k, _ in allk.most_common(16):
        print(f'     {k:<50} ' + '  '.join(f"{g} {100*acc[g][0][k]/max(1,acc[g][1]):5.2f}%" for g in acc))

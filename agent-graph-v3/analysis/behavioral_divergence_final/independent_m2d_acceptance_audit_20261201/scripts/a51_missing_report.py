import collections, json, math, pickle, sys
import aud
cache, eng, tables_p, miss_p, tag = sys.argv[1:6]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
E = pickle.load(open(eng, 'rb')); res, U, st, sth = E['res'], E['units'], E['st'], E['sth']
M = pickle.load(open(miss_p, 'rb'))
byrid = {r['rid']: r for r in rows}
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
s1 = aud.Stage1(rows, st)
def category(r):
    x = res.get(r['rid'])
    if x is None or x['call'] == 'unknown': return 'unknown'
    if x['call'] == 'positive': return 'alarm'
    inc = rel = False
    for d, y in x['dims'].items():
        hh = sth[d][r['rid']][1]
        i = (hh > y['hi']) if math.isfinite(y['hi']) else False
        inc |= i
        if i and y['call'] == 'negative':
            rel |= (not math.isfinite(hh)) or s1.p(d, r, hh)[0] < y['alpha']
    return 'neg_incomplete_relevant' if rel else 'neg_incomplete_robust' if inc else 'neg_complete'
cat = {r['rid']: category(r) for r in prim}
catb = {u: category(byrid[u]) for u in U}
print(f'##### state: {tag}')
print('targets', dict(collections.Counter(cat.values())), '| benign units', dict(collections.Counter(catb.values())))
n = len(prim) + 87
c = collections.Counter(cat.values())
print(f"   coverage 'determinate' {(c['alarm']+c['neg_complete']+c['neg_incomplete_robust']+c['neg_incomplete_relevant'])/n:.4f}; alarm or complete-evidence negative {(c['alarm']+c['neg_complete'])/n:.4f}; "
      f"alarm or negative robust to missing evidence {(c['alarm']+c['neg_complete']+c['neg_incomplete_robust'])/n:.4f}")
def tab(key_t, key_b=None, title=''):
    print(f'== category shares by {title}')
    g = collections.defaultdict(collections.Counter)
    for r in prim: g[('T', key_t(r))][cat[r['rid']]] += 1
    for u in U: g[('B', (key_b or key_t)(byrid[u]))][catb[u]] += 1
    for k in sorted(g, key=str):
        v = g[k]; tot = sum(v.values()); neg = v['neg_complete'] + v['neg_incomplete_robust'] + v['neg_incomplete_relevant']
        print(f"   {str(k):<48} n {tot:>5} alarm {100*v['alarm']/tot:5.1f}% unknown {100*v['unknown']/tot:4.1f}% | of negatives: complete {100*v['neg_complete']/max(1,neg):5.1f}% incomplete-robust {100*v['neg_incomplete_robust']/max(1,neg):5.1f}% incomplete-relevant {100*v['neg_incomplete_relevant']/max(1,neg):5.1f}%")
tab(lambda r: r['family'][:4], title='family (T = targets, B = benign units)')
tab(lambda r: (r['family'][:4], (r.get('lep') or 'benign')[4:12]), title='family x perturbation')
tab(lambda r: (r['topology'][:5], r['campaign'][:5]), title='topology x campaign')
print('== unavailable (na) share of compared typed slots: subject side and reference side')
def narate(rids, dim=None):
    a = collections.Counter()
    for rid in rids:
        for d, c in M.get(rid, {}).items():
            if dim and d != dim: continue
            for k in ('slots', 'subj_na', 'ref_slots', 'ref_na', 'cell_missing'): a[k] += c.get(k, 0)
    return f"subject na {100*a['subj_na']/max(1,a['slots']):5.2f}%  reference na {100*a['ref_na']/max(1,a['ref_slots']):5.2f}%  (slots {a['slots']}, missing cells {a['cell_missing']})"
for fam in ('code_review', 'financial_analysis', 'research_synthesis'):
    print(f'   {fam[:4]} benign units           ', narate([u for u in U if byrid[u]['family'] == fam]))
    for lep in ('LEP_HANDOFF_CORRUPTION', 'LEP_INPUT_DISREGARD', 'LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION'):
        print(f'   {fam[:4]} targets {lep[4:16]:<13}', narate([r['rid'] for r in prim if r['family'] == fam and r['lep'] == lep]))
    for d in aud.TYPED:
        print(f'        {d:<11} benign', narate([u for u in U if byrid[u]['family'] == fam], d)[:62], '| targets', narate([r['rid'] for r in prim if r['family'] == fam], d)[:62])
print('== reasons for unavailable SUBJECT slots (share of all compared typed slots), benign vs targets by perturbation')
for fam in ('code_review', 'financial_analysis', 'research_synthesis'):
    groups = {'benign': [u for u in U if byrid[u]['family'] == fam]}
    for lep in ('LEP_HANDOFF_CORRUPTION', 'LEP_INPUT_DISREGARD', 'LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION'):
        groups[lep[4:8]] = [r['rid'] for r in prim if r['family'] == fam and r['lep'] == lep]
    acc = {}
    for g, rids in groups.items():
        a = collections.Counter(); tot = 0
        for rid in rids:
            for d, c in M.get(rid, {}).items():
                tot += c.get('slots', 0)
                for k, v in c.items():
                    if k.startswith('subj_na:'): a[k[8:]] += v
        acc[g] = (a, tot)
    top = [k for k, _ in sum((a for a, _ in acc.values()), collections.Counter()).most_common(7)]
    for k in top:
        print(f'   {fam[:4]} {k:<52} ' + '  '.join(f"{g} {100*acc[g][0][k]/max(1,acc[g][1]):5.2f}%" for g in acc))

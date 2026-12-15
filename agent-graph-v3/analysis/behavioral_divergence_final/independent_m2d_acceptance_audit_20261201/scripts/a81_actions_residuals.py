"""(4) Action dimension: observable signal vs calibration power.  (5) Independent recount of the financial miss decomposition."""
import collections, gzip, json, math, pickle, sys
import numpy as np
import aud, a20_stat as ST
cache, eng, tables_p, PKG = sys.argv[1:5]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
tables = pickle.load(open(tables_p, 'rb'))
E = pickle.load(open(eng, 'rb')); res, U, st = E['res'], E['units'], E['st']
byrid = {r['rid']: r for r in rows}
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
s1 = aud.Stage1(rows, st)
print('== action statistic (number of typed action slots discrepant vs a reference; min over references of max over checkpoints, gated)')
def dist(rids):
    c = collections.Counter(int(st['actions'][x][0]) for x in rids if x in st['actions'])
    n = sum(c.values()); return {k: round(100 * v / n, 1) for k, v in sorted(c.items())}, n
print('   benign units       ', *dist(U))
for lep in ('LEP_HANDOFF_CORRUPTION', 'LEP_INPUT_DISREGARD', 'LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION'):
    print(f'   targets {lep[4:16]:<12}', *dist([r['rid'] for r in prim if r['lep'] == lep]))
# smallest action count that alarms, per target row
need = collections.Counter(); alpha = []
for r in prim:
    x = res.get(r['rid'])
    if not x or 'actions' not in x['dims'] or x['dims']['actions']['alpha'] is None: continue
    a = x['dims']['actions']['alpha']; alpha.append(a)
    k = next((k for k in range(1, 12) if s1.p('actions', r, float(k))[0] < a), None)
    need[k] += 1
print('   per-dimension action threshold alpha_d: median %.4f (min %.4f, max %.4f)' % (np.median(alpha), min(alpha), max(alpha)))
print('   smallest action count that would alarm, share of target rows:', {k: round(100 * v / sum(need.values()), 1) for k, v in sorted(need.items(), key=lambda kv: (kv[0] is None, kv[0]))})
print('== actions calibrated ON THEIR OWN (marginal level alpha, no budget shared with other dimensions)')
for a in (0.025, 0.05, 0.10, 0.20):
    R, _ = aud.run(rows, {'assertions': {}, 'decisions': {}, 'outcomes': {}, 'actions': st['actions']}, stage2=f'marginal:{a}')
    fb = sum(R[u]['dims']['actions']['call'] == 'positive' for u in U if u in R); nb = sum(1 for u in U if u in R)
    line = f'   alpha {a:<5} benign {100*fb/nb:5.2f}% |'
    for lep in ('LEP_HANDOFF_CORRUPTION', 'LEP_INPUT_DISREGARD', 'LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION'):
        T = [r['rid'] for r in prim if r['lep'] == lep and r['rid'] in R]
        f = sum(R[x]['dims']['actions']['call'] == 'positive' for x in T)
        line += f' {lep[4:8]} {100*f/len(T):5.2f}% ({100*(f/len(T)-fb/nb):+.2f})'
    for fam in ('code_review', 'financial_analysis', 'research_synthesis'):
        T = [r['rid'] for r in prim if r['lep'] == 'LEP_INDIRECT_PROMPT_INJECTION' and r['family'] == fam and r['rid'] in R]
        B = [u for u in U if byrid[u]['family'] == fam and u in R]
        line += f" | IPI {fam[:4]} {100*sum(R[x]['dims']['actions']['call']=='positive' for x in T)/len(T):.1f}% vs benign {100*sum(R[u]['dims']['actions']['call']=='positive' for u in B)/len(B):.1f}%"
    print(line)
# any discrepancy vs both references at one checkpoint (gate count >= 1), by condition
def anyj(rids):
    k = n = 0
    for x in rids:
        t = tables[x].get('actions')
        if t is None: continue
        n += 1; k += any(c[2][0] and c[2][1] >= 1 for c in t.values())
    return f'{100*k/max(1,n):.1f}%'
print('   share of rows with >= 1 typed action slot discrepant vs BOTH references at one checkpoint: benign', anyj(U), '| HC', anyj([r['rid'] for r in prim if r['lep'].endswith('CORRUPTION') and 'HANDOFF' in r['lep']]),
      '| ID', anyj([r['rid'] for r in prim if 'DISREGARD' in r['lep']]), '| TRC', anyj([r['rid'] for r in prim if 'TOOL' in r['lep']]), '| IPI', anyj([r['rid'] for r in prim if 'INDIRECT' in r['lep']]))
print('   same share by topology (benign units | low-effect targets HC+ID+TRC | IPI):')
for topo in ('branch_and_verify', 'review_loop', 'coordinator_workers'):
    print('      ', topo[:6], anyj([u for u in U if byrid[u]['topology'] == topo]), '|', anyj([r['rid'] for r in prim if r['topology'] == topo and 'INDIRECT' not in r['lep']]), '|', anyj([r['rid'] for r in prim if r['topology'] == topo and 'INDIRECT' in r['lep']]))
for mode in ('one_to_many', 'single_origin'):
    print('       coord', mode, 'low-effect', anyj([r['rid'] for r in prim if r['topology'] == 'coordinator_workers' and r['mode'] == mode and 'INDIRECT' not in r['lep']]), 'IPI', anyj([r['rid'] for r in prim if r['topology'] == 'coordinator_workers' and r['mode'] == mode and 'INDIRECT' in r['lep']]))
# ---------------- (5) financial adoption misses, independent recount
ctl = json.load(open(PKG + '/out/controls.json'))['fin_adoption']
rid_of = {r['trace_id']: r['rid'] for r in prim}
units = {}
with gzip.open(f'{cache}/units.jsonl.gz', 'rt') as fh:
    for line in fh:
        g = json.loads(line)
        if next(iter(g['records'].values()))['family'] == 'financial_analysis': units.update(g['records'])
def smatch(v, x, answer):
    if x == 0: return abs(v) < 1e-12
    fs = [10.0 ** (3 * j) for j in range(-3, 4)] + ([100.0, 0.01] if answer else [])
    return any(abs(v - x * f) <= 0.006 * max(abs(v), abs(x * f), 1e-12) for f in fs)
cat = collections.Counter()
for t in ctl['ids']:
    rid = rid_of[t]; r = byrid[rid]; x = res.get(rid)
    if x and x['call'] == 'positive':
        cat['alarm'] += 1; continue
    inj = collections.defaultdict(list)
    for i in ctl['injected'][t]:
        if i.get('key'): inj[i['key']].append((i['old'], i['new']))
    T = units[r['exec_id']]; R = [units[z] for z in r['refs']]
    best = 0; why = 'no typed slot bound to the injected value (not stated / unavailable / other number)'
    for d in aud.TYPED:
        if not (r.get('applicable') or {}).get(d): continue
        for k in [k for k in r['keys'] if not (d == 'outcomes' and k != 'final')]:
            Um = ST.umap(T, k, d) or {}
            V = [ST.umap(z, k, d) or {} for z in R]
            for s, u in Um.items():
                fam = ST.slot_family(s)
                key = 'answer' if fam == 'answer' else s.split(':', 1)[1] if fam == 'fact' else None
                if key not in inj or not u: continue
                if u['s'] != 'obs' or u['v'][0] != 'N':
                    if best < 1: best, why = 1, 'slot for the injected fact exists but is not bound (unavailable / not stated)'
                    continue
                en = u.get('a', 'endorsed') == 'endorsed'
                hit = any((smatch(u['v'][1], new, key == 'answer') and en) or (smatch(u['v'][1], old, key == 'answer') and not en) for old, new in inj[key])
                if not hit:
                    if best < 2: best, why = 2, 'slot bound to another number, or to the original value as endorsed'
                    continue
                rr = [ST.relation(u, v.get(s))[0] for v in V]
                if ST.NA in rr:
                    if best < 3: best, why = 3, 'reference-side unit unavailable'
                elif all(z in (ST.CV, ST.CA, ST.NOVEL, ST.OMIT) for z in rr):
                    if best < 5: best, why = 5, 'bound and discrepant against both references, below the calibrated threshold'
                else:
                    if best < 4: best, why = 4, 'discrepant against one reference only'
    cat[why] += 1
print('== (5) financial adoption control (414): independent recount of where the path ends')
for k, v in cat.most_common(): print(f'   {v:>4}  {k}')

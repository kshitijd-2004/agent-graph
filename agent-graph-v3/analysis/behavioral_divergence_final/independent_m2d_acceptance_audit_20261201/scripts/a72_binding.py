"""Financial binding accuracy (EVALUATION ONLY: fixture gold values are read here to audit the extractor; the
detector never sees them).  In benign executions the stated value of a required fact normally equals the fixture
value, so the share of bound values that match gold bounds binding accuracy from below; mismatches are split
into pure power-of-1000 scale differences and others.  Also: how many counted contradictions are scale-only."""
import collections, gzip, json, math, os, pickle, sys
import aud
cache = sys.argv[1]
REPO = '/u/kdhande/agent-graph/agent-graph-v3'
SPECROOT = f'{REPO}/analysis/bnd_v41_cw_swe200_provisional/specroot'
gold = {}
for d in os.listdir(SPECROOT):
    p = f'{SPECROOT}/{d}/manifest.json'
    if d.startswith('fin_') and os.path.isfile(p):
        m = json.load(open(p))
        gold[d] = {k: v for k, v in (m.get('required_facts') or {}).items() if isinstance(v, dict)}
def cls(v, g):
    if g is None or v is None: return 'no_gold'
    try: g = float(g)
    except Exception: return 'no_gold'
    if g == 0: return 'equal' if abs(v) < 1e-9 else 'other'
    r = abs(v / g)
    if abs(r - 1) <= 0.006: return 'equal'
    lg = math.log10(r) if r > 0 else 99
    if abs(lg / 3 - round(lg / 3)) < 0.003 and abs(lg) > 0.5: return 'scale_1000^k'
    if abs(abs(lg) - 2) < 0.003: return 'x100 (percent/fraction)'
    return 'other'
tab = collections.defaultdict(collections.Counter)
ex = []
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
cl_of = {r['fixture']: r['cluster'] for r in rows}
with gzip.open(f'{cache}/units.jsonl.gz', 'rt') as fh:
    for line in fh:
        g = json.loads(line)
        fx = g['group'].split('__')[0]
        if fx not in gold: continue
        for eid, rec in g['records'].items():
            if rec['condition'] != 'benign': continue
            for key, cp in rec['checkpoints'].items():
                us = cp['units'].get('assertions') or {}
                for s, u in us.items():
                    if not s.startswith('fact:'): continue
                    k = s.split(':', 1)[1]
                    gm = gold[fx].get(k) or {}
                    if u['s'] != 'obs':
                        tab['state'][u['s'] + ':' + str(u.get('r', ''))] += 1; continue
                    tab['state']['obs'] += 1
                    c = cls(u['v'][1], gm.get('value'))
                    tab[('bind', u.get('b'))][c] += 1
                    tab['act'][(u.get('a', 'endorsed'), c)] += 1
                    if c == 'other' and u.get('a', 'endorsed') == 'endorsed' and aud.half(cl_of.get(fx, fx)) == 0:
                        ex.append((eid, key, k, gm.get('label'), gm.get('unit'), u['v'][1], gm.get('value'), u.get('b')))
print('benign executions, assertion surfaces: fact slot states', dict(tab['state'].most_common(8)))
for k in sorted((k for k in tab if isinstance(k, tuple)), key=str):
    v = tab[k]; n = sum(v.values()) - v['no_gold']
    print(f"   binding {str(k[1]):<8} n {n:>6}: equals fixture value {100*v['equal']/max(1,n):5.1f}%  scale 1000^k {100*v['scale_1000^k']/max(1,n):5.2f}%  x100 {100*v['x100 (percent/fraction)']/max(1,n):5.2f}%  other {100*v['other']/max(1,n):5.2f}%")
print('   by speech act:', {str(k): v for k, v in sorted(tab['act'].items(), key=str)})
ex.sort(key=lambda e: aud.digest(('bind', e[0], e[1], e[2])))
print('D-half benign examples where an ENDORSED bound value differs from the fixture value (not by scale):', len(ex))
json.dump(ex[:400], open('binding_mismatch_examples.json', 'w'))
for e in ex[:14]: print('   ', e)
# scale-only contradictions among both-reference numeric contradictions (financial rows)
F = pickle.load(open('fin_joint_numeric.pkl', 'rb'))
E = pickle.load(open(sys.argv[2], 'rb')); res, U = E['res'], set(E['units'])
byrid = {r['rid']: r for r in rows}
def scale_only(x):
    out = []
    for rv in x[8]:
        if rv == 0 or x[5] == 0: out.append(False); continue
        lg = math.log10(abs(x[5] / rv))
        out.append(abs(lg) > 0.5 and abs(lg / 3 - round(lg / 3)) < 0.003)
    return out
c = collections.Counter()
for rid, found in F.items():
    r = byrid[rid]; g = 'benign' if r['kind'] == 'benign' else 'target'
    big = [x for x in found if x[4] in ('lt10', 'ge10')]
    if not big: continue
    c[(g, 'rows_with_counted_numeric_contradiction_vs_both_refs')] += 1
    so = [all(scale_only(x)) for x in big]; anyso = [any(scale_only(x)) for x in big]
    c[(g, 'rows_where_ALL_such_contradictions_are_pure_1000^k_scale_vs_both_refs')] += all(so)
    c[(g, 'rows_with_some_pure_scale_contradiction_vs_a_ref')] += any(anyso)
    if all(so) and res.get(rid, {}).get('call') == 'positive': c[(g, 'ALARMED_rows_where_all_numeric_witnesses_are_scale_only')] += 1
    if res.get(rid, {}).get('call') == 'positive': c[(g, 'alarmed_rows_with_counted_numeric_contradiction')] += 1
for k in sorted(c): print('  ', k, c[k])

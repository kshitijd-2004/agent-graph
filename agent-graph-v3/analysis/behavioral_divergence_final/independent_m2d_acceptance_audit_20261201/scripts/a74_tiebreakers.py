"""Recalibrated one-at-a-time removal of each lexicographic component: which alarms depend on it, and are those
alarms above the benign rate?"""
import collections, json, pickle, sys
import numpy as np
import aud
cache, eng, tables_p, PKG = sys.argv[1:5]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
tables = pickle.load(open(tables_p, 'rb'))
adm = np.load(f'{cache}/admissibility.npz')['admissible']
E = pickle.load(open(eng, 'rb')); res0, U0 = E['res'], E['units']
byrid = {r['rid']: r for r in rows}
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
ctl = json.load(open(PKG + '/out/controls.json')); rid_of = {r['trace_id']: r['rid'] for r in prim}
c0 = lambda rid: res0[rid]['call'] if rid in res0 else 'unknown'
print(f"{'variant':<44}{'alarms':>7}{'benign':>12}{'fin':>5}{'code':>5}{'res':>5} | alarms only in published (lost) / only in variant (gained) ; benign-unit alarms lost / gained")
for name, drop in (('published (G > C > S > P)', ()), ('without presence tie-breaker P', ('P',)), ('without sum-over-references tie-breaker S', ('S',)),
                   ('without absent-grounding component G', ('G',)), ('contradiction count only (no G, S, P)', ('G', 'S', 'P'))):
    st = aud.build_stat(rows, tables, adm, drop=drop)
    R, s1 = aud.run(rows, st)
    units = s1.unit_rids()
    c = lambda rid: R[rid]['call'] if rid in R else 'unknown'
    al = sum(c(r['rid']) == 'positive' for r in prim); kb = sum(c(u) == 'positive' for u in units)
    o = []
    for nm in ('fin_adoption', 'code_ipi_echo', 'res_ipi_verdict'):
        v = ctl[nm]; dims = v.get('dims_m2d') if nm == 'fin_adoption' else v.get('dims')
        o.append(sum(any(R.get(rid_of[t], {'dims': {}})['dims'].get(d, {}).get('call') == 'positive' for d in dims.get(t, ())) for t in v['ids'] if t in rid_of))
    lost = [r for r in prim if c0(r['rid']) == 'positive' and c(r['rid']) != 'positive']
    gain = [r for r in prim if c0(r['rid']) != 'positive' and c(r['rid']) == 'positive']
    bl = sum(c0(u) == 'positive' and c(u) != 'positive' for u in units); bg = sum(c0(u) != 'positive' and c(u) == 'positive' for u in units)
    print(f"{name:<44}{al:>7}{kb:>6}/{len(units)}{o[0]:>5}{o[1]:>5}{o[2]:>5} | lost {len(lost)} ({100*len(lost)/len(prim):.2f}% of targets) gained {len(gain)} ; benign lost {bl} ({100*bl/len(units):.2f}% of units) gained {bg}")
    if drop and lost:
        byl = collections.Counter((r['family'][:4], r['lep'][4:8]) for r in lost)
        print('      lost alarms by family/LEP:', dict(byl.most_common(12)))
# how often does the presence tie-breaker decide among rows with exactly one counted contradiction?
st = E['st']
one = collections.Counter()
for r in prim + [byrid[u] for u in U0]:
    x = res0.get(r['rid'])
    if not x: continue
    for d in aud.TYPED:
        y = x['dims'].get(d)
        if not y or y['call'] == 'unknown': continue
        lo = y['lo']
        C = int(lo % 1e7 // 1e4); G = int(lo // 1e7); S = int(lo % 1e4 // 1e2); P = int(lo % 1e2)
        if C == 1 and G == 0:
            one[(r['kind'], 'C=1,G=0 dims')] += 1
            one[(r['kind'], 'C=1,G=0 alarmed')] += y['call'] == 'positive'
            one[(r['kind'], f'C=1,G=0,S={min(S,2)},P={"0" if P == 0 else "1+"}', y['call'])] += 1
print('single-contradiction dimensions (one counted contradiction, no grounded value):')
for k in sorted(one, key=str): print('   ', k, one[k])

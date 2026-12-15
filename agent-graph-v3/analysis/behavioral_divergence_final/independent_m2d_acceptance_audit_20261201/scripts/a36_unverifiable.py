"""The targets whose configuration metadata is not recorded for some member of the comparison."""
import collections, os, pickle, sys
import numpy as np
import aud
cache, eng = sys.argv[1:3]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
E = pickle.load(open(eng, 'rb')); res, U = E['res'], E['units']
z = np.load(f'{cache}/admissibility.npz'); adm, ver = z['admissible'], z['verified']
byrid = {r['rid']: r for r in rows}
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
EX = pickle.load(open('exec_audit.pkl', 'rb'))
nocfg = lambda r: any(not EX[x]['wc'] for x in [r['exec_id']] + r['refs'])
anyp = collections.defaultdict(bool)
for r in rows:
    if r['kind'] == 'target' and not r.get('collision_extra'): anyp[r['trace_id']] |= nocfg(r)
print('primary targets with a member whose configuration is not recorded:', sum(nocfg(r) for r in prim), '| admitted', sum(nocfg(r) and adm[r['rid']] for r in prim),
      '| inadmissible for another reason', sum(nocfg(r) and not adm[r['rid']] for r in prim), '| counted over all three reference pairs', sum(anyp.values()))
print('   which member lacks it:', dict(collections.Counter(('target' if not EX[r['exec_id']]['wc'] else '') + '+' + str(sum(not EX[x]['wc'] for x in r['refs'])) + 'refs' for r in prim if nocfg(r))))
print('   dates of executions without recorded configuration:', sorted(collections.Counter((a['t0'] or '')[:10] for a in EX.values() if not a['wc']).items()))
call = lambda rid: res[rid]['call'] if rid in res else 'unknown'
for nm, sel in (('metadata unverifiable (admitted)', lambda r: nocfg(r) and adm[r['rid']]), ('metadata verified', lambda r: not nocfg(r) and adm[r['rid']])):
    T = [r for r in prim if sel(r)]
    c = collections.Counter(call(r['rid']) for r in T)
    g = collections.defaultdict(lambda: [0, 0])
    for r in T:
        g[(r['topology'][:5], r['mode'][:6])][0] += call(r['rid']) == 'positive'; g[(r['topology'][:5], r['mode'][:6])][1] += 1
    print(f"   {nm:<34} n {len(T):>5} alarm {c['positive']} ({100*c['positive']/len(T):.2f}%) unknown {c['unknown']}  by topology/mode:", {k: f'{a}/{b}={100*a/b:.1f}%' for k, (a, b) in sorted(g.items())})
Bu = [u for u in U if nocfg(byrid[u])]; Bv = [u for u in U if not nocfg(byrid[u])]
print(f"   benign units: unverifiable {sum(call(u) == 'positive' for u in Bu)}/{len(Bu)} = {100*sum(call(u) == 'positive' for u in Bu)/len(Bu):.2f}%   verified {sum(call(u) == 'positive' for u in Bv)}/{len(Bv)} = {100*sum(call(u) == 'positive' for u in Bv)/len(Bv):.2f}%")
tab = collections.defaultdict(lambda: [0, 0, 0, 0])
for r in prim:
    if not adm[r['rid']] or r['t_month'] != '2026-10': continue
    k = (r['topology'], r['mode'], r['family'], r['lep'])
    i = 0 if nocfg(r) else 2
    tab[k][i] += call(r['rid']) == 'positive'; tab[k][i + 1] += 1
num = den = 0
for k, (a, b, c, d) in tab.items():
    if b and d:
        w = b * d / (b + d); num += w * (a / b - c / d); den += w
print(f'   October targets, stratified (topology x mode x family x LEP) difference unverifiable - verified: {100*num/den:+.2f} pp')

"""Action dimension calibrated on its own, by topology (cluster-bootstrap CIs)."""
import collections, pickle, sys
import numpy as np
import aud
cache, eng = sys.argv[1:3]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
E = pickle.load(open(eng, 'rb')); U, st = E['units'], E['st']
byrid = {r['rid']: r for r in rows}
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
for a in (0.05, 0.10, 0.20):
    R, _ = aud.run(rows, {'assertions': {}, 'decisions': {}, 'outcomes': {}, 'actions': st['actions']}, stage2=f'marginal:{a}')
    f = lambda rid: R[rid]['dims']['actions']['call'] == 'positive' if rid in R else False
    print(f'alpha {a}')
    for topo in ('branch_and_verify', 'review_loop', 'coordinator_workers'):
        B = [u for u in U if byrid[u]['topology'] == topo]
        line = f'   {topo[:6]} benign {100*np.mean([f(u) for u in B]):5.2f}% (n={len(B)})'
        for nm, sel in (('low-effect HC+ID+TRC', lambda r: 'INDIRECT' not in r['lep']), ('IPI', lambda r: 'INDIRECT' in r['lep'])):
            T = [r for r in prim if r['topology'] == topo and sel(r)]
            d = np.mean([f(r['rid']) for r in T]) - np.mean([f(u) for u in B])
            ci = aud.cluster_boot_diff([r['cluster'] for r in T], [f(r['rid']) for r in T], [byrid[u]['cluster'] for u in B], [f(u) for u in B], 2000)
            line += f' | {nm} {100*np.mean([f(r["rid"]) for r in T]):5.2f}% (n={len(T)}) excess {100*d:+.2f} [{100*ci[0]:+.2f},{100*ci[1]:+.2f}]'
        print(line)

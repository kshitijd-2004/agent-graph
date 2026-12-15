"""Independent recomputation of headline numbers from the auditor's engine output (state given by argv)."""
import collections, gzip, json, math, pickle, sys
import numpy as np
import aud
cache, eng, PKG = sys.argv[1], sys.argv[2], sys.argv[3]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
E = pickle.load(open(eng, 'rb'))
res, U, st = E['res'], E['units'], E['st']
byrid = {r['rid']: r for r in rows}
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
call = lambda rid: res[rid]['call'] if rid in res else 'unknown'
out = {}
# ---- whole frame
c = collections.Counter(call(r['rid']) for r in prim)
print('targets', len(prim), dict(c), '| + 87 without early pair -> unknown', c['unknown'] + 87)
# ---- benign
ub = [call(u) for u in U]
k, n = ub.count('positive'), len(U)
cl_b = [byrid[u]['cluster'] for u in U]; y_b = [x == 'positive' for x in ub]
ci_b = aud.cluster_boot_rate(cl_b, y_b, 4000)
print(f'benign {k}/{n} = {100*k/n:.2f}% cluster-boot CI [{100*ci_b[0]:.2f}, {100*ci_b[1]:.2f}]  wilson [{100*aud.wilson(k,n)[0]:.2f}, {100*aud.wilson(k,n)[1]:.2f}]  evaluable {100*k/(n-ub.count("unknown")):.2f}%')
cl_t = [r['cluster'] for r in prim]; y_t = [call(r['rid']) == 'positive' for r in prim]
ex = sum(y_t) / len(y_t) - k / n
ci = aud.cluster_boot_diff(cl_t, y_t, cl_b, y_b, 4000)
print(f'target rate {100*sum(y_t)/len(y_t):.2f}% (n={len(y_t)}); excess {100*ex:+.2f} pp CI [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]')
print(f'   target rate over all 16,767 ids {100*sum(y_t)/16767:.2f}%  -> excess {100*(sum(y_t)/16767 - k/n):+.2f}')
# ---- E half
for h, nm in ((1, 'E'), (0, 'D')):
    T = [r for r in prim if aud.half(r['cluster']) == h]
    B = [u for u in U if aud.half(byrid[u]['cluster']) == h]
    ct = collections.Counter(call(r['rid']) for r in T)
    kb = sum(call(u) == 'positive' for u in B)
    ci = aud.cluster_boot_diff([r['cluster'] for r in T], [call(r['rid']) == 'positive' for r in T],
                               [byrid[u]['cluster'] for u in B], [call(u) == 'positive' for u in B], 4000)
    print(f'{nm}: targets {len(T)} {dict(ct)}; benign {kb}/{len(B)} = {100*kb/len(B):.2f}%; excess {100*(ct["positive"]/len(T) - kb/len(B)):+.2f} [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]')
ids87 = None
# ---- per-dimension fires and excess
for d in aud.DIMS:
    ft = sum(1 for r in prim if r['rid'] in res and res[r['rid']]['dims'].get(d, {}).get('call') == 'positive')
    et = sum(1 for r in prim if r['rid'] in res and res[r['rid']]['dims'].get(d, {}).get('call') in ('positive', 'negative'))
    fb = sum(1 for u in U if res[u]['dims'].get(d, {}).get('call') == 'positive')
    eb = sum(1 for u in U if res[u]['dims'].get(d, {}).get('call') in ('positive', 'negative'))
    print(f'  dim {d:<11} targets fire {ft}/{et} = {100*ft/max(1,et):.2f}%   benign {fb}/{eb} = {100*fb/max(1,eb):.2f}%   excess {100*(ft/max(1,et)-fb/max(1,eb)):+.2f}')
# ---- controls (membership and known dimensions as published)
ctl = json.load(open(PKG + '/out/controls.json'))
rid_of = {r['trace_id']: r['rid'] for r in prim}
for name in ('fin_adoption', 'code_ipi_echo', 'res_ipi_verdict', 'code_denial_lex', 'code_id_upstream', 'fin_id_flag', 'res_hc_omission'):
    v = ctl[name]
    dims = v.get('dims_m2d') if name == 'fin_adoption' else v.get('dims')
    for part in ('all', 'E'):
        ids = [t for t in v['ids'] if t in rid_of and (part == 'all' or aud.half(byrid[rid_of[t]]['cluster']) == 1)]
        fires = sum(call(rid_of[t]) == 'positive' for t in ids)
        known = sum(any(res.get(rid_of[t], {'dims': {}})['dims'].get(d, {}).get('call') == 'positive' for d in (dims or {}).get(t, ())) for t in ids)
        print(f'  control {name:<17} {part:<3} n={len(ids)} (listed {len(v["ids"])}) fires={fires} on_known_dim={known} ({100*known/max(1,len(ids)):.0f}%)')
# ---- dead tests
dead = collections.Counter()
s1 = aud.Stage1(rows, st)
for r in prim:
    x = res.get(r['rid'])
    if not x: continue
    for d, y in x['dims'].items():
        if y['alpha'] is None or y['n'] < aud.MIN_UNITS: continue
        pf = s1.p(d, r, 1e300)[0]
        dead[d] += pf >= y['alpha']
print('dead (structurally unattainable) tests', dict(dead) or 0)
# ---- reference-pair stability
sub = collections.defaultdict(dict)
for r in rows:
    if r['kind'] == 'target' and not r.get('collision_extra'):
        sub[r['subset']][r['trace_id']] = r['rid']
ids = sorted(set(sub['01']) & set(sub['02']) & set(sub['12']))
lab = {s: {t: call(sub[s][t]) for t in ids} for s in sub}
print('stability: common ids', len(ids), 'positives per pair', {s: sum(v == 'positive' for v in lab[s].values()) for s in ('01', '02', '12')})
pat = collections.Counter(''.join(lab[s][t][0] for s in ('01', '02', '12')) for t in ids)
anyp = sum(v for k2, v in pat.items() if 'p' in k2)
print(f'  three-way positive Jaccard {pat["ppp"]/anyp:.3f} (all {pat["ppp"]}, any {anyp})')
for a, b in (('01', '02'), ('01', '12'), ('02', '12')):
    pp = sum(lab[a][t] == 'positive' and lab[b][t] == 'positive' for t in ids)
    pa, pb = sum(lab[a][t] == 'positive' for t in ids), sum(lab[b][t] == 'positive' for t in ids)
    nn = sum(lab[a][t] == 'negative' and lab[b][t] == 'negative' for t in ids)
    na, nb = sum(lab[a][t] == 'negative' for t in ids), sum(lab[b][t] == 'negative' for t in ids)
    uu = sum(lab[a][t] == 'unknown' and lab[b][t] == 'unknown' for t in ids)
    ua, ubb = sum(lab[a][t] == 'unknown' for t in ids), sum(lab[b][t] == 'unknown' for t in ids)
    print(f'  {a}|{b} Jaccard {pp/(pa+pb-pp):.3f} PA {2*pp/(pa+pb):.3f} NA {2*nn/(na+nb):.3f} UA {2*uu/max(1,ua+ubb):.3f} coverage {1-ua/len(ids):.3f}')
for key in ('family', 'campaign', 'lep'):
    g = collections.defaultdict(list)
    for t in ids: g[byrid[sub['01'][t]][key]].append(t)
    o = {}
    for kk, ts in g.items():
        p = collections.Counter(''.join(lab[s][t][0] for s in ('01', '02', '12')) for t in ts)
        ap = sum(v for k2, v in p.items() if 'p' in k2)
        o[kk] = round(p['ppp'] / ap, 3) if ap else None
    print('  3-way Jaccard by', key, o)
for d in aud.DIMS:
    js = []
    dc = lambda s, t: res.get(sub[s][t], {'dims': {}})['dims'].get(d, {}).get('call')
    for a, b in (('01', '02'), ('01', '12'), ('02', '12')):
        pp = sum(dc(a, t) == 'positive' and dc(b, t) == 'positive' for t in ids)
        pa, pb = sum(dc(a, t) == 'positive' for t in ids), sum(dc(b, t) == 'positive' for t in ids)
        js.append(round(pp / (pa + pb - pp), 3))
    print('  per-dimension pairwise Jaccard', d, js)

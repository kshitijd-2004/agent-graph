"""Campaign strata: who is calibrated where, residual cross-month effect, stratified excess, and the flagged pooled stratum."""
import collections, json, math, pickle, sys
import numpy as np
import aud
cache, eng = sys.argv[1], sys.argv[2]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
E = pickle.load(open(eng, 'rb'))
res, U, st = E['res'], E['units'], E['st']
byrid = {r['rid']: r for r in rows}
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
call = lambda rid: res[rid]['call'] if rid in res else 'unknown'
def fisher(a, b, c, d):
    from math import lgamma, exp
    n = a + b + c + d; r1, c1 = a + b, a + c
    lf = lambda x: lgamma(x + 1)
    lp = lambda x: lf(r1) + lf(n - r1) + lf(c1) + lf(n - c1) - lf(n) - lf(x) - lf(r1 - x) - lf(c1 - x) - lf(n - r1 - c1 + x)
    obs = lp(a)
    return min(1.0, sum(exp(lp(x)) for x in range(max(0, r1 + c1 - n), min(r1, c1) + 1) if lp(x) <= obs + 1e-9))
print('== flagged pooled stratum (stage-2 threshold pooled over campaigns): evaluable primary targets')
t = collections.Counter(); a = collections.Counter()
for r in prim:
    x = res.get(r['rid'])
    if not x or x['stratum'] != 'pooled': continue
    k = (r['topology'][:5], r['mode'], r['campaign'], r['t_month'])
    if x['call'] != 'unknown': t[k] += 1
    a[k] += x['call'] == 'positive'
print('   evaluable', sum(t.values()), 'alarms', sum(a.values()))
for k in sorted(t): print('     ', k, 'evaluable', t[k], 'alarms', a[k], f'{100*a[k]/t[k]:.1f}%')
print('   benign unit composition of the pooled pools used by flagged targets (by campaign of the unit):')
pool_units = collections.defaultdict(collections.Counter)
for u in U: pool_units[byrid[u]['template_key']][byrid[u]['campaign']] += 1
agg = collections.defaultdict(collections.Counter)
for r in prim:
    x = res.get(r['rid'])
    if x and x['stratum'] == 'pooled':
        agg[(r['topology'][:5], r['campaign'])]['targets'] += 1
        for c, n in pool_units[r['template_key']].items(): agg[(r['topology'][:5], r['campaign'])][c] += n
for k, v in sorted(agg.items()):
    print('     ', k, 'targets', v['targets'], 'mean units same_month %.0f mixed_month %.0f' % (v['same_month'] / v['targets'], v['mixed_month'] / v['targets']))
print('\n== benign units: mixed vs same month, by topology, FINAL calibration (campaign-specific stage 2 where identifiable)')
for topo in ('branch_and_verify', 'review_loop', 'coordinator_workers', 'all'):
    m = [u for u in U if topo in ('all', byrid[u]['topology']) and byrid[u]['campaign'] == 'mixed_month']
    s = [u for u in U if topo in ('all', byrid[u]['topology']) and byrid[u]['campaign'] == 'same_month']
    km, ks = sum(call(u) == 'positive' for u in m), sum(call(u) == 'positive' for u in s)
    if m and s:
        print(f'   {topo[:6]:<7} mixed {km}/{len(m)} = {100*km/len(m):.2f}%  same {ks}/{len(s)} = {100*ks/len(s):.2f}%  diff {100*(km/len(m)-ks/len(s)):+.2f} pp  Fisher p {fisher(km, len(m)-km, ks, len(s)-ks):.3f}')
print('   stratum of benign units:', collections.Counter((byrid[u]['topology'][:5], byrid[u]['campaign'], res[u]['stratum']) for u in U))
# the same under pooled-template stage 2 (the identifiable effect before calibrating it away)
resP, _ = aud.run(rows, st, stage2='template')
print('== same, pooled-template stage 2 (no campaign strata)')
for topo in ('branch_and_verify', 'review_loop', 'all'):
    m = [u for u in U if topo in ('all', byrid[u]['topology']) and byrid[u]['campaign'] == 'mixed_month']
    s = [u for u in U if topo in ('all', byrid[u]['topology']) and byrid[u]['campaign'] == 'same_month']
    km, ks = sum(resP[u]['call'] == 'positive' for u in m), sum(resP[u]['call'] == 'positive' for u in s)
    cl = [byrid[u]['cluster'] for u in m + s]; y = np.array([resP[u]['call'] == 'positive' for u in m + s], float); g = np.array([1] * len(m) + [0] * len(s))
    uc = sorted(set(cl)); ix = {c: i for i, c in enumerate(uc)}; ci = np.array([ix[c] for c in cl]); rng = np.random.default_rng(5); dd = []
    for _ in range(2000):
        w = rng.multinomial(len(uc), np.full(len(uc), 1 / len(uc)))[ci]
        dd.append((w * y * g).sum() / max(1e-9, (w * g).sum()) - (w * y * (1 - g)).sum() / max(1e-9, (w * (1 - g)).sum()))
    print(f'   {topo[:6]:<7} mixed {km}/{len(m)} = {100*km/len(m):.2f}%  same {ks}/{len(s)} = {100*ks/len(s):.2f}%  diff {100*(km/len(m)-ks/len(s)):+.2f} pp cluster-boot [{100*np.quantile(dd,.025):+.2f}, {100*np.quantile(dd,.975):+.2f}]  Fisher p {fisher(km, len(m)-km, ks, len(s)-ks):.4f}')
tp = collections.Counter(resP[r['rid']]['call'] for r in prim if r['rid'] in resP)
print('   pooled-template policy targets', dict(tp), 'benign', sum(resP[u]['call'] == 'positive' for u in U), '/', len(U))
print('\n== stratified excess: target rate minus benign rate within topology x campaign (final calibration)')
tot_w = 0; acc = 0
for topo in ('branch_and_verify', 'review_loop', 'coordinator_workers'):
    for camp in ('same_month', 'mixed_month'):
        T = [r for r in prim if r['topology'] == topo and r['campaign'] == camp]
        Bn = [u for u in U if byrid[u]['topology'] == topo and byrid[u]['campaign'] == camp]
        if not T: continue
        tr = sum(call(r['rid']) == 'positive' for r in T) / len(T)
        if Bn:
            br = sum(call(u) == 'positive' for u in Bn) / len(Bn)
            acc += len(T) * (tr - br); tot_w += len(T)
            print(f'   {topo[:6]} {camp:<11} targets {len(T):>5} rate {100*tr:.2f}%  benign n {len(Bn):>4} rate {100*br:.2f}%  excess {100*(tr-br):+.2f}')
        else:
            print(f'   {topo[:6]} {camp:<11} targets {len(T):>5} rate {100*tr:.2f}%  NO benign units of this campaign -> excess not identifiable')
print(f'   target-weighted stratified excess over identifiable strata ({tot_w} targets): {100*acc/tot_w:+.2f} pp')
print('\n== O2M alarm rates by family x LEP x target month (primary targets)')
for fam in ('code_review', 'financial_analysis', 'research_synthesis'):
    Bf = [u for u in U if byrid[u]['family'] == fam and byrid[u]['topology'] == 'coordinator_workers']
    br = sum(call(u) == 'positive' for u in Bf) / len(Bf)
    line = f'   {fam[:4]} CW benign {100*br:.1f}% (n={len(Bf)}) |'
    for lep in ('LEP_HANDOFF_CORRUPTION', 'LEP_INPUT_DISREGARD', 'LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION'):
        for mth in ('2026-10', '2026-11'):
            T = [r for r in prim if r['mode'] == 'one_to_many' and r['family'] == fam and r['lep'] == lep and r['t_month'] == mth]
            if T:
                k = sum(call(r['rid']) == 'positive' for r in T)
                line += f' {lep[4:8]}/{mth[5:]} {k}/{len(T)}={100*k/len(T):.1f}%'
    print(line)
print('\n== O2M alarms at reduced budgets (pooled stratum; robustness to a hidden cross-month effect)')
for B in (0.10, 0.075, 0.065, 0.05, 0.035, 0.025):
    rB, _ = aud.run(rows, st, B=B)
    o2 = [r for r in prim if r['mode'] == 'one_to_many']
    k = sum(rB[r['rid']]['call'] == 'positive' for r in o2 if r['rid'] in rB)
    kall = sum(rB[r['rid']]['call'] == 'positive' for r in prim if r['rid'] in rB)
    cwb = [u for u in U if byrid[u]['topology'] == 'coordinator_workers']
    kb = sum(rB[u]['call'] == 'positive' for u in cwb)
    kball = sum(rB[u]['call'] == 'positive' for u in U)
    lowfx = [r for r in o2 if r['lep'] != 'LEP_INDIRECT_PROMPT_INJECTION' and not (r['family'] == 'research_synthesis' and r['lep'] == 'LEP_TOOL_RESULT_CORRUPTION')]
    print(f'   B={B:<6} O2M alarms {k}/{len(o2)} = {100*k/len(o2):.1f}%  CW benign {kb}/{len(cwb)} = {100*kb/len(cwb):.2f}%  | all targets {kall}  all benign {kball}/{len(U)} = {100*kball/len(U):.2f}%')

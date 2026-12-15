"""Calibration validity: is the benign LOO rate evidence of control?  (G) non-designated benign rows,
(I) repeated split-half benign experiment, (K) campaign configuration composition, (L) delivery wiring."""
import collections, gzip, json, math, pickle, sys, random
import numpy as np
import aud
cache, eng = sys.argv[1], sys.argv[2]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
E = pickle.load(open(eng, 'rb'))
res, U, st = E['res'], E['units'], E['st']
byrid = {r['rid']: r for r in rows}
EX = pickle.load(open('exec_audit.pkl', 'rb'))
def wtype(eid):
    a = EX[eid]
    if a['topology'] != 'coordinator_workers': return 'n/a'
    if a['stages'] and a['stages'][0]['role'] != 'coordinator': return 'workers_first'
    m = {}
    for s in a['stages'][:5]: m.setdefault(s['role'], tuple(sorted(s['dep_roles'])))
    b, y = m.get('specialist_b'), m.get('synthesizer')
    if b == ('coordinator',) and y == ('coordinator',): return 'fanout'
    if b == ('specialist_a',) and y == ('specialist_b',): return 'chain'
    return 'other'
call = lambda rid: res[rid]['call'] if rid in res else 'inadmissible'
def rate(rids):
    c = collections.Counter(call(x) for x in rids)
    n = len(rids); k = c['positive']
    lo, hi = aud.wilson(k, n)
    return f"{k}/{n} = {100*k/max(1,n):.2f}% [{100*lo:.1f},{100*hi:.1f}] unk {c['unknown']} inadm {c['inadmissible']}"
Uset = set(U)
ben = [r for r in rows if r['kind'] == 'benign']
print('== (G) benign rows by designation (LOCO: own cluster never calibrates)')
print('   designated units                         ', rate(U))
nd = [r['rid'] for r in ben if r['rid'] not in Uset and r['refs_shape_matched']]
print('   non-designated, refs shape-matched       ', rate(nd))
nd2 = [r['rid'] for r in ben if r['rid'] not in Uset and not r['refs_shape_matched']]
print('   non-designated, refs NOT shape-matched   ', rate(nd2))
for topo in ('branch_and_verify', 'coordinator_workers', 'review_loop'):
    print(f'   {topo[:6]}: designated', rate([u for u in U if byrid[u]['topology'] == topo]), '| non-designated matched', rate([x for x in nd if byrid[x]['topology'] == topo]),
          '| non-designated unmatched', rate([x for x in nd2 if byrid[x]['topology'] == topo]))
# cluster-level bootstrap CI of the non-designated matched rate
cl = [byrid[x]['cluster'] for x in nd]; y = [call(x) == 'positive' for x in nd]
print('   non-designated matched cluster-boot CI', [round(100 * v, 2) for v in aud.cluster_boot_rate(cl, y, 3000)])
print('\n== (K) month configuration: number of references collected in the same month as the subject')
def nsame(r):
    tm = r.get('target_meta'); rm = r.get('ref_meta') or []
    return sum(1 for m in rm if m and tm and m['month'] == tm['month'])
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
for topo in ('branch_and_verify', 'review_loop', 'coordinator_workers'):
    t = collections.Counter((r['campaign'], nsame(r)) for r in prim if r['topology'] == topo)
    b = collections.Counter((byrid[u]['campaign'], nsame(byrid[u])) for u in U if byrid[u]['topology'] == topo)
    print(f'   {topo[:6]} targets {dict(sorted(t.items()))}')
    print(f'   {topo[:6]} benign units {dict(sorted(b.items()))}')
    for k in (0, 1, 2):
        rb = [u for u in U if byrid[u]['topology'] == topo and nsame(byrid[u]) == k]
        rt = [r['rid'] for r in prim if r['topology'] == topo and nsame(r) == k]
        print(f'      same-month refs={k}: benign units {rate(rb)} | targets {rate(rt)}')
print('   ALL benign frame rows (designated or not), BV+RL, by same-month refs:')
for k in (0, 1, 2):
    rb = [r['rid'] for r in ben if r['topology'] != 'coordinator_workers' and nsame(r) == k and r['refs_shape_matched']]
    print(f'      refs={k}: {rate(rb)}')
print('\n== (L) coordinator-workers delivery wiring (fan-out vs chain), subject vs its two references')
def wcfg(r):
    return (wtype(r['exec_id']), tuple(sorted(wtype(x) for x in r['refs'])))
for name, sel in (('benign designated units', [byrid[u] for u in U if byrid[u]['topology'] == 'coordinator_workers']),
                  ('ALL benign CW rows, refs shape-matched', [r for r in ben if r['topology'] == 'coordinator_workers' and r['refs_shape_matched']]),
                  ('O2M targets Oct', [r for r in prim if r['mode'] == 'one_to_many' and r['t_month'] == '2026-10']),
                  ('O2M targets Nov', [r for r in prim if r['mode'] == 'one_to_many' and r['t_month'] == '2026-11']),
                  ('CW single-origin targets', [r for r in prim if r['topology'] == 'coordinator_workers' and r['mode'] == 'single_origin'])):
    t = collections.defaultdict(list)
    for r in sel: t[wcfg(r)].append(r['rid'])
    print('  ', name, 'n', len(sel))
    for k in sorted(t, key=lambda k: -len(t[k])):
        if len(t[k]) >= 15: print(f'       subject={k[0]:<13} refs={k[1]}: {rate(t[k])}')
print('\n   O2M targets by LEP x reference wiring (references both fan-out vs both chain)')
for fam in ('code_review', 'financial_analysis', 'research_synthesis'):
    for lep in ('LEP_HANDOFF_CORRUPTION', 'LEP_INPUT_DISREGARD', 'LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION'):
        o = []
        for rw in (('fanout', 'fanout'), ('chain', 'chain')):
            rr = [r['rid'] for r in prim if r['mode'] == 'one_to_many' and r['family'] == fam and r['lep'] == lep and wcfg(r)[1] == rw]
            o.append(f"{rw[0]}: {rate(rr)}")
        print(f'      {fam[:4]} {lep[4:14]:<10} ' + ' | '.join(o))
print('\n== (I) repeated split-half benign experiment (calibrate on half the clusters, test the other half as targets)')
urows = [byrid[u] for u in U]
clusters = sorted({r['cluster'] for r in urows})
stU = {d: {rid: v for rid, v in st[d].items() if rid in Uset} for d in aud.DIMS}
rng = random.Random(20261201)
for stage2, B in (('final', 0.10), ('template', 0.10), ('final', 0.05), ('final', 0.15)):
    rates, rates_ev, unk = [], [], []
    for it in range(120):
        A = set(rng.sample(clusters, len(clusters) // 2))
        s1 = aud.Stage1(urows, stU, unit_ok=lambda r: r['cluster'] in A)
        out, _ = aud.run(urows, stU, B=B, stage2=stage2, s1=s1)
        test = [r['rid'] for r in urows if r['cluster'] not in A]
        c = collections.Counter(out[x]['call'] for x in test)
        rates.append(c['positive'] / len(test)); unk.append(c['unknown'] / len(test))
        rates_ev.append(c['positive'] / max(1, len(test) - c['unknown']))
    print(f"   stage2={stage2:<9} B={B}: held-out benign alarm rate mean {100*np.mean(rates):.2f}% (sd {100*np.std(rates):.2f}, max {100*np.max(rates):.2f}); "
          f"evaluable-only mean {100*np.mean(rates_ev):.2f}% (max {100*np.max(rates_ev):.2f}); unknown share {100*np.mean(unk):.1f}%")

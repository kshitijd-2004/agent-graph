"""Campaign policies side by side (auditor's engine): strict same-month, adopted, and a delivery-wiring-compatible
variant (coordinator-workers comparisons admissible only when subject and both references share the fan-out / chain wiring)."""
import collections, json, pickle, sys
import numpy as np
import aud
cache, tables_p, PKG = sys.argv[1:4]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
tables = pickle.load(open(tables_p, 'rb'))
adm = np.load(f'{cache}/admissibility.npz')['admissible']
byrid = {r['rid']: r for r in rows}
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
EX = pickle.load(open('exec_audit.pkl', 'rb'))
def wt(eid):
    a = EX[eid]
    if a['topology'] != 'coordinator_workers': return 'n/a'
    if a['stages'] and a['stages'][0]['role'] != 'coordinator': return 'workers_first'
    m = {}
    for s in a['stages'][:5]: m.setdefault(s['role'], tuple(sorted(s['dep_roles'])))
    return 'fanout' if m.get('specialist_b') == ('coordinator',) else 'chain' if m.get('specialist_b') == ('specialist_a',) else 'other'
wire_ok = np.array([len({wt(r['exec_id'])} | {wt(x) for x in r['refs']}) == 1 for r in rows])
ctl = json.load(open(PKG + '/out/controls.json')); rid_of = {r['trace_id']: r['rid'] for r in prim}
def report(name, R, s1):
    units = s1.unit_rids()
    c = collections.Counter(R[r['rid']]['call'] if r['rid'] in R else 'unknown' for r in prim)
    kb = sum(R[u]['call'] == 'positive' for u in units)
    o2 = [r for r in prim if r['mode'] == 'one_to_many']
    co = collections.Counter(R[r['rid']]['call'] if r['rid'] in R else 'unknown' for r in o2)
    ci = aud.cluster_boot_diff([r['cluster'] for r in prim], [(R[r['rid']]['call'] if r['rid'] in R else 'unknown') == 'positive' for r in prim],
                               [byrid[u]['cluster'] for u in units], [R[u]['call'] == 'positive' for u in units], 2000)
    ev = [r for r in prim if (R[r['rid']]['call'] if r['rid'] in R else 'unknown') != 'unknown']
    tr_ev = c['positive'] / max(1, len(ev))
    obj = []
    for nm in ('fin_adoption', 'code_ipi_echo', 'res_ipi_verdict'):
        v = ctl[nm]; dims = v.get('dims_m2d') if nm == 'fin_adoption' else v.get('dims')
        obj.append(sum(any(R.get(rid_of[t], {'dims': {}})['dims'].get(d, {}).get('call') == 'positive' for d in dims.get(t, ())) for t in v['ids'] if t in rid_of))
    print(f"{name:<58} alarms {c['positive']:>5} neg {c['negative']:>6} unk {c['unknown'] + 87:>5} | benign {kb}/{len(units)} = {100*kb/len(units):.2f}% | excess {100*(c['positive']/len(prim) - kb/len(units)):+.2f} [{100*ci[0]:+.1f},{100*ci[1]:+.1f}]"
          f" | among evaluable targets {100*tr_ev:.1f}% | O2M alarms {co['positive']} unk {co['unknown']} of {len(o2)} | controls {obj}")
st_all = aud.build_stat(rows, tables, None)
st_adm = aud.build_stat(rows, tables, adm)
st_wire = aud.build_stat(rows, tables, adm & wire_ok)
R, s1 = aud.run(rows, st_all, stage2='template_campaign'); report('strict same-month (stage 2 per template x month stratum)', R, s1)
R, s1 = aud.run(rows, st_adm); report('ADOPTED: configuration-compatible, campaign-specific where identifiable', R, s1)
R, s1 = aud.run(rows, st_adm, stage2='template'); report('configuration-compatible, pooled months', R, s1)
R, s1 = aud.run(rows, st_wire); report('adopted + delivery-wiring-compatible (CW)', R, s1)
print('rows excluded by the wiring criterion: primary targets', sum(1 for r in prim if adm[r['rid']] and not wire_ok[r['rid']]), '| of which O2M', sum(1 for r in prim if adm[r['rid']] and not wire_ok[r['rid']] and r['mode'] == 'one_to_many'))

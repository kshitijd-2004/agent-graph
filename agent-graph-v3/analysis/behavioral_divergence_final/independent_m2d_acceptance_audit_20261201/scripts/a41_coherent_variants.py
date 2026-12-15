"""Recalibrated alternatives to the published aggregation, and the cross-pair localization statistics."""
import collections, gzip, json, math, pickle, sys
import numpy as np
import aud
cache, eng, tables_p, PKG = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
tables = pickle.load(open(tables_p, 'rb'))
adm = np.load(f'{cache}/admissibility.npz')['admissible']
E = pickle.load(open(eng, 'rb'))
res0, U0 = E['res'], E['units']
byrid = {r['rid']: r for r in rows}
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
ctl = json.load(open(PKG + '/out/controls.json'))
rid_of = {r['trace_id']: r['rid'] for r in prim}
def summarize(R, s1, name):
    units = s1.unit_rids()
    c = collections.Counter(R[r['rid']]['call'] if r['rid'] in R else 'unknown' for r in prim)
    kb = sum(R[u]['call'] == 'positive' for u in units)
    o = []
    for nm in ('fin_adoption', 'code_ipi_echo', 'res_ipi_verdict'):
        v = ctl[nm]; dims = v.get('dims_m2d') if nm == 'fin_adoption' else v.get('dims')
        ids = [t for t in v['ids'] if t in rid_of]
        o.append(sum(any(R.get(rid_of[t], {'dims': {}})['dims'].get(d, {}).get('call') == 'positive' for d in dims.get(t, ())) for t in ids))
    same = sum((R[r['rid']]['call'] if r['rid'] in R else 'unknown') == (res0[r['rid']]['call'] if r['rid'] in res0 else 'unknown') for r in prim)
    both = sum(1 for r in prim if r['rid'] in R and r['rid'] in res0 and R[r['rid']]['call'] == 'positive' and res0[r['rid']]['call'] == 'positive')
    print(f"   {name:<52} alarms {c['positive']:>5} unk {c['unknown']:>4} benign {kb}/{len(units)} = {100*kb/len(units):.2f}% controls(payload dim) fin {o[0]}/414 code {o[1]}/353 res {o[2]}/308 | same call as published {same}/16680, alarm overlap {both}")
    return R
for name, kw in (('published: min-ref of max-cp + tie-breakers, gate', dict()),
                 ('checkpoint-coherent (max-cp of min-ref) + tie-breakers, gate', dict(variant='cp_coherent')),
                 ('slot-coherent only (slots contradicting both refs)', dict(variant='joint', gate=False)),
                 ('published without gate', dict(gate=False)),
                 ('primary contradiction count only (no tie-breakers), gate', dict(variant='contra'))):
    st = aud.build_stat(rows, tables, adm, **kw)
    R, s1 = aud.run(rows, st)
    summarize(R, s1, name)
# ---- cross-pair localization statistics as published (earliest witness at the alarm level, earliest observed discrepancy)
pos = {}
with gzip.open(f'{cache}/units.jsonl.gz', 'rt') as fh:
    for line in fh:
        g = json.loads(line)
        for eid, rec in g['records'].items():
            pos[eid] = {k: cp['pos'] for k, cp in rec['checkpoints'].items()}
sub = collections.defaultdict(dict)
for r in rows:
    if r['kind'] == 'target' and not r.get('collision_extra'): sub[r['subset']][r['trace_id']] = r['rid']
def loc(rid, d):
    r = byrid[rid]; tab = tables[rid][d]
    keys = sorted(tab, key=lambda k: pos[r['exec_id']].get(k, 0))
    C = {k: [tab[k][0][1] if tab[k][0][0] else 0, tab[k][1][1] if tab[k][1][0] else 0] for k in keys}
    v = min(max(x[0] for x in C.values()), max(x[1] for x in C.values()))
    both = next((k for k in keys if C[k][0] >= max(v, 1) and C[k][1] >= max(v, 1)), None)
    obs = next((k for k in keys if C[k][0] >= 1 and C[k][1] >= 1), None)
    return both, obs
out = collections.Counter()
for t in sorted(set(sub['01']) & set(sub['02']) & set(sub['12'])):
    for a, b in (('01', '02'), ('01', '12'), ('02', '12')):
        ra, rb = sub[a][t], sub[b][t]
        for d in aud.TYPED:
            if res0.get(ra, {'dims': {}})['dims'].get(d, {}).get('call') == 'positive' and res0.get(rb, {'dims': {}})['dims'].get(d, {}).get('call') == 'positive':
                wa, oa = loc(ra, d); wb, ob = loc(rb, d)
                out['jointly_alarmed'] += 1; out['same_earliest_witness'] += wa == wb; out['same_earliest_observed'] += oa == ob
                out['witness_equals_observed'] += wa == oa; out['no_alarm_level_checkpoint'] += wa is None
                multi = len(tables[ra][d]) >= 2
                out['multi_cp'] += multi; out['multi_cp_same_witness'] += multi and wa == wb
n = out['jointly_alarmed']
print('cross-pair localization:', dict(out))
print(f"   same earliest witness {100*out['same_earliest_witness']/n:.1f}%  same earliest observed {100*out['same_earliest_observed']/n:.1f}%  coincide {100*out['witness_equals_observed']/n:.1f}%  none {out['no_alarm_level_checkpoint']}")
print(f"   restricted to dimensions with >= 2 scored checkpoints (where localization is not trivial): n {out['multi_cp']}  same earliest witness {100*out['multi_cp_same_witness']/max(1,out['multi_cp']):.1f}%")
k1 = collections.Counter(len(tables[r['rid']][d]) for r in prim if r['rid'] in res0 for d in aud.TYPED if res0[r['rid']]['dims'].get(d, {}).get('call') == 'positive')
print('scored checkpoints per alarmed typed dimension (primary pair):', dict(sorted(k1.items())))

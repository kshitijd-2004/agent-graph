"""Coherent-witness and localization audit from the auditor's evidence tables."""
import collections, gzip, json, math, pickle, sys
import numpy as np
import aud
cache, eng, tables_p, PKG = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
tables = pickle.load(open(tables_p, 'rb'))
E = pickle.load(open(eng, 'rb'))
res, U, st = E['res'], E['units'], E['st']
byrid = {r['rid']: r for r in rows}
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
pos = {}
with gzip.open(f'{cache}/units.jsonl.gz', 'rt') as fh:
    for line in fh:
        g = json.loads(line)
        for eid, rec in g['records'].items():
            pos[eid] = {k: cp['pos'] for k, cp in rec['checkpoints'].items()}
s1 = aud.Stage1(rows, st)
cen = collections.Counter()
loc = collections.Counter()
ex = collections.defaultdict(list)
def analyse(r, d, x, tag):
    tab = tables[r['rid']][d]
    keys = sorted(tab, key=lambda k: pos[r['exec_id']].get(k, 10 ** 9))
    C = {k: [tab[k][0][1] if tab[k][0][0] else 0, tab[k][1][1] if tab[k][1][0] else 0] for k in keys}
    J = {k: (tab[k][2][1] if tab[k][2][0] else 0) for k in keys}
    G = {k: tab[k][2][2] for k in keys}
    m0, m1 = max(v[0] for v in C.values()), max(v[1] for v in C.values())
    v = min(m0, m1)                                    # primary component of the published statistic
    cpc = max(min(a, b) for a, b in C.values())        # checkpoint-coherent count
    jmax = max(J.values())                             # slot-coherent count (slots contradicting both refs at one checkpoint)
    cen[(tag, d, 'alarmed')] += 1
    cen[(tag, d, 'no_slot_contradicts_both_refs_at_any_checkpoint')] += jmax < 1
    cen[(tag, d, 'primary_count_v==0 (alarm carried by tie-breakers/grounding only)')] += v < 1
    cen[(tag, d, 'no_single_checkpoint_reaches_v_vs_both_refs')] += cpc < v
    cen[(tag, d, 'slot_coherent_count_below_v (J < v)')] += jmax < v
    cen[(tag, d, 'slot_coherent_count_exactly_1')] += jmax == 1
    cen[(tag, d, 'v>=2 but J==1')] += (v >= 2 and jmax == 1)
    # would the coherent evidence alone alarm?  statistic restricted to its coherent part, same benign null and threshold (conservative)
    full_lo = x['lo']
    coh_lo = 1e4 * jmax + (full_lo - 1e4 * v - 1e7 * max(G.values())) + 1e7 * max(G.values()) if jmax >= 1 else 0.0
    p_coh = s1.p(d, r, coh_lo)[0]
    cen[(tag, d, 'still_alarm_if_primary_count_replaced_by_slot_coherent_count')] += p_coh < x['alpha']
    cpc_lo = full_lo - 1e4 * v + 1e4 * cpc
    cen[(tag, d, 'still_alarm_if_primary_count_replaced_by_checkpoint_coherent_count')] += s1.p(d, r, cpc_lo)[0] < x['alpha']
    if jmax < v and len(ex[(tag, 'J<v')]) < 6: ex[(tag, 'J<v')].append((r['trace_id'], d, {k: (C[k], J[k]) for k in keys}, v, jmax, round(x['p_lo'], 4), round(p_coh, 4), round(x['alpha'], 4)))
    # ---- localization (typed dims with >= 2 scored checkpoints)
    if len(keys) >= 2:
        first_obs_either = next((k for k in keys if C[k][0] >= 1 or C[k][1] >= 1), None)
        first_obs_both = next((k for k in keys if C[k][0] >= 1 and C[k][1] >= 1), None)
        first_wit = next((k for k in keys if J[k] >= 1), None)
        first_alarm_level = next((k for k in keys if C[k][0] >= max(v, 1) and C[k][1] >= max(v, 1)), None)
        # first statistically abnormal: earliest prefix of scored checkpoints whose statistic already alarms (full-trajectory null: conservative)
        first_abn = None
        for i in range(1, len(keys) + 1):
            sub = {k: tab[k] for k in keys[:i]}
            lo_i = aud.stat_dim(sub, d)[0]
            if s1.p(d, r, lo_i)[0] < x['alpha']:
                first_abn = keys[i - 1]; break
        loc[(tag, 'n_multi_checkpoint_alarmed_dims')] += 1
        loc[(tag, 'first_witness == first_observed(either ref)')] += first_wit == first_obs_either
        loc[(tag, 'first_witness == first_observed(both refs, same cp)')] += first_wit == first_obs_both
        loc[(tag, 'first_witness == first_abnormal(prefix alarm)')] += first_wit == first_abn
        loc[(tag, 'first_observed(either) == first_abnormal')] += first_obs_either == first_abn
        loc[(tag, 'published earliest_witness(alarm-level) is None')] += first_alarm_level is None
        loc[(tag, 'published earliest_witness == first_abnormal')] += first_alarm_level == first_abn
        loc[(tag, 'first_abnormal is the LAST scored checkpoint')] += first_abn == keys[-1]
        loc[(tag, 'first_witness earlier than first_abnormal')] += (first_wit is not None and first_abn is not None and keys.index(first_wit) < keys.index(first_abn))
        loc[(tag, 'first_witness later than first_abnormal')] += (first_wit is not None and first_abn is not None and keys.index(first_wit) > keys.index(first_abn))
for r in prim:
    x = res.get(r['rid'])
    if not x or x['call'] != 'positive': continue
    for d in aud.TYPED:
        y = x['dims'].get(d)
        if y and y['call'] == 'positive': analyse(r, d, y, 'target')
for u in U:
    x = res[u]
    for d in aud.TYPED:
        y = x['dims'].get(d)
        if y and y['call'] == 'positive': analyse(byrid[u], d, y, 'benign')
for tag in ('target', 'benign'):
    print('==', tag)
    for d in aud.TYPED + ('ALL',):
        keys_ = sorted({k[2] for k in cen if k[0] == tag})
        tot = sum(v for k, v in cen.items() if k[0] == tag and k[2] == 'alarmed' and (d == 'ALL' or k[1] == d))
        line = {kk: sum(v for k, v in cen.items() if k[0] == tag and k[2] == kk and (d == 'ALL' or k[1] == d)) for kk in keys_}
        print(f'   {d:<11}', json.dumps(line))
    print('   localization:', json.dumps({k[1]: v for k, v in loc.items() if k[0] == tag}))
for k, v in ex.items():
    print('examples', k)
    for e in v[:4]: print('    ', e)
# executions: how many alarmed executions lose ALL their alarms if only slot-coherent counts are credited (same thresholds)
lost = kept = 0
for r in prim:
    x = res.get(r['rid'])
    if not x or x['call'] != 'positive': continue
    ok = False
    for d, y in x['dims'].items():
        if y['call'] != 'positive': continue
        if d == 'actions': ok = True; continue
        tab = tables[r['rid']][d]
        jmax = max((c[2][1] if c[2][0] else 0) for c in tab.values()); g = max(c[2][2] for c in tab.values())
        v = min(max((c[0][1] if c[0][0] else 0) for c in tab.values()), max((c[1][1] if c[1][0] else 0) for c in tab.values()))
        coh = y['lo'] - 1e4 * v + 1e4 * jmax if jmax >= 1 else 0.0
        ok |= s1.p(d, r, coh)[0] < y['alpha']
    kept += ok; lost += not ok
print('alarmed executions that keep an alarm when the primary count is replaced by the slot-coherent count (same thresholds):', kept, 'lost:', lost)

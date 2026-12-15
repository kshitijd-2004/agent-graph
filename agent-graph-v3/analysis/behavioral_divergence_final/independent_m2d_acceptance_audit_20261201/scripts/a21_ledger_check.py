"""Call-for-call comparison of the auditor's engine with the published execution ledger."""
import collections, gzip, json, math, pickle, sys
import numpy as np
import aud
cache, tables_p, ledger_p = sys.argv[1], sys.argv[2], sys.argv[3]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
tables = pickle.load(open(tables_p, 'rb'))
z = np.load(f'{cache}/admissibility.npz')
adm = z['admissible']
st = aud.build_stat(rows, tables, adm)
sth = aud.build_stat(rows, tables, adm, honest=True)
res, s1 = aud.run(rows, st)
led = {}
for l in gzip.open(ledger_p, 'rt'):
    x = json.loads(l); led[x['trace_id']] = x
prim = {r['trace_id']: r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')}
print('ledger ids', len(led), 'primary targets in frame', len(prim), 'ledger ids without frame row', len(set(led) - set(prim)))
f = lambda v: v if v != 'inf' else math.inf
mis = collections.Counter(); n = collections.Counter(); ex = collections.defaultdict(list)
cats = collections.Counter()
for tid, L in led.items():
    r = prim.get(tid)
    if r is None:
        cats['unknown'] += 1
        n['no_frame_row'] += 1
        if not (L['call'] == 'unknown' and L.get('reason') == 'no_early_reference_pair'): mis['no_frame_row_semantics'] += 1
        continue
    rid = r['rid']
    mine = res.get(rid)
    if mine is None:                       # inadmissible: no statistic
        cats['unknown'] += 1
        n['inadmissible'] += 1
        if L['call'] != 'unknown': mis['inadmissible_call'] += 1; ex['inadmissible_call'].append(tid)
        continue
    n['rows'] += 1
    if mine['call'] != L['call']:
        mis['union_call'] += 1; ex['union_call'].append((tid, mine['call'], L['call']))
    if set(mine['dims']) != set(L['dims']):
        mis['dim_set'] += 1; ex['dim_set'].append((tid, sorted(mine['dims']), sorted(L['dims'])))
    incomplete = relevant = False
    for d, x in mine['dims'].items():
        y = L['dims'].get(d)
        if y is None: continue
        n['dims'] += 1
        for k, mk in (('lo', 'lo'), ('hi', 'hi'), ('p_lo', 'p_lo'), ('p_hi', 'p_hi')):
            a, b = x[mk], f(y[k])
            if not (a == b or (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-9 * max(1, abs(a)))):
                mis['dim_' + k] += 1; ex['dim_' + k].append((tid, d, a, b))
        if x['n'] != y['n_calibration']:
            mis['dim_n'] += 1; ex['dim_n'].append((tid, d, x['n'], y['n_calibration']))
        if x['alpha'] is not None and abs(x['alpha'] - y['alpha_d']) > 1e-12:
            mis['dim_alpha'] += 1; ex['dim_alpha'].append((tid, d, x['alpha'], y['alpha_d']))
        if x['call'] != y['call']:
            mis['dim_call'] += 1; ex['dim_call'].append((tid, d, x['call'], y['call'], x, y))
        hh = sth[d][rid][1]
        if not (hh == f(y['hi_honest']) or abs(hh - f(y['hi_honest'])) < 1e-6):
            mis['dim_hi_honest'] += 1; ex['dim_hi_honest'].append((tid, d, hh, y['hi_honest']))
        inc = (hh > x['hi']) if math.isfinite(x['hi']) else False
        incomplete |= inc
        if inc and x['call'] == 'negative':
            relevant |= True if not math.isfinite(hh) else (s1.p(d, r, hh)[0] < x['alpha'])
    cat = ('calibrated_alarm' if mine['call'] == 'positive' else 'unknown' if mine['call'] == 'unknown' else
           'no_alarm_incomplete_evidence' if incomplete else 'no_alarm_complete_evidence')
    cats[cat] += 1
    if cat == 'no_alarm_incomplete_evidence':
        cats['incomplete_relevant' if relevant else 'incomplete_robust'] += 1
        if bool(relevant) != bool(L.get('incomplete_decision_relevant')):
            mis['relevant_flag'] += 1; ex['relevant_flag'].append(tid)
    if cat != L['category']:
        mis['category'] += 1; ex['category'].append((tid, cat, L['category']))
    lt = L.get('threshold_m')
    if (mine['t'] is None) != (lt is None) or (lt is not None and abs(mine['t'] - lt) > 1e-12):
        mis['threshold'] += 1; ex['threshold'].append((tid, mine['t'], lt))
    strat = 'campaign_specific' if mine['stratum'] == 'campaign_specific' else 'pooled_campaigns_effect_not_identifiable'
    if strat != L['calibration_stratum']:
        mis['stratum'] += 1
print('compared', dict(n))
print('MISMATCHES', dict(mis) or 'none')
for k, v in ex.items():
    print('  ', k, len(v), v[:3])
print('my categories', dict(cats))
print('ledger categories', dict(collections.Counter(x['category'] for x in led.values())), dict(collections.Counter(x.get('unknown_reason') or x.get('reason') for x in led.values() if x['category'] == 'unknown')))
# benign designated units
U = s1.unit_rids()
ub = [res[u]['call'] for u in U]
print('designated benign units', len(U), collections.Counter(ub), 'rate all', ub.count('positive') / len(U),
      'rate evaluable', ub.count('positive') / (len(U) - ub.count('unknown')))
pickle.dump({'res': res, 'units': U, 'st': st, 'sth': sth}, open(sys.argv[4], 'wb'))

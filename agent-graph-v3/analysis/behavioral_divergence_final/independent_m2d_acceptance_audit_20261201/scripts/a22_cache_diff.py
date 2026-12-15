"""Do the caches the published numbers were computed from regenerate from the published code?"""
import os
import gzip, json, collections, pickle, hashlib
import numpy as np
# ORIGINAL_PUBLISHED_CACHE: the scratch cache the published numbers were actually computed from (if it still exists);
# otherwise the published-state cache derived by a19_legacy_units.py is compared (then the difference is the rule itself).
OLD = os.environ.get('ORIGINAL_PUBLISHED_CACHE') or (os.environ.get('AUDIT_SCRATCH', '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/f654ec77-cd04-471b-82f8-7d686dfa6fa2/scratchpad') + '/pubstate/m2d_cache')
NEW = os.environ.get('AUDIT_SCRATCH', '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/f654ec77-cd04-471b-82f8-7d686dfa6fa2/scratchpad') + '/m2d_scratch/m2d_cache'
def units(p):
    out = {}
    with gzip.open(p + '/units.jsonl.gz', 'rt') as fh:
        for line in fh:
            g = json.loads(line); out.update(g['records'])
    return out
a, b = units(OLD), units(NEW)
print('comparing', OLD, 'with', NEW)
print('executions', len(a), len(b), 'same ids', set(a) == set(b))
diff = collections.Counter(); ex = {}
n_units = 0
for eid in a:
    ra, rb = a[eid], b[eid]
    for k in set(ra) | set(rb):
        if k == 'checkpoints': continue
        if ra.get(k) != rb.get(k): diff[('record_field', k)] += 1
    if set(ra['checkpoints']) != set(rb['checkpoints']): diff[('checkpoint_keys',)] += 1
    for key in ra['checkpoints']:
        ca, cb = ra['checkpoints'][key], rb['checkpoints'].get(key)
        if cb is None: continue
        for k in set(ca) | set(cb):
            if k in ('units',): continue
            if ca.get(k) != cb.get(k): diff[('cp_field', k)] += 1
        for d in set(ca['units']) | set(cb['units']):
            ua, ub = ca['units'].get(d, {}), cb['units'].get(d, {})
            for s in set(ua) | set(ub):
                n_units += 1
                x, y = ua.get(s), ub.get(s)
                if x != y:
                    fam = s.split(':')[0]
                    kx = (x or {}).get('s', 'absent') + ':' + str((x or {}).get('r', ''))
                    ky = (y or {}).get('s', 'absent') + ':' + str((y or {}).get('r', ''))
                    diff[('unit', ra['family'], d, fam.split('.')[0] if fam.startswith(('art', 'final')) else fam, kx, '->', ky)] += 1
                    ex.setdefault((d, kx, ky), (eid, key, s, x, y))
print('units compared', n_units)
for k, v in sorted(diff.items(), key=lambda kv: -kv[1])[:40]: print('  ', v, k)
for k, v in list(ex.items())[:6]: print('  example', k, json.dumps(v)[:500])
fa, fb = pickle.load(open(OLD + '/frame.pkl', 'rb')), pickle.load(open(NEW + '/frame.pkl', 'rb'))
print('frame rows', len(fa['rows']), len(fb['rows']), 'identical', fa['rows'] == fb['rows'])
za, zb = np.load(OLD + '/bank_m2d.npz'), np.load(NEW + '/bank_m2d.npz')
for k in za.files:
    x, y = za[k], zb[k]
    same = x.shape == y.shape and bool((x == y).all())
    if not same:
        print('bank array differs', k, x.shape, y.shape, int((x != y).sum()) if x.shape == y.shape else '')
print('bank identical' if all(za[k].shape == zb[k].shape and (za[k] == zb[k]).all() for k in za.files) else 'bank DIFFERS')
if za['r_rel'].shape == zb['r_rel'].shape:
    m = za['r_rel'] != zb['r_rel']
    print('r_rel changes', collections.Counter(zip(za['r_rel'][m].tolist(), zb['r_rel'][m].tolist())))
    grp = za['r_grp'][m]
    print('groups of changed records', collections.Counter(grp.tolist()).most_common(12))
    rid = za['c_rid'][za['r_cell'][m]]
    print('rows affected', len(set(rid.tolist())))
for nm in ('bank_repro.npz', 'bank_repro_artfix.npz'):
    xa, xb = np.load(OLD + '/' + nm), np.load(NEW + '/' + nm)
    print(nm, 'identical', all(xa[k].shape == xb[k].shape and (xa[k] == xb[k]).all() for k in xa.files))

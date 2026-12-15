"""Missing evidence: where unavailable (na) slots come from, and whether missingness is differential between
benign pseudo-targets and perturbed targets (subject side and reference side), by family / dimension / LEP /
campaign / topology.  Unit-level pass over the typed units of primary targets and designated benign units."""
import collections, gzip, json, math, pickle, sys
from multiprocessing import Pool
import aud, a20_stat as ST
cache, eng, outp = sys.argv[1], sys.argv[2], sys.argv[3]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
E = pickle.load(open(eng, 'rb'))
res, U = E['res'], set(E['units'])
sel = [r for r in rows if (r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')) or r['rid'] in U]
by = collections.defaultdict(list)
for r in sel: by[r['fixture'] + '__' + r['topology']].append(r)
def work(item):
    group, rws, recs = item
    out = []
    for r in rws:
        T = recs.get(r['exec_id']); R = [recs.get(x) for x in r['refs']]
        o = {'rid': r['rid'], 'dims': {}}
        for dim in aud.TYPED:
            if not (r.get('applicable') or {}).get(dim): continue
            keys = [k for k in r['keys'] if not (dim == 'outcomes' and k != 'final')]
            c = collections.Counter()
            for key in keys:
                Um = ST.umap(T, key, dim); V = [ST.umap(x, key, dim) for x in R]
                if Um is None or any(v is None for v in V) or '<message>' in Um or any('<message>' in v for v in V):
                    c['cell_missing'] += 1; continue
                slots = {s for s in set(Um) | set(V[0]) | set(V[1]) if ST.slot_family(s) in ST.TYPED_FAMS}
                for s in slots:
                    fam = ST.slot_family(s) + ('@art' if s.startswith('art.') else '')
                    c['slots'] += 1
                    u = Um.get(s)
                    if u and u['s'] == 'na':
                        c['subj_na'] += 1; c['subj_na:' + fam + ':' + str(u.get('r', ''))] += 1
                    elif u and u['s'] == 'obs': c['subj_obs'] += 1
                    else: c['subj_ns'] += 1
                    for v in V:
                        w = v.get(s)
                        c['ref_slots'] += 1
                        if w and w['s'] == 'na':
                            c['ref_na'] += 1; c['ref_na:' + fam + ':' + str(w.get('r', ''))] += 1
            o['dims'][dim] = dict(c)
        out.append(o)
    return out
def items():
    with gzip.open(f'{cache}/units.jsonl.gz', 'rt') as fh:
        for line in fh:
            g = json.loads(line)
            if g['group'] in by:
                recs = g['records']
                for rec in recs.values():
                    for cp in rec.get('checkpoints', {}).values(): cp.pop('ev', None)
                yield g['group'], by[g['group']], recs
if __name__ == '__main__':
    allo = {}
    with Pool(32) as pool:
        for part in pool.imap_unordered(work, items(), chunksize=4):
            for o in part: allo[o['rid']] = o['dims']
    pickle.dump(allo, open(outp, 'wb'))
    print('rows', len(allo))

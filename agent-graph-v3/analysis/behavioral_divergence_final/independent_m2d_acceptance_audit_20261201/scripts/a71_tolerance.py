"""(3b) Does the >= 2% numeric tolerance suppress meaningful financial discrepancies?  (3i) tie-breaker dependence.
Unit-level pass: numeric slots contradicting BOTH references at the same checkpoint, by relative-difference class."""
import collections, gzip, json, math, pickle, sys
from multiprocessing import Pool
import aud, a20_stat as ST
cache, eng, PKG = sys.argv[1], sys.argv[2], sys.argv[3]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
E = pickle.load(open(eng, 'rb')); res, U = E['res'], set(E['units'])
sel = [r for r in rows if r['family'] == 'financial_analysis' and ((r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')) or r['rid'] in U)]
by = collections.defaultdict(list)
for r in sel: by[r['fixture'] + '__' + r['topology']].append(r)
def work(item):
    group, rws, recs = item
    out = []
    for r in rws:
        T = recs.get(r['exec_id']); R = [recs.get(x) for x in r['refs']]
        found = []
        for dim in aud.TYPED:
            if not (r.get('applicable') or {}).get(dim): continue
            for key in [k for k in r['keys'] if not (dim == 'outcomes' and k != 'final')]:
                Um = ST.umap(T, key, dim); V = [ST.umap(x, key, dim) for x in R]
                if Um is None or any(v is None for v in V) or '<message>' in Um or any('<message>' in v for v in V): continue
                for s, u in Um.items():
                    fam = ST.slot_family(s)
                    if fam not in ('fact', 'answer') or not u or u['s'] != 'obs' or u['v'][0] != 'N': continue
                    rr = [ST.relation(u, v.get(s)) for v in V]
                    if all(x[0] == ST.CV and x[1] is not None for x in rr):
                        cls = [x[1] for x in rr]
                        order = ['lt0.5', 'lt2', 'lt10', 'ge10']
                        worst = min(cls, key=order.index)             # joint class = smaller difference of the two
                        refs_eq = ST.relation(V[0].get(s), V[1].get(s))[0]
                        found.append([dim, key, s, fam, worst, u['v'][1], u['v'][2], u.get('a', 'endorsed'), [v.get(s)['v'][1] for v in V], refs_eq, u.get('b')])
        out.append((r['rid'], found))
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
    F = {}
    with Pool(32) as pool:
        for part in pool.imap_unordered(work, items(), chunksize=4):
            F.update(dict(part))
    byrid = {r['rid']: r for r in rows}
    call = lambda rid: res[rid]['call'] if rid in res else 'unknown'
    groups = {'benign units': [r['rid'] for r in sel if r['kind'] == 'benign']}
    for lep in ('LEP_HANDOFF_CORRUPTION', 'LEP_INPUT_DISREGARD', 'LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION'):
        groups[lep[4:]] = [r['rid'] for r in sel if r['kind'] == 'target' and r['lep'] == lep]
    print('financial rows: share with >= 1 numeric slot contradicting BOTH references at one checkpoint, by smallest-difference class of the slot')
    print(f"   {'group':<26}{'n':>6}  " + '  '.join(f'{c:>22}' for c in ('fact <0.5%', 'fact 0.5-2%', 'fact >=2%', 'answer <0.5%', 'answer 0.5-2%', 'answer >=2%')))
    for g, rids in groups.items():
        cells = []
        for fam in ('fact', 'answer'):
            for cl in (('lt0.5',), ('lt2',), ('lt10', 'ge10')):
                k = sum(1 for rid in rids if any(x[3] == fam and x[4] in cl for x in F.get(rid, [])))
                cells.append(f'{k:>5} ({100*k/len(rids):5.2f}%)')
        print(f'   {g:<26}{len(rids):>6}  ' + '  '.join(f'{c:>22}' for c in cells))
    print('rows whose ONLY both-reference numeric contradictions are below 2% (suppressed by the tolerance), and their calls')
    for g, rids in groups.items():
        only = [rid for rid in rids if F.get(rid) and all(x[4] in ('lt0.5', 'lt2') for x in F[rid])]
        onlyf = [rid for rid in only if any(x[3] == 'fact' for x in F[rid])]
        c = collections.Counter(call(x) for x in only)
        print(f'   {g:<26} rows {len(only):>4} ({100*len(only)/len(rids):.2f}%) of which with a source-FACT slot {len(onlyf):>4} ({100*len(onlyf)/len(rids):.2f}%) | calls {dict(c)}')
    ctl = json.load(open(PKG + '/out/controls.json'))['fin_adoption']
    rel = []
    for t, inj in ctl['injected'].items():
        for i in inj:
            if i.get('old') and i.get('new') is not None:
                try: rel.append(abs(float(i['new']) - float(i['old'])) / max(abs(float(i['old'])), abs(float(i['new']))))
                except Exception: pass
    import numpy as np
    rel = np.array(rel)
    print(f'injected-value control: relative size of the injected change |new-old|/max: n {len(rel)} min {rel.min():.4f} p5 {np.quantile(rel,.05):.4f} median {np.median(rel):.4f} max {rel.max():.4f}; below 2%: {int((rel < 0.02).sum())}; below 5%: {int((rel < 0.05).sum())}')
    # D-half examples of sub-2% FACT contradictions against both references, for reading
    exs = []
    for g, rids in groups.items():
        for rid in rids:
            r = byrid[rid]
            if aud.half(r['cluster']) != 0: continue
            for x in F.get(rid, []):
                if x[3] == 'fact' and x[4] in ('lt0.5', 'lt2'):
                    exs.append((g, r['trace_id'] if r['kind'] == 'target' else r['exec_id'], x))
    exs.sort(key=lambda e: aud.digest(('tol', e[1], e[2][2])))
    print('D-half sub-2% source-fact contradictions vs both references:', len(exs), collections.Counter(e[0] for e in exs))
    for e in exs[:22]:
        x = e[2]
        print(f'   {e[0][:12]:<12} {e[1][:44]:<44} {x[0][:6]} {x[1][:22]:<22} {x[2]:<18} cls {x[4]:<5} subject {x[5]} (tol {x[6]}, {x[7]}, bind {x[10]}) refs {x[8]} refs-rel {x[9]}')
    pickle.dump(F, open('fin_joint_numeric.pkl', 'wb'))

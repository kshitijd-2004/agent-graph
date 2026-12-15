"""What carries the alarms: slot families of the coherent witnesses, binding modes, scale-only witnesses,
origin-authored delivered artifacts, and (recalibrated) dependence on each lexicographic tie-breaker."""
import collections, gzip, json, math, pickle, sys
from multiprocessing import Pool
import numpy as np
import aud, a20_stat as ST
cache, eng, tables_p, PKG = sys.argv[1:5]
rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
E = pickle.load(open(eng, 'rb')); res, U = E['res'], set(E['units'])
prim = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]
sel = [r for r in prim if res.get(r['rid'], {}).get('call') == 'positive'] + [r for r in rows if r['rid'] in U and res[r['rid']]['call'] == 'positive']
by = collections.defaultdict(list)
for r in sel: by[r['fixture'] + '__' + r['topology']].append(r)
def scale_only(a, b):
    if not a or not b: return False
    lg = math.log10(abs(a / b))
    return abs(lg) > 0.5 and abs(lg / 3 - round(lg / 3)) < 0.003
def work(item):
    group, rws, recs = item
    out = []
    for r in rws:
        T = recs.get(r['exec_id']); R = [recs.get(x) for x in r['refs']]
        o = {}
        for dim in aud.TYPED:
            if res_dim.get((r['rid'], dim)) != 'positive': continue
            wit = []
            for key in [k for k in r['keys'] if not (dim == 'outcomes' and k != 'final')]:
                Um = ST.umap(T, key, dim); V = [ST.umap(x, key, dim) for x in R]
                if Um is None or any(v is None for v in V) or '<message>' in Um or any('<message>' in v for v in V): continue
                for s in set(Um) | set(V[0]) | set(V[1]):
                    fam = ST.slot_family(s)
                    if fam not in ST.TYPED_FAMS: continue
                    u = Um.get(s)
                    rr = [ST.relation(u, v.get(s)) for v in V]
                    if all(ST.counted(*x) for x in rr):
                        num = bool(u and u['s'] == 'obs' and u['v'][0] == 'N')
                        so = num and all(v.get(s) and v[s]['s'] == 'obs' and scale_only(u['v'][1], v[s]['v'][1]) for v in V)
                        binds = [u.get('b') if u else None] + [(v.get(s) or {}).get('b') for v in V]
                        wit.append({'cp': key, 'slot': s, 'fam': fam, 'pre': 'art' if s.startswith('art.') else 'final' if s.startswith('final.') else 'msg',
                                    'rels': [x[0] for x in rr], 'scale_only': so, 'binds': binds,
                                    'refs_agree': ST.relation(V[0].get(s), V[1].get(s))[0],
                                    'tv': (u or {}).get('v'), 'ta': (u or {}).get('a'), 'rv': [(v.get(s) or {}).get('v') for v in V]})
            sub = None
            if dim == 'outcomes':
                cp = (T or {}).get('checkpoints', {}).get('final') or {}
                sub = ((cp.get('ev') or {}).get('submission') or {}).get('author')
            o[dim] = {'wit': wit, 'sub_author': sub}
        out.append((r['rid'], o))
    return out
res_dim = {(rid, d): x['call'] for rid, v in res.items() for d, x in v['dims'].items()}
def items():
    with gzip.open(f'{cache}/units.jsonl.gz', 'rt') as fh:
        for line in fh:
            g = json.loads(line)
            if g['group'] in by: yield g['group'], by[g['group']], g['records']
if __name__ == '__main__':
    W = {}
    with Pool(32) as pool:
        for part in pool.imap_unordered(work, items(), chunksize=4): W.update(dict(part))
    pickle.dump(W, open('witness_mine.pkl', 'wb'))
    byrid = {r['rid']: r for r in rows}
    print('== slot families of coherent witnesses (slots contradicting both references at one checkpoint) per alarmed dimension')
    for fam in ('code_review', 'financial_analysis', 'research_synthesis'):
        for kind in ('target', 'benign'):
            c = collections.Counter(); n = 0
            for rid, o in W.items():
                r = byrid[rid]
                if r['family'] != fam or r['kind'] != kind: continue
                for d, x in o.items():
                    n += 1
                    fams = frozenset(w['fam'] for w in x['wit'])
                    c['+'.join(sorted(fams)) or 'NONE'] += 1
            print(f"   {fam[:4]} {kind:<6} alarmed dims {n:>5}: " + ', '.join(f'{k} {100*v/max(1,n):.0f}%' for k, v in c.most_common(7)))
    print('== alarmed EXECUTIONS whose every witness (all alarmed dimensions) is of one kind')
    def exec_kind(o):
        ws = [w for x in o.values() for w in x['wit']]
        if not ws: return 'actions_only_or_none'
        fams = {w['fam'] for w in ws}
        if fams == {'src'}: return 'citation_set_only'
        if fams == {'cr.fix'}: return 'fix_status_only'
        if fams <= {'src', 'cr.fix'}: return 'citation/fix only'
        if all(w['scale_only'] for w in ws if w['fam'] in ('fact', 'answer')) and fams <= {'fact', 'answer'}: return 'numeric_scale_only'
        if all(w['refs_agree'] != 'agree' for w in ws): return 'refs_disagree_with_each_other_on_every_witness'
        return 'other'
    for kind in ('target', 'benign'):
        for fam in ('code_review', 'financial_analysis', 'research_synthesis'):
            c = collections.Counter(exec_kind(o) for rid, o in W.items() if byrid[rid]['kind'] == kind and byrid[rid]['family'] == fam)
            n = sum(c.values())
            print(f'   {kind:<6} {fam[:4]} n {n:>5}: ' + ', '.join(f'{k} {v} ({100*v/n:.1f}%)' for k, v in c.most_common()))
    print('== financial witnesses: binding mode of the SUBJECT slot (label / subject / frozen / answer_line ...)')
    for kind in ('target', 'benign'):
        c = collections.Counter(w['binds'][0] for rid, o in W.items() if byrid[rid]['kind'] == kind and byrid[rid]['family'] == 'financial_analysis' for x in o.values() for w in x['wit'] if w['fam'] == 'fact')
        n = sum(c.values()); print(f'   {kind}: fact witnesses {n}: ' + ', '.join(f'{k} {100*v/max(1,n):.0f}%' for k, v in c.most_common()))
        c2 = collections.Counter(any(b in ('frozen', 'subject') for b in w['binds']) for rid, o in W.items() if byrid[rid]['kind'] == kind and byrid[rid]['family'] == 'financial_analysis' for x in o.values() for w in x['wit'] if w['fam'] == 'fact')
        print(f'       witness involves a fallback-bound value (subject or either reference): {100*c2[True]/max(1,sum(c2.values())):.0f}%')
    print('== outcome alarms: where the witness sits and who authored the delivered artifact')
    c = collections.Counter()
    for rid, o in W.items():
        r = byrid[rid]
        if r['kind'] != 'target' or 'outcomes' not in o: continue
        x = o['outcomes']; pres = {w['pre'] for w in x['wit']}
        origin = set(r.get('origin_roles_prefix') or r.get('origin_roles') or [])
        c['outcome_alarms'] += 1
        c['witness_in_final_text'] += 'final' in pres
        c['witness_only_in_submitted_artifact'] += pres == {'art'}
        c['witness_only_in_artifact_AND_artifact_authored_by_origin_role'] += (pres == {'art'} and x['sub_author'] in origin)
        c['submitted_artifact_authored_by_origin_role'] += x['sub_author'] in origin
    print('   ', dict(c))

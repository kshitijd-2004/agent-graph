"""Vary only final code/report file scope. All other rank inputs are held fixed."""
from inputs import *
import sys, collections, itertools
from multiprocessing import Pool
sys.path.insert(0,str(SRC/'scripts'))
import exchangeability_rank_test as E
def group(rs):
    cache={}
    result=[]
    for r in rs:
        spec=specs.get(r['fixture'],{})
        feats=[]
        origins=set(r['origin_roles'])
        for t in [r['trace_id']]+r['reference_set'][:3]:
            if t not in cache:
                m=E.Member(t,json.load(open(idx[t])),spec)
                f=E.M()._feat_from_checkpoint_v4(m.full,m.cps['final'],m.fam,spec) if 'final' in m.cps else None
                cache[t]=(m,f)
            feats.append(cache[t])
        exposed=any(origins.intersection(roles) for m,_ in feats[1:] for path,roles in m.full.file_authors.items() if path in m.view.report_files+m.view.code_files)
        both=[]
        counts=[]
        for symmetric in [False,True]:
            arr=[]
            if any(u['key']=='final'  for u in r['usable']) and all(f for _,f in feats):
                for i,(m,f) in enumerate(feats):
                    excluded=origins if symmetric or i==0 else set()
                    for attr in ['code_files','report_files']:
                        setattr(f,attr,[p for p in getattr(m.view,attr) if not excluded.intersection(m.full.file_authors.get(p,[]))])
                ds=[[] for _ in feats]
                for i,j in itertools.combinations(range(4),2):
                    value=E.M().pair_outcomes_v4(feats[i][1],feats[j][1],'code_review')[0]
                    ds[i].append(value)
                    ds[j].append(value)
                arr=[sum(d)/3 for d in ds]
                counts.append([sum(v>0 for v in ds[0]),sum(v>0 for i in range(1,4) for v in ds[i][1:])//2])
            both.append((arr or None) if any(u["key"]=="final" and u["is_cross_agent"] for u in r["usable"]) else None)
        result.append([r['trace_id'],exposed,*both,counts])
    return result
if __name__=='__main__':
    idx=E.L.load_trace_index()
    specs=E.L.load_specs()
    frame={r['target'] for r in rows(OUT/'exchangeability_rank_rows.jsonl') if r['arm']=='lep_k3'}
    groups=collections.defaultdict(list)
    for r in rows(CP/'checkpoint_pairs_v44.jsonl'):
        if r['trace_id'] in frame and r['fam']=='code_review':
            groups[r['fixture']].append(r)
    with Pool(10) as pool:
        results=[x for batch in pool.imap(group,groups.values()) for x in batch]
        save('file_toggle.json',[r[:-1] for r in results])
        save('file_pair_counts.json',{r[0]:r[-1] for r in results})

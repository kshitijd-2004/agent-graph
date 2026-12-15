"""Single-channel feasibility ablation. Restore the already extracted claim-to-paper map
on research final checkpoints, then use exactly the matched-pool design."""
from inputs import *
from multiprocessing import Pool
from collections import Counter
from functools import lru_cache
import sys
sys.path.insert(0,str(SRC/'scripts'))
import exchangeability_rank_test as E
from count_scores import member_counts
@lru_cache(maxsize=128)
def evidence(t):
    tr=json.load(open(idx[t]));view=E.M().authored_view(tr)
    feats=E.M().extract_features_v4(tr,specs[t.split('.')[0]],view)
    return {('ev',k):(True,('CAT','|'.join(sorted(p)))) for k,p in feats.final_supporting_evidence.items()}
def extra(r):
    ids=[r['target']]+r['refs'][:2]
    mp=[evidence(t) for t in ids]
    return r['arm'],r['target'],member_counts(mp)[0][0],bool(mp[0])
if __name__=='__main__':
    from matched_pools import main as calibrate
    import matched_pools
    idx=E.L.load_trace_index();specs=E.L.load_specs()
    selected=(r for r in rows(OUT/'count_score_rows.jsonl') if r['family']=='research_synthesis' and r['arm']!='lep_k3' and r['res']['outcomes']['viol'] is not None)
    with Pool(8) as pool:stats={(a,t):(k,available) for a,t,k,available in pool.imap(extra,selected,chunksize=24)}
    results={}
    def rerows(path):
        for r in rows(path):
            if path.name=='count_score_rows.jsonl':
                if r['family']!='research_synthesis':continue
                k,_=stats.get((r['arm'],r['target']),(0,False))
                if use and k:r['res']['outcomes']['viol'][0]+=k
            yield r
    matched_pools.rows=rerows
    for use in (False,True):
        matched_pools.save=lambda _,out:results.update({str(use):out})
        calibrate()
    save('grounding_probe.json',dict(result=results,available=sum(b for _,b in stats.values()),additional_violations=sum(k>0 for k,b in stats.values()),rows_with_final=len(stats)))

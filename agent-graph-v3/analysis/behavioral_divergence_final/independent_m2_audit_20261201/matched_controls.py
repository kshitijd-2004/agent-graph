"""Reference subset sensitivity and a nonrotating benign challenge on actual LEP masks."""
from inputs import *
from ranks import values,summary
from collections import defaultdict
import sys,itertools,hashlib
from multiprocessing import Pool
sys.path.insert(0,str(SRC/'scripts'))
import exchangeability_rank_test as E
def group(rs):
    cache={};out=[]
    def mem(t):
        if t not in cache:cache[t]=E.Member(t,json.load(open(idx[t])),spec)
        return cache[t]
    challenge=[]
    for r in rs:
        t=r['trace_id'];f=r['fixture'];spec=specs.get(f,{})
        ids=r['reference_set'][:3];keys=[u['key'] for u in r['usable'] if u['is_cross_agent']]
        origins=r['origin_roles'];target=mem(t)
        for i,j in [(0,2),(1,2)]:
            res=E.analyze([target,mem(ids[i]),mem(ids[j])],keys,spec,target.fam,origins)
            v=values(dict(target=t,res=res,arm='lep_k2'),'union','S')
            out.append(('K2_'+str(i)+str(j),f,v))
        candidates=[x for rep,x in sorted(early[f,r['stratum'][1]].items()) if x not in ids]
        if candidates:challenge.append((hashlib.sha256(t.encode()).hexdigest(),r,candidates[0]))
    if challenge:
        _,r,b=min(challenge,key=lambda x:x[0])
        keys=[u['key'] for u in r['usable'] if u['is_cross_agent']]
        ids=r['reference_set'][:3];target=mem(b)
        res=E.analyze([target]+[mem(x) for x in ids],keys,spec,target.fam,r['origin_roles'])
        out.append(('early_vs_actual_refs',f,values(dict(target=b,res=res,arm='ben_k3'),'union','S')))
        out.append(('paired_target',f,targets[r['trace_id']]))
    return out
if __name__=='__main__':
    idx=E.L.load_trace_index();specs=E.L.load_specs();early=defaultdict(dict)
    for r in rows(OUT/'workflow_signature.jsonl'):
        if r['condition']=='benign' and r['rep']<=2:early[r['fixture_id'],r['topology']][r['rep']]=r['trace_id']
    targets={};results=defaultdict(list)
    for r in rows(OUT/'exchangeability_rank_rows.jsonl'):
        if r['arm']=='lep_k3':targets[r['target']]=values(r,'union','S')
        elif r['arm']=='lep_k2':
            for d,p in values(r,'union','S').items():results['K2_01',d].append((r['fixture'],p))
    groups=defaultdict(list)
    for r in rows(CP/'checkpoint_pairs_v44.jsonl'):
        if r['trace_id'] in targets:groups[r['fixture'],r['stratum'][1]].append(r)
    with Pool(12) as pool:
        for batch in pool.imap(group,groups.values(),chunksize=1):
            for tag,f,v in batch:
                for d,p in v.items():results[tag,d].append((f,p))
    save('matched_controls.json',{tag+'|'+d:summary(v,2 if tag.startswith('K2') else 3) for (tag,d),v in results.items()})

"""Check remaining rank-summary fields and integrate over primary tie blocks.
Assign best ranks with a common ordering for each tied
block across members. Use repeated independent hash streams for omnibus sensitivity."""
from inputs import *
from collections import defaultdict
from hashlib import sha256
import numpy as np
from ranks import uniform
def compute(s,stem,rot,dim):
    n=len(s);gt=sum(v>s[0]+1e-12 for v in s);eq=sum(abs(v-s[0])<=1e-12 for v in s)
    return ((gt+eq*uniform((*stem,dim,rot,'p')))/n,(gt+eq)/n,
            1-2*(1-min(1,max(0,(n*.5-gt)/eq))))
def omnibus(scores,stem,rot,n):
    best=[-n]*n
    for d,s in scores.items():
        if s is None:continue
        tie=(*stem,d,rot)
        for rank,i in enumerate(sorted(range(n),key=lambda i:(-s[i],uniform(str(tie)+'|'+str(i)))),1):
            best[i]=max(best[i],-rank)
    return best
def main():
    sig={r['trace_id']:r for r in rows(OUT/'workflow_signature.jsonl')}
    ref=json.load(open(OUT/'rank_test_summary.json'))
    expected={**ref['main'],**ref['breakdowns']}
    data=defaultdict(list); tie=defaultdict(list);dedup={}
    for r in rows(OUT/'exchangeability_rank_rows.jsonl'):
        t=r['target'];f=r['fixture'];a=r['arm'];rot=r.get('rotation');n=int(a[-1])+1
        for b in ['strict','union']:
            for agg in ['S','Smin','Smax']:
                stem=(t,a,b,agg);scores=r['res'][b][agg]
                om=omnibus(scores,stem,rot,n)
                tags=[]
                if b=='union' and agg=='S' and a in ['ben_k2','lep_k3']:
                    tags=[k+'='+r[k] for k in ['family','topology','mode','lep'] if r[k]]
                    same=all(sig[x]['date'][:7]==sig[t]['date'][:7] for x in r['refs'])
                    tags+=['campaign='+('same_month_all_refs' if same else 'other')]
                for d,s in dict(scores,UNION=om).items():
                    if s is None:continue
                    p,cons,integrated=compute(s,stem,rot,d)
                    record=(f,p,cons<=1/n+1e-12)
                    data['|'.join((a,b,agg,d))].append(record)
                    for tag in tags:
                        data[('BENIGN_k2:' if a=='ben_k2' else '')+tag+'|'+d].append(record)
                    if a=='lep_k3' and b=='union' and agg=='S':
                        tie[d].append(integrated)
                        if d=='UNION':dedup[t]=p
                if a=='lep_k3' and b=='union' and agg=='S':
                    for seed in range(5):
                        seeded=(t+'|audit'+str(seed),a,b,agg)
                        best=omnibus(scores,seeded,rot,n)
                        tie['omnibus_seed_'+str(seed)].append(compute(best,seeded,rot,'UNION')[2])
    errors=[];maxerr=0
    for k,old in expected.items():
        records=data[k];arr=np.sort([p for f,p,c in records]);N=len(arr)
        exact_floor=1/(1+(3 if k.startswith(('lep_k3','ben_k3')) or ('=' in k and not k.startswith('BENIGN')) else 2))
        v=dict(mean_p=arr.mean(),ks_uniform=max(np.max(np.arange(1,N+1)/N-arr),np.max(arr-np.arange(N)/N)),frac_p_le_floor=np.mean(arr<=exact_floor+1e-12),frac_conservative_p_at_floor=np.mean([c for f,p,c in records]))
        by=defaultdict(list)
        for f,p,c in records:by[f].append(p)
        x=np.array([[sum(by[f]),len(by[f])] for f in sorted(by)])
        size=len(x);w=np.random.default_rng(20261130).multinomial(size,np.full(size,1/size),size=2000)
        z=w@x;v['mean_p_ci']=np.quantile(z[:,0]/z[:,1],[.025,.975])
        for field,value in v.items():
            err=float(np.max(np.abs(np.asarray(old[field])-value)));maxerr=max(maxerr,err)
            if err>1e-12:errors.append([k,field,err])
    save('rank_details.json',dict(summary_entries=len(expected),max_absolute_field_difference=maxerr,disagreements=errors,last_wins_omnibus=1-2*np.mean(np.array(list(dedup.values()))>.5),integrated_storey={k:np.mean(v) for k,v in tie.items()}))
if __name__=='__main__':main()

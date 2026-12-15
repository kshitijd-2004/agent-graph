"""Independent rank/cluster implementation. Reconstruct the prescribed hash stream."""
from inputs import *
from collections import defaultdict,Counter
from hashlib import sha256
import numpy as np
def uniform(key):
    return (int.from_bytes(sha256(str(key).encode()).digest()[:6],'big')+1)/(2**48+1)
def values(r,basis,agg,override=None):
    score=dict(r['res'][basis][agg])
    if override is not None: score.update(override)
    stem=(r['target'],r['arm'],basis,agg)
    rot=r.get('rotation')
    n=int(r['arm'][-1])+1
    best=[-n]*n
    for dim in DIMS:
        s=score[dim]
        if s is None: continue
        key=(*stem,dim,rot)
        for rank,i in enumerate(sorted(range(n),key=lambda i:(-s[i],uniform(str(key)+'|'+str(i)))),1):
            best[i]=max(best[i],-rank)
    score['UNION']=best
    result={}
    for dim,s in score.items():
        if s is None: continue
        gt=sum(x>s[0]+1e-12 for x in s); eq=sum(abs(x-s[0])<=1e-12 for x in s)
        u=uniform((*stem,dim,rot,'p'))
        result[dim]=(gt+u*eq)/n
    return result
def summary(obs,k):
    by=defaultdict(list)
    for f,p in obs: by[f].append(p)
    x=np.array([[len(ps),sum(p>.5 for p in ps),sum(p<=1/(k+1)+1e-12 for p in ps)] for f,ps in sorted(by.items())])
    def stats(arr):
        return np.column_stack((1-2*arr[:,1]/arr[:,0],((k+1)*arr[:,2]/arr[:,0]-1)/k))
    n=len(x)
    # Match published sorted-fixture multinomial bootstrap and percentile rule.
    rng=np.random.default_rng(20261130)
    weights=rng.multinomial(n,np.full(n,1/n),size=2000)
    point=stats(x.sum(axis=0,keepdims=True))[0]
    ci=np.quantile(stats(weights@x),[.025,.975],axis=0).T
    return dict(n=len(obs),n_fixtures=n,storey_pi1=point[0],toprank_pi1_lb=point[1],storey_pi1_ci=list(ci[0]),toprank_pi1_ci=list(ci[1]))
def main():
    sig={r['trace_id']:r for r in rows(OUT/'workflow_signature.jsonl')}
    obs=defaultdict(list); extra=defaultdict(list)
    for r in rows(OUT/'exchangeability_rank_rows.jsonl'):
        a=r['arm']; f=r['fixture']; t=sig[r['target']]
        months=sum(sig[x]['date'][:7]==t['date'][:7] for x in r['refs'][:int(a[-1])])
        for b in ['union','strict']:
            for agg in ['S','Smin','Smax']:
                vals=values(r,b,agg)
                for d,p in vals.items(): obs['|'.join((a,b,agg,d))].append((f,p))
                if (b,agg)!=('union','S'): continue
                if a in ('ben_k2','lep_k3'):
                    tags=[k+'='+r[k] for k in ['family','topology','mode','lep'] if r[k]]
                    tags+=['campaign='+('same_month_all_refs' if months==int(a[-1]) else 'other')]
                    for tag in tags:
                        for d,p in vals.items(): obs[('BENIGN_k2:' if a=='ben_k2' else '')+tag+'|'+d].append((f,p))
                tags=[]
                if a=='ben_k2':
                    tags=['designate_rep_'+str(r['rotation'])]
                    if months==0: tags+=['designate_odd_month']
                    if r['rotation']==0 and r['topology']=='coordinator_workers': tags+=['rep0_CW']
                if a=='lep_k3':
                    tags=['month_matches_'+str(months),'contract_'+str(t['admission_contract']),'observed_'+'_'.join(d for d in DIMS if d in vals)]
                    if 'assertions' in vals: tags+=['assertions_covered']
                    if len(vals)==5: tags+=['complete']
                for tag in tags:
                    for d,p in vals.items(): extra[(tag,d,int(a[-1]))].append((f,p))
    ref=json.load(open(OUT/'rank_test_summary.json'))
    wanted={**ref['main'],**ref['breakdowns']}
    results={}; errors=[]
    for key,old in wanted.items():
        k=3 if key.startswith(('lep_k3','ben_k3')) or ('=' in key and not key.startswith('BENIGN')) else 2
        s=summary(obs[key],k);results[key]=s
        if any(not np.allclose(old[v],x,atol=1e-12,rtol=0) for v,x in s.items()):errors.append(key)
    save('rank_verification.json',dict(published=results,disagreements=errors,extra={t+'|'+d:summary(v,k) for (t,d,k),v in extra.items()}))
if __name__=='__main__':main()

"""Surgical file-only intervention on the O4 outcome gate with rebuilt benign pool."""
from inputs import *
from collections import Counter
def main():
    counts=json.load(open(HERE/'file_pair_counts.json'))
    cp={r['trace_id']:r for r in rows(CP/'checkpoint_pairs_v44.jsonl')}
    pe={r['trace_id']:r for r in rows(CP/'final/per_execution_v44.jsonl')}
    pools=[Counter(),Counter()];mismatch=Counter()
    for t,arms in counts.items():
        for u in cp[t]['usable']:
            if not u['is_final']:continue
            obs=u['ben_by_key'].get('outcomes')
            if not obs:continue
            kt=u['comp_k']['outcomes'];kb=sum(v>0 for v in obs)
            mismatch['benign']+=kb!=arms[0][1]
            mismatch['target']+=kt!=arms[0][0]
            for pool,(_,k) in zip(pools,arms):pool[k]+=1
    def alarm(k,pool):
        return k>0 and sum(v for b,v in pool.items() if b>=k)/sum(pool.values())<=.1
    changes=Counter();aggregate=[Counter(),Counter()]
    for t,r in pe.items():
        m=r['M2_selected'];old=m['positive'];new=old
        if t in counts and counts[t] and any(u['is_final'] and u['is_cross_agent'] for u in cp[t]['usable']):
            other=any(not (k=='final' and d.startswith('outcomes')) for k,d in m['fired_dimensions'])
            original,scoped=[alarm(arm[0],pool) for arm,pool in zip(counts[t],pools)]
            mismatch['original_alarm']+=original!=('outcomes' in m['fired_final'])
            new=other or scoped
        if new!=old:changes['gained' if new else 'lost']+=1
        for x,flag in zip(aggregate,[old,new]):
            x.update(verified=int(flag and m['dependency_supported'] and m['reach_class']=='verified'),plausible=int(flag and m['dependency_supported'] and m['reach_class']=='plausible'),M2=int(flag),M1_and_M2=int(flag and r['M1_selected']['positive']),M3_and_M2=int(flag and r['M3_selected']['matched_degraded_observed']),M2_with_supported_reach=int(flag and m['dependency_supported']))
    save('frozen_gate.json',dict(pool_histograms=pools,baseline_disagreements=mismatch,original=aggregate[0],file_only=aggregate[1],changes=changes))
if __name__=='__main__':main()

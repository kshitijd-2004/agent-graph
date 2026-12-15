from inputs import *
from ranks import values,summary
from collections import Counter,defaultdict
from hashlib import sha256
import numpy as np
def digest(x):return sha256(str(x).encode()).hexdigest()
def clusters(fixtures):
    # Same related-document keys as scientific_correction/corpus.py
    parent={f:f for f in fixtures};owners={}
    def root(f):
        while f!=parent[f]: f=parent[f]
        return f
    for f in sorted(fixtures):
        p=f.split('_')
        keys=(['fin:'+'_'.join(p[3:])] if f.startswith('fin_finqa_') else ['doc:'+v for v in p[3:]] if f.startswith('res_scifact_') else ['issue:'+'_'.join(p[4:])] if f.startswith('code_review_swe_') else [])
        for k in keys:
            if k in owners:parent[root(f)]=root(owners[k])
            else:owners[k]=f
    return {f:root(f) for f in fixtures}
def mask(r):return tuple(sorted(u['key'] for u in r['usable'] if u['is_cross_agent']))
def main():
    idx=list(rows(INDEX));cl=clusters({x['fixture_id'] for x in idx})
    pe={r['trace_id']:r for r in rows(CP/'final/per_execution_v44.jsonl')}
    cm={r['trace_id']:r for r in rows(CP/'checkpoint_pairs_v44.jsonl')}
    sig={r['trace_id']:r for r in rows(OUT/'workflow_signature.jsonl')}
    campaign={r['t']:r for r in json.load(open(OUT/'campaign_confound_rows.json'))}
    toggle={t:(exp,old,new) for t,exp,old,new in json.load(open(HERE/'file_toggle.json'))}
    exp_counts=defaultdict(Counter)
    for t,(b,old,new) in toggle.items():
        m=pe[t]['M2_selected'];exp_counts[str(b)].update(n=1,positive=int(m['positive']),outcome=int('outcomes' in m['fired_final']))
    masks={}; null={}; late=Counter(); stats=defaultdict(list); cmp=Counter(); refs=Counter();coverage=Counter()
    for r in rows(OUT/'exchangeability_rank_rows.jsonl'):
        if r['arm']=='ben_k2':
            k=(r['fixture'],r['topology'])
            masks[k]=mask(cm[r['mask_from']]);null[k]=set([r['target']]+r['refs'])
        if r['arm']=='ben_k3':
            late[sig[r['target']]['date']]+=1
    for r in rows(OUT/'exchangeability_rank_rows.jsonl'):
        if r['arm']!='lep_k3':continue
        t=r['target'];k=(r['fixture'],r['topology']);f=r['fixture']
        refs[str(tuple(sig[i]['rep'] for i in r['refs']))]+=1
        cmp['exact_mask']+=mask(cm[t])==masks.get(k);cmp['same_reference_trio']+=set(r['refs'])==null.get(k)
        cmp['total']+=1
        v=values(r,'union','S');c=campaign[t]
        for tag,yes in [('schedule_all',c['sched_match']==3),('all_prompt_hashes_match',c['prompt_mismatch_roles']==0),('early_ref_mask_match',mask(cm[t])==masks.get(k)),('reference_trio_differs',set(r['refs'])!=null.get(k))]:
            stats[tag+'='+str(yes)].append((f,v['UNION']))
        stats['related_cluster_interval'].append((cl[f],v['UNION']))
        if f.startswith('code_review'):
            b,old,new=toggle[t]
            s=r['res']['union']['S']['outcomes']
            cmp['toggle_score_mismatch']+=s!=new
            w=values(r,'union','S',dict(outcomes=old))
            for d in ['outcomes','UNION']:
                if d in w:stats['code_old_'+d].append((f,w[d]))
                if d in v:stats['code_new_'+d].append((f,v[d]))
        else:w=v
        for d in ['outcomes','UNION']:
            if d in w:stats['all_old_'+d].append((f,w[d]))
    # Genuine split of existing scores; one predesignated rep 0, one topology/fixture per related cluster.
    selected={}
    for r in rows(OUT/'count_score_rows.jsonl'):
        if r['arm']=='ben_k2' and r['rotation']==0:
            c=cl[r['fixture']]
            if c not in selected or digest(r['target'])<digest(selected[c]['target']):selected[c]=r
    cal=[];test=[]
    for c,r in selected.items():
        (cal if int(digest('audit-split'+c),16)%2 else test).append(r)
    alarms=defaultdict(list)
    for r in test:
        flags=[]
        for d in DIMS:
            s=r['res'][d]['viol'];pool=[x['res'][d]['viol'][0] for x in cal if x['res'][d]['viol'] is not None]
            if s is None:flags.append(None);continue
            flag=(1+sum(v>=s[0] for v in pool))/(1+len(pool))<=.025
            flags.append(flag);alarms[d].append(flag)
        alarms['any_observed'].append(any(flags))
        if any(flags) or None not in flags:alarms['three_valued_union_known'].append(any(flags))
    save('diagnostics.json',dict(exposure=exp_counts,mask_reference_counts=cmp,reference_rep_tuples=refs,late_dates=late,unique_frame=len(pe),statistics={k:summary(v,3) for k,v in stats.items()},holdout=dict(calibration_clusters=len(cal),test_clusters=len(test),rates={d:[sum(v),len(v)] for d,v in alarms.items()})))
if __name__=='__main__':main()

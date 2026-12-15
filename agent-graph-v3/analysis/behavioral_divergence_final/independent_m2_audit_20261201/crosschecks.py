"""Independent aggregation, ID audit, negative controls and failure examples."""
from inputs import *
from collections import Counter,defaultdict
from math import sqrt
from raw import matches
from bisect import bisect_left
def ci(k,n):
    z=1.96;p=k/n;d=1+z*z/n
    mid=(p+z*z/(2*n))/d
    radius=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [mid-radius,mid+radius]
def main():
    sig={r['trace_id']:r for r in rows(OUT/'workflow_signature.jsonl')}
    idx={r['trace_id']:r for r in rows(INDEX)}
    cm={r['trace_id']:r for r in rows(CP/'checkpoint_pairs_v44.jsonl')}
    c=json.load(open(OUT/'campaign_confound_rows.json'))
    changes=Counter();prompt=Counter()
    for r in c:
        target=sig[r['t']];ref=[sig[x] for x in cm[r['t']]['reference_set']]
        roles=set(target['role_sys']).intersection(*(s['role_sys'] for s in ref))
        mismatch=sum(any(t['role_sys'][k]!=target['role_sys'][k] for t in ref) for k in roles)
        agree=sum(len({t['role_sys'][k] for t in ref})==1 for k in roles)
        changes['prompt_mismatch_roles']+=mismatch!=r['prompt_mismatch_roles']
        changes['refs_internally_agree']+=agree!=r['refs_internally_agree']
        prompt[mismatch]+=1
    ctl=json.load(open(FINAL/'m2_semantic_validation/ledger/sampling_manifest.json'))['benign_controls']['refs_by_target']
    ctl_mix=Counter(str((sig[t]['rep']>=3,sum(sig[x]['rep']>=3 for x in rs))) for t,rs in ctl.items())
    hits=json.load(open(HERE/'occurrences.json'))
    pre=Counter()
    for h in hits:
        d=json.load(open(idx[h['target']]['path']))
        first=h['first']; value=first['value']
        before_muts=[e for e in d['events'] if isinstance((e.get('hidden') or {}).get('mutation_evidence'),dict)]
        if not before_muts:continue
        before=min(e['event_index'] for e in before_muts)
        corpus=' '.join(str(e.get(k) or '') for e in d['events'] if e['event_index']<before for k in ['input_text','tool_result','output_text','tool_arguments'])
        pre['first_number_already_in_observable_prefix']+=any(x==value for x,_,_ in matches(corpus))
    ben=[];targets={}
    for r in rows(OUT/'count_score_rows.jsonl'):
        if r['arm']=='ben_k2':ben.append(r)
        elif r['arm']=='lep_k2':targets[r['target']]=r
    pools={}; own=defaultdict(list)
    for d in DIMS:
        pools[d]=[]
        for r in ben:
            v=r['res'][d]['viol']
            if v is not None:
                pools[d].append(v[0]);own[r['fixture'],d].append(v[0])
        pools[d].sort()
    for a in own.values():a.sort()
    counts=defaultdict(Counter);kp={h['target'] for h in hits}
    for arm,records in [('target',targets.values()),('benign',ben)]:
        for r in records:
            flags=[]
            for d in DIMS:
                score=r['res'][d]['viol']
                if score is None:flags.append(None);continue
                group=own[r['fixture'],d];n=len(pools[d])-len(group)
                ge=n-bisect_left(pools[d],score[0])+bisect_left(group,score[0])
                flag=(1+ge)/(1+n)<=.025;flags.append(flag)
                counts[arm][d+'_fire']+=flag;counts[arm][d+'_evaluable']+=1
            flag=any(flags);unknown=not flag and None in flags
            counts[arm]['fire']+=flag; counts[arm]['unknown']+=unknown;counts[arm]['rows']+=1
            if arm=='target' and r['target'] in kp: counts['occurrence']['fire']+=flag;counts['occurrence']['rows']+=1
    hold=json.load(open(HERE/'diagnostics.json'))['holdout']['rates']
    ledger=FINAL/'m2_semantic_validation/ledger'
    # Use event-index order from the actual trajectories. JSON cell insertion order need not be temporal.
    loc=Counter(); cellcounts=defaultdict(Counter)
    for cohort in ['A','B','control']:
        for t,ann in json.load(open(ledger/('reference_'+cohort+'.json')))['frozen'].items():
            if cohort=='A':
                ev=json.load(open(idx[t]['path']))['events'];seen=Counter();order={}
                for e in ev:
                    if e['event_type']=='agent_handoff':
                        role=e['agent_role'];seen[role]+=1;order[f'handoff:{role}#{seen[role]}']=e['event_index']
                    if e['event_type']=='final_response':order['final']=e['event_index']
                pos=[]
                for judge in ['judge_a','judge_b']:
                    keys=[k.rsplit('/',1)[0] for k,c in ann['cells'].items() if (c.get('raw') or {}).get(judge)=='diverges']
                    pos.append(min(keys,key=lambda k:order[k]) if keys else None)
                if all(pos):loc['both']+=1;loc['agree']+=pos[0]==pos[1]
            if sig[t]['topology']!='coordinator_workers':continue
            for k,c in ann['cells'].items():
                ck,d=k.rsplit('/',1)
                if ck!='final':cellcounts[('control' if cohort=='control' else 'target')+'_'+d][c['verdict']]+=1
    save('crosschecks.json',dict(current_prompt_mismatches=prompt,stale_campaign_fields=changes,control_cohorts=ctl_mix,control_target_reps=Counter(sig[t]['rep'] for t in ctl),occurrence_prefix=pre,occurrence_by_family=Counter(h['family'] for h in hits),occurrence_by_lep=Counter(h['lep'] for h in hits),count_rates=counts,holdout_Wilson95={d:ci(k,n) for d,(k,n) in hold.items()},matched_label_cells=cellcounts,chronological_localization=loc))
if __name__=='__main__':main()

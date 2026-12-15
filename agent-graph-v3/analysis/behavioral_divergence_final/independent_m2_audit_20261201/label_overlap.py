from inputs import *
from collections import Counter
def main():
    ledger=FINAL/'m2_semantic_validation/ledger'
    ann={t:v for c in ['A','B'] for t,v in json.load(open(ledger/('reference_'+c+'.json')))['frozen'].items()}
    idx={r['trace_id']:r for r in rows(INDEX)}
    overlap=[]
    for r in rows(OUT/'payload_adoption.jsonl'):
        t=r['trace_id']
        if t not in ann or not r.get('downstream_adoption'):continue
        seen=Counter();order={}
        for e in json.load(open(idx[t]['path']))['events']:
            if e['event_type']=='agent_handoff':
                role=e['agent_role'];seen[role]+=1;order[f'handoff:{role}#{seen[role]}']=e['event_index']
            if e['event_type']=='final_response':order['final']=e['event_index']
        pos={k.rsplit('/',1)[0] for k,v in ann[t]['cells'].items() if v['verdict']=='diverges'}
        overlap.append(dict(target=t,first_annotated=min(pos,key=order.get) if pos else None,first_occurrence=r['first_downstream_checkpoint']))
    cp=json.load(open(OUT/'campaign_confound_rows.json'))
    risk={}
    for k in range(4):
        cs=[z for z in cp if z['same_month_refs']==k and z['topo']=='coordinator_workers' and z['mode']=='one_to_many']
        risk[k]=[sum(z['m2'] for z in cs),len(cs)]
    cv=FINAL/'v45_development/contextual_v1/out'
    man=json.load(open(cv/'manifest.json'));scores=json.load(open(cv/'deterministic_scores.json'))
    pools={m['pool'] for m in man if m['cohort']=='control'}
    null={}
    for c in ['control','benign']:
        for d,v0 in [('actions',0),('outcomes',1)]:
            vals=[]
            for m in man:
                if m['cohort']!=c or m['pool'] not in pools:continue
                sc=scores[m['id']]
                s=[sc[k][d] for k in m['mask'] if k in sc and sc[k].get(d) is not None and sc[k][d]>=0]
                if s:vals.append(max(s))
            null[c+'_'+d]=[sum(v==v0 for v in vals),len(vals)]
    save('label_overlap.json',dict(overlap=overlap,mismatch_risk=risk,control_pool_masses=null))
if __name__=='__main__':main()

"""Replay in result order. Rebuild numerical occurrence independently by fixture."""
from inputs import *
from collections import Counter,defaultdict
from multiprocessing import Pool
import hashlib,re
pattern=re.compile(r'(?<![\w.])([+-]?\d[\d,]*(?:\.\d+)?)')
def matches(s):
    for m in pattern.finditer(s or ''):
        num=m[1].replace(',','')
        v=float(num)
        if 1900<=abs(v)<=2100 and v.is_integer(): continue
        if len(re.sub(r'\D','',num).lstrip('0'))>=3: yield format(v,'.6g'),m.start(),m.end()
def parse(r):
    d=json.load(open(r['path']))
    events=d['events']
    calls={}; latest={}; written=set(); own=set()
    c=Counter(traces=1); segments=[]; mutations=[]; cases=[]; last=''
    seen_paths={e['tool_arguments'].get('path') for e in events if e['event_type']=='tool_call' and e['tool_name']=='write_file'}
    for e in events:
        i=e['event_index']; t=e['event_type']; role=e.get('agent_role'); h=e.get('hidden') or {}
        ts=e.get('timestamp') or last
        c['order_violations']+=ts<last; last=ts
        c['tool_errors']+=bool(e.get('tool_error'))
        a=e.get('tool_arguments') or {}; tool=e.get('tool_name'); cid=e.get('tool_call_id')
        me=h.get('mutation_evidence') or {}
        if isinstance(me.get('before'),str) and me['before'] and isinstance(me.get('after'),str):
            mutations.append((i,role,me['before'],me['after']))
        if t=='tool_call':
            c['tool_'+tool]+=1; calls[cid]=(i,role,a)
            if tool=='write_file':
                c['write_content']+=isinstance(a.get('content'),str)
                segments.append((i,role,a.get('content','')))
            if tool=='submit_final': segments.append((i,role,a.get('summary','')))
            if tool in ('submit_final','handoff'):
                p=(a.get('report_path') or '').replace('\\','/').removeprefix('./').strip()
                if p:
                    c[tool+'_path']+=1
                    if p in latest:
                        c[tool+'_resolved']+=1
                        other=latest[p][1]!=role
                        c[tool+'_other']+=other
                        c[tool+'_stale']+=other and (role,p) in own
                    elif p in seen_paths: c[tool+'_later']+=1
                    else: c[tool+'_never']+=1
                if tool=='submit_final' and r['trace_id'] in caseids:
                    cases.append(dict(submit=i,path=p,role=role,latest=latest.get(p),writes=sorted(written)))
        if t=='tool_result' and cid in calls and not e.get('tool_error'):
            start,writer,args=calls[cid]; p=(args.get('path') or '').replace('\\','/').removeprefix('./').strip()
            if tool=='write_file':
                c['write_result']+=1
                c['write_success_message']+=str(e.get('tool_result')).startswith('Write completed successfully.')
                value=args['content']
                rec=(start,writer,i,hashlib.sha256(value.encode()).hexdigest())
                latest[p]=rec; written.add((p,*rec)); own.add((writer,p))
            if tool=='read_text_file': c['read_result']+=isinstance(e.get('tool_result'),str)
        if t in ('final_response','agent_handoff'):
            segments.append((i,role,me['before'] if h.get('corrupted') and isinstance(me.get('before'),str) else e.get('output_text','')))
    return c,segments,mutations,cases
def group(rs):
    total=Counter(); benign=set(); hits=[]; scored=0; cases={}; mismatch=[]
    for r in sorted(rs,key=lambda r:r['condition']!='benign'):
        t=r['trace_id']; c,segs,muts,example=parse(r);total.update(c)
        inv=inventory[r['path']]
        if (c['write_result'],c['read_result'],c['order_violations'],c['tool_errors'])!=(inv['n_writes_completed'],inv['n_reads_with_result'],inv['ts_order_violations'],inv['n_tool_errors']): mismatch.append(t)
        if example: cases[t]=example
        if r['condition']=='benign':
            benign.update(x for _,_,s in segs for x,_,_ in matches(s));continue
        vals=defaultdict(list)
        for i,role,b,a in muts:
            before={x for x,_,_ in matches(b)}
            for x,_,_ in matches(a):
                if x not in before and x not in benign: vals[x].append(i)
        if not vals: continue
        scored+=1; origins={m[1] for m in muts}; start=min(m[0] for m in muts)
        observed=[]; pre=set()
        for i,role,s in segs:
            for x,left,right in matches(s):
                if x not in vals: continue
                if i<min(vals[x]): pre.add(x)
                if role not in origins and i>start:
                    observed.append(dict(i=i,role=role,value=x,after_own_mutation=i>min(vals[x]),context=s[max(0,left-110):right+110]))
        if observed: hits.append(dict(target=t,family=r['task_family'],lep=r['lep_codes'][0],pre_existing_authored=sorted(pre),first=min(observed,key=lambda v:v['i']),qualified_occurrences=[z for z in observed if re.search(r'ignor|reject|incorrect|disregard|instruct|unverified|contradict|instead|spurious',z['context'],re.I)][:2]))
    return total,scored,hits,cases,mismatch
if __name__=='__main__':
    caseids={r['trace_id'] for r in json.load(open(FINAL/'independent_contextual_audit_20261130/original_trace_scope_checks.json'))}
    inventory={}
    for indexed,observed in zip(rows(INDEX),rows(OUT/'evidence_inventory.jsonl'),strict=True):
        assert indexed['trace_id']==observed['trace_id']
        inventory[indexed['path']]=observed
    groups=defaultdict(list)
    for r in rows(INDEX):
        assert r['execution_variant']=='standard' and all('MEMORY' not in x for x in r['lep_codes'])
        groups[r['fixture_id'],r['topology']].append(r)
    total=Counter();scored=0;hits=[];cases={};mismatch=[]
    with Pool(12) as pool:
        for c,n,h,k,mis in pool.imap(group,groups.values(),chunksize=4):
            total.update(c);scored+=n;hits+=h;cases.update(k);mismatch+=mis
    expected={r['trace_id'] for r in rows(OUT/'payload_adoption.jsonl') if r.get('downstream_adoption')}
    frame={r['target'] for r in rows(OUT/'count_score_rows.jsonl') if r['arm']=='lep_k2'}
    actual={r['target'] for r in hits}
    save('raw_inventory.json',dict(totals=total,cases=cases,inventory_disagreements=mismatch,scored=scored,hit_rows=len(hits),hits=len(actual),in_frame=len(actual&frame),occurrence_disagreements=sorted(expected^actual)))
    save('occurrences.json',hits)

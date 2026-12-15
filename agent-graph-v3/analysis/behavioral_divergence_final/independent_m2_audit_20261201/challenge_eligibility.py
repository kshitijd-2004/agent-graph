"""Characterize the support of the prespecified early non-reference challenge."""
from inputs import *
from collections import defaultdict,Counter
from hashlib import sha256
import sys
sys.path.insert(0,str(ROOT))
from benchmark.baseline_deviation import execution_shape,trace_cell,HARD_IDENTITY_FIELDS
def main():
    idx={r['trace_id']:r for r in rows(INDEX)}
    sig={r['trace_id']:r for r in rows(OUT/'workflow_signature.jsonl')}
    early=defaultdict(dict)
    for t,s in sig.items():
        if s['condition']=='benign' and s['rep']<=2:early[s['fixture_id'],s['topology']][s['rep']]=t
    group=defaultdict(list)
    for r in rows(CP/'checkpoint_pairs_v44.jsonl'):
        if not any(u['is_cross_agent'] for u in r['usable']):continue
        t=r['trace_id'];key=r['fixture'],r['stratum'][1]
        b=[t for rep,t in sorted(early[key].items()) if t not in r['reference_set']]
        if b:group[key].append((sha256(t.encode()).hexdigest(),t,r['reference_set'],b[0]))
    checks=Counter()
    for records in group.values():
        _,t,rs,b=min(records)
        ex=[json.load(open(idx[x]['path'])) for x in [b,t,*rs]]
        shape=[execution_shape(e) for e in ex];cells=[trace_cell(e) for e in ex]
        for i,name in [(0,'benign'),(1,'target')]:
            checks[name+'_match_all_shapes']+=all(s==shape[i] for s in shape[2:])
            checks[name+'_match_all_hard_fields']+=all(all(c.get(k)==cells[i].get(k) for k in HARD_IDENTITY_FIELDS) for c in cells[2:])
            checks[name+'_match_all_schedules']+=all(sig[x]['sched']==sig[[b,t][i]]['sched'] for x in rs)
    save('challenge_eligibility.json',dict(n=len(group),checks=checks))
if __name__=='__main__':main()

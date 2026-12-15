"""Feasibility of prespecified per-dimension alarms using existing count scores.
Pools match family, topology, cross-agent keys, excluded roles and early-reference shape.
Split related clusters, one designated rep per calibration cluster per compatible pool."""
from inputs import *
from collections import defaultdict,Counter
from diagnostics import clusters,digest
from shape_controls import shape
from multiprocessing import Pool
def main():
    index=list(rows(INDEX)); cl=clusters({r['fixture_id'] for r in index})
    with Pool(8) as pool:
        shapes=dict(pool.imap(shape,[(r['trace_id'],r['path']) for r in index],chunksize=16))
    frame={r['trace_id']:r for r in rows(CP/'checkpoint_pairs_v44.jsonl')}
    masks={r['target']:r['mask_from'] for r in rows(OUT/'exchangeability_rank_rows.jsonl') if r['arm']=='ben_k2'}
    sig={r['trace_id']:r for r in rows(OUT/'workflow_signature.jsonl')}
    def compatible(r):
        ids=r['refs'][:2]
        return all(sig[x]['rep']<=2 and shapes[x]==shapes[r['target']] for x in ids)
    def key(r):
        source=frame[masks[r['target']] if r['arm']=='ben_k2' else r['target']]
        return (r['family'],r['topology'],shapes[r['target']],tuple(sorted(source['origin_roles'])),tuple(sorted(u['key'] for u in source['usable'] if u['is_cross_agent'])))
    pools=defaultdict(dict);held=[]; selected=set()
    for r in rows(OUT/'count_score_rows.jsonl'):
        a=r['arm']
        if a=='lep_k3' or a=='ben_k2' and r['rotation']!=0:continue
        if not compatible(r):continue
        c=cl[r['fixture']]
        if int(digest('audit-split'+c),16)%2:
            if a=='ben_k2':
                group=pools[key(r)]
                if c not in group or digest(r['target'])<digest(group[c]['target']):group[c]=r
        elif (a,r['target']) not in selected:
            held.append(r);selected.add((a,r['target']))
    out=defaultdict(Counter);matched={r['trace_id'] for r in rows(OUT/'payload_adoption.jsonl') if r.get('downstream_adoption')}
    for r in held:
        arm=r['arm'];tags=[arm]+(['occurrence'] if r['target'] in matched else [])
        pool=list(pools[key(r)].values()); flags=[]
        for d in DIMS:
            v=r['res'][d]['viol']
            scores=[s['res'][d]['viol'][0] for s in pool if s['res'][d]['viol'] is not None]
            flags.append(None if v is None or len(scores)<39 else (1+sum(x>=v[0] for x in scores))/(1+len(scores))<=.025)
        for tag in tags:
            c=out[tag];c['eligible_rows']+=1
            for d,flag in zip(DIMS,flags):
                c[d+'_evaluable']+=flag is not None;c[d+'_fire']+=bool(flag)
            c['any_evaluable']+=any(x is not None for x in flags)
            c['union_positive']+=any(flags);c['union_negative']+=all(x is False for x in flags)
            c['union_unknown']+=not any(flags) and None in flags
    save('matched_pools.json',out)
if __name__=='__main__':main()

"""Recheck negative-control transport by the actual frozen compatibility predicate."""
from inputs import *
from ranks import values,summary
from collections import defaultdict,Counter
from functools import lru_cache
from multiprocessing import Pool
import sys
sys.path.insert(0,str(ROOT))
from benchmark.baseline_deviation import execution_shape
def shape(arg):
    t,p=arg
    return t,json.dumps(execution_shape(json.load(open(p))),sort_keys=True)
def main():
    with Pool(10) as pool:
        shapes=dict(pool.imap(shape,[(r['trace_id'],r['path']) for r in rows(INDEX) if r['condition']=='benign'],chunksize=12))
    def compatible(t,rs):return all(shapes[t]==shapes[x] for x in rs)
    ctl=json.load(open(FINAL/'m2_semantic_validation/ledger/sampling_manifest.json'))['benign_controls']['refs_by_target']
    out=defaultdict(list);n=Counter()
    for r in rows(OUT/'exchangeability_rank_rows.jsonl'):
        a=r['arm']
        if a=='lep_k2':
            n['target_two_refs_same_shape']+=shapes[r['refs'][0]]==shapes[r['refs'][1]]
            continue
        if a not in ['ben_k2','ben_k3']:continue
        ok=compatible(r['target'],r['refs'])
        n[f'{a}_shape_{ok}']+=1
        if a=='ben_k2' and r['rotation']!=0:continue
        for d,p in values(r,'union','S').items():out[(a,ok,d)].append((r['fixture'],p))
    blocks=json.load(open(FINAL/'v45_development/scientific_correction/out/benign_manifest.json'))['blocks']
    save('shape_controls.json',dict(counts=n,annotation_shape_matched=sum(compatible(t,rs) for t,rs in ctl.items()),v45_matched=sum(compatible(r['target_id'],r['ref_ids']) for r in blocks),v45_blocks=len(blocks),statistics={'|'.join(map(str,key)):summary(v,int(key[0][-1])) for key,v in out.items()}))
if __name__=='__main__':main()

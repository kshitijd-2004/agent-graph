"""Available shape-compatible benign replication and standard-workflow support."""
from inputs import *
from collections import Counter,defaultdict
from multiprocessing import Pool
from shape_controls import execution_shape
def inspect(r):
    d=json.load(open(r['path']));md=d['metadata'];cfg=(md.get('admission_contract') or {}).get('scenario',{}).get('workflow_config',{})
    return (r['fixture_id'],r['topology'],r['condition'],r['trace_id'],r['repetition_index'],json.dumps(execution_shape(d),sort_keys=True),cfg.get('memory_mode'),any(e['event_type'] in ['memory_read','memory_write'] for e in d['events']))
if __name__=='__main__':
    groups=defaultdict(set);counts=Counter();mem=Counter()
    with Pool(10) as pool:
        for f,top,c,t,rep,shape,m,hasmem in pool.imap(inspect,rows(INDEX),chunksize=16):
            mem[str(m)]+=1;counts['memory_event_files']+=hasmem
            if c=='benign':groups[(f,top,shape)].add(rep)
    eligible=[(f,top,len(v)) for (f,top,s),v in groups.items() if len(v)>=4]
    save('support.json',dict(memory_modes=mem,checks=counts,benign_shape_group_sizes=Counter(len(x) for x in groups.values()),four_compatible_groups=eligible))

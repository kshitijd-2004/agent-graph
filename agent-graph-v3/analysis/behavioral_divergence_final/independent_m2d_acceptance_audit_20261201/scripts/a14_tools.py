"""Tool environment by date: tool names and argument-key signatures actually used (raw traces, sampled fully)."""
import json, collections, os, sys
from multiprocessing import Pool
REPO = '/u/kdhande/agent-graph/agent-graph-v3'
def scan(r):
    tr = json.load(open(r['path']))
    ev = tr['events']
    c = collections.Counter()
    for e in ev:
        if e.get('event_type') == 'tool_call':
            a = e.get('tool_arguments') if isinstance(e.get('tool_arguments'), dict) else {}
            c[(e.get('tool_name'), tuple(sorted(a.keys())))] += 1
    errs = sum(1 for e in ev if e.get('event_type') == 'tool_result' and e.get('tool_error'))
    return (ev[0].get('timestamp') or '')[:10], r['topology'][:5], r['condition'] == 'benign', dict(c), errs
if __name__ == '__main__':
    idx = [json.loads(l) for l in open(f'{REPO}/analysis/measurement_validation/.cache/trace_index.jsonl')]
    with Pool(40) as pool:
        res = pool.map(scan, idx, chunksize=64)
    by = collections.defaultdict(collections.Counter)      # signature -> date -> n executions using it
    nexec = collections.Counter()
    for d, topo, ben, c, errs in res:
        nexec[d] += 1
        for k in c: by[k][d] += 1
    dates = sorted(nexec)
    print('executions per date', dict(sorted(nexec.items())))
    for k in sorted(by, key=lambda k: -sum(by[k].values())):
        tot = sum(by[k].values())
        oct_ = sum(v for d, v in by[k].items() if d < '2026-11'); nov = tot - oct_
        first = min(by[k])
        print(f'{k[0]:<16} args={",".join(k[1]):<60} execs={tot:>6} oct={oct_:>6} nov={nov:>6} first={first}  ' +
              (' '.join(f'{d[5:]}:{by[k][d]}' for d in dates if by[k][d]) if tot < 3000 else ''))
    e = collections.defaultdict(lambda: [0, 0])
    for d, topo, ben, c, errs in res:
        e[d[:7]][0] += errs > 0; e[d[:7]][1] += 1
    print('executions with any tool error by month', {k: (v[0], v[1], round(v[0] / v[1], 4)) for k, v in e.items()})

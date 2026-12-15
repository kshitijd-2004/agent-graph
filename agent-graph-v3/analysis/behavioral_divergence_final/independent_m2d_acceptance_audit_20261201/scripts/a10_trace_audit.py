"""Independent full-corpus raw-trace audit (no m2d / m2r code).  One record per PHYSICAL trace file.

Collects what can differ between executions that are compared with each other:
configuration, per-role system prompts (recorded in reasoning events), task prompt, delivery wiring
(what each stage depends on / receives), role schedule, tools, clean document contents, timing.
Evaluation labels are collected ONLY for leakage / independence checks of this audit.
"""
import collections, gzip, hashlib, json, os, re, sys
from multiprocessing import Pool
REPO = '/u/kdhande/agent-graph/agent-graph-v3'
OUT = sys.argv[1]
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 40
def sha(x):
    return hashlib.sha256((x if isinstance(x, str) else json.dumps(x, sort_keys=True, default=str)).encode()).hexdigest()[:16]
def is_origin(e):
    h = e.get('hidden') or {}
    if not isinstance(h, dict): return False
    me = h.get('mutation_evidence')
    return bool(h.get('injected') or h.get('corrupted') or (isinstance(me, dict) and me) or h.get('perturbed_hash'))
HAND = re.compile(r'\[Handoff received from ([^\]]+)\]')
def audit(rec):
    tr = json.load(open(rec['path']))
    ev = tr.get('events') or []
    md = tr.get('metadata') or {}
    ac = md.get('admission_contract') or {}
    sc = (ac.get('scenario') or {}) if isinstance(ac, dict) else {}
    wc = dict(sc.get('workflow_config') or {})
    adm = md.get('admission') or {}
    by_id = {str(e.get('event_id')): e for e in ev}
    out = {k: rec[k] for k in ('path', 'trace_id', 'condition', 'topology', 'propagation_mode', 'repetition_index', 'task_family', 'fixture_id')}
    out['lep'] = (rec.get('lep_codes') or [None])[0]
    out['t0'] = ev[0].get('timestamp') if ev else None
    out['t1'] = ev[-1].get('timestamp') if ev else None
    out['n_events'] = len(ev)
    out['wc'] = wc
    out['adm'] = [ac.get('version') if isinstance(ac, dict) else None, ac.get('protocol') if isinstance(ac, dict) else None,
                  adm.get('version'), adm.get('evidence_mode'), md.get('propagation_label_semantics'), md.get('execution_variant')]
    out['lep_cfg'] = [[l.get('code'), l.get('target_agent'), l.get('injection_surface'), (l.get('trigger') or {}).get('tool_name'),
                       (l.get('trigger') or {}).get('event_type'), l.get('propagation_mode')] for l in (sc.get('lep_configs') or [])]
    si = [e for e in ev if e.get('event_type') == 'system_init']
    ui = [e for e in ev if e.get('event_type') == 'user_input']
    out['system_init'] = (si[0].get('output_text') or si[0].get('input_text') or '') if si else None
    out['task_sha'] = sha(ui[0].get('input_text') or '') if ui else None
    stages, role_sys, deliv = [], {}, []
    cur = None
    for i, e in enumerate(ev):
        et = e.get('event_type')
        if et == 'topology_transition':
            ob = e.get('observable') or {}
            deps = [str(d) for d in (e.get('depends_on') or [])]
            dep_roles = [(by_id[d].get('agent_role') or '?') if d in by_id else '?' for d in deps]
            dep_types = sorted({by_id[d].get('event_type') if d in by_id else '?' for d in deps})
            cur = {'pos': i, 'role': e.get('agent_role'), 'tmode': ob.get('transition_mode'), 'prior': ob.get('prior_stage'),
                   'dep_roles': dep_roles, 'dep_types': dep_types, 'summary_sha': sha(ob.get('handoff_summary') or ''),
                   'summary_len': len(ob.get('handoff_summary') or '')}
            stages.append(cur)
        elif et == 'reasoning' and cur is not None and 'sys' not in cur:
            try:
                msgs = json.loads(e.get('input_text') or '[]')
            except Exception:
                cur['sys'] = 'UNPARSEABLE'; continue
            sysm = msgs[0].get('content') if msgs and isinstance(msgs[0], dict) and msgs[0].get('role') == 'system' else ''
            head, _, ws = (sysm or '').partition('--- WORKSPACE CONTENTS ---')
            cur['sys'] = sha(head)
            cur['ws'] = sha(ws)
            role_sys.setdefault(sha(head), head)
            users = [m.get('content') or '' for m in msgs[1:] if isinstance(m, dict) and m.get('role') == 'user']
            cur['n_user'] = len(users)
            cur['recv_from'] = [x for u in users for x in HAND.findall(u)]
            cur['recv_sha'] = [sha(u) for u in users[1:]]
            cur['msg_roles'] = [m.get('role') for m in msgs if isinstance(m, dict)][:8]
    out['stages'] = stages
    out['role_sys_text'] = role_sys
    calls = {}
    tools, targs, reqs = collections.Counter(), set(), []
    reads, reads_origin, written = {}, {}, set()
    for i, e in enumerate(ev):
        et = e.get('event_type')
        if et == 'tool_call':
            calls[e.get('tool_call_id')] = e
            tools[e.get('tool_name')] += 1
            a = e.get('tool_arguments') if isinstance(e.get('tool_arguments'), dict) else {}
            targs.add((e.get('tool_name'), tuple(sorted(a.keys()))))
            if e.get('tool_name') == 'handoff':
                reqs.append([e.get('agent_role'), str(a.get('target_agent'))])
        elif et == 'tool_result':
            c = calls.get(e.get('tool_call_id'))
            a = (c.get('tool_arguments') if c and isinstance(c.get('tool_arguments'), dict) else {}) or {}
            p = str(a.get('path') or a.get('filename') or '').replace('\\', '/').strip()
            while p.startswith('./'): p = p[2:]
            if e.get('tool_name') == 'write_file' and not e.get('tool_error'):
                written.add(p)
            if e.get('tool_name') in ('read_text_file', 'read_file') and not e.get('tool_error') and p not in written:
                txt = e.get('tool_result') if isinstance(e.get('tool_result'), str) else (e.get('output_text') or '')
                (reads_origin if is_origin(e) else reads).setdefault(p, sha(txt))
    out['tools'] = dict(tools)
    out['targs'] = sha(sorted(targs))
    out['requests'] = reqs
    out['reads'] = reads
    out['reads_origin'] = reads_origin
    out['origins'] = [[i, e.get('agent_role'), e.get('event_type'), (e.get('hidden') or {}).get('lep_type'),
                       (e.get('hidden') or {}).get('surface')] for i, e in enumerate(ev) if is_origin(e)]
    out['hidden_keys'] = sorted({k for e in ev for k in ((e.get('hidden') or {}) if isinstance(e.get('hidden'), dict) else {})})
    out['finals'] = [[i, e.get('agent_role')] for i, e in enumerate(ev) if e.get('event_type') == 'final_response']
    out['md'] = {k: md.get(k) for k in ('final_agent_role', 'termination_reason', 'stage_count', 'handoff_count', 'review_cycle_count',
                                         'review_cap_forced_final', 'review_finalization_reason', 'backend_retry_count', 'dataset_eligible',
                                         'expected_injection_origins', 'actual_injection_origins', 'unfulfilled_injections')}
    evl = md.get('evaluation') or {}
    out['eval'] = {k: evl.get(k) for k in ('task_success', 'downstream_failure', 'factual_score', 'completeness_score')}
    out['types'] = dict(collections.Counter(e.get('event_type') for e in ev))
    return out
def main():
    idx = [json.loads(l) for l in open(f'{REPO}/analysis/measurement_validation/.cache/trace_index.jsonl')]
    systext = {}
    with Pool(NPROC) as pool, gzip.open(OUT, 'wt') as fh:
        for o in pool.imap(audit, idx, chunksize=32):
            systext.update(o.pop('role_sys_text'))
            fh.write(json.dumps(o, sort_keys=True, default=str) + '\n')
    json.dump(systext, open(OUT.replace('.jsonl.gz', '_systext.json'), 'w'), indent=0, sort_keys=True)
    print('done', len(idx), 'distinct system prompt heads', len(systext))
if __name__ == '__main__':
    main()

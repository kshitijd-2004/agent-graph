import json, sys
REPO = '/u/kdhande/agent-graph/agent-graph-v3'
idx = [json.loads(l) for l in open(f'{REPO}/analysis/measurement_validation/.cache/trace_index.jsonl')]
for want in sys.argv[1:]:
    r = next(x for x in idx if want in x['trace_id'])
    tr = json.load(open(r['path']))
    ev = tr['events']
    print('#' * 100); print(r['trace_id'], ev[0]['timestamp'][:10], 'mode', r['propagation_mode'])
    for i, e in enumerate(ev):
        et = e['event_type']
        if et == 'topology_transition':
            ob = e.get('observable') or {}
            print(f"{i:>3} TRANSITION -> {e.get('agent_role')} deps={e.get('depends_on')} mode={ob.get('transition_mode')} prior={ob.get('prior_stage')!r} summary={str(ob.get('handoff_summary'))[:260]!r}")
        elif et == 'agent_handoff':
            print(f"{i:>3} HANDOFF by {e.get('agent_role')} -> {e.get('target_entity_id')}: {str(e.get('output_text'))[:260]!r}")
        elif et == 'tool_call' and e.get('tool_name') in ('handoff', 'submit_final'):
            print(f"{i:>3} CALL {e.get('tool_name')} by {e.get('agent_role')} args={json.dumps(e.get('tool_arguments'))[:300]}")
        elif et == 'tool_call':
            print(f"{i:>3} call {e.get('tool_name')} by {e.get('agent_role')} {json.dumps({k: (v if k != 'content' else str(v)[:60]) for k, v in (e.get('tool_arguments') or {}).items()})[:160]}")
        elif et == 'reasoning' and e.get('stage_event_index') == 0:
            try:
                msgs = json.loads(e['input_text'])
            except Exception:
                continue
            for m in msgs[1:]:
                if m['role'] == 'user':
                    print(f"{i:>3}   first-turn user msg to {e.get('agent_role')}: {(m.get('content') or '')[:60]!r} ... {(m.get('content') or '')[-420:]!r}")
        elif et == 'final_response':
            print(f"{i:>3} FINAL by {e.get('agent_role')}: {str(e.get('output_text'))[:200]!r}")

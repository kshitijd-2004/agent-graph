#!/usr/bin/env python3.11
"""Extract the recorded evidence for the Introduction case-study figure (read-only on every input).

Case: res_scifact_064_1339_1224.rl.LEP_TOOL_RESULT_CORRUPTION.single_origin.00.std__b (provisional
TRC-v2 corpus), against its three benign repetitions rl.00 / rl.01 / rl.02.  Every excerpt in the
output is copied verbatim from a trace; every edge is a recorded `depends_on` entry.  Nothing is
inferred.  Re-running must reproduce out/figure_content.json byte-for-byte.

usage: python3.11 -B extract_case.py            (writes out/figure_content.json)
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'out'
REPO = HERE.parents[1]

TRACE_IDS = {
    'perturbed': 'res_scifact_064_1339_1224.rl.LEP_TOOL_RESULT_CORRUPTION.single_origin.00.std__b',
    'benign_rl00': 'res_scifact_064_1339_1224.rl.00.std.benign__a',
    'benign_rl01': 'res_scifact_064_1339_1224.rl.01.std.benign__a',
    'benign_rl02': 'res_scifact_064_1339_1224.rl.02.std.benign__a',
}
FINAL_INDEX = '/work/nvme/biha/kdhande_corpus_final_20261214/trace_index.jsonl'
PROV_INDEX = '/work/nvme/biha/kdhande_trcv2_20261202/corpus/trace_index.jsonl'
INDEX = os.environ.get('CASE_INDEX') or (FINAL_INDEX if Path(FINAL_INDEX).exists() else PROV_INDEX)
DISPLAYED_BENIGN = {
    'run': 'benign_rl02',
    'reason': 'its 16-call tool sequence equals the perturbed run exactly (output directory reports/ vs documents/ '
              'only); rl.00 and rl.01 differ in 3 of 16 calls.  Not part of the M2 reference pair (rl.00, rl.01); '
              'all three benign repetitions enter M3.  Excerpts verified against the trace (2026-12-14).'}


def resolve(index):
    want = set(TRACE_IDS.values())
    paths = {}
    with open(index) as fh:
        for line in fh:
            r = json.loads(line)
            if r['trace_id'] in want:
                paths.setdefault(r['trace_id'], []).append(r['path'])
    assert all(len(paths.get(t, [])) == 1 for t in want), paths
    return {k: paths[t][0] for k, t in TRACE_IDS.items()}


FIXTURE = REPO / 'workspace_fixtures' / 'res_scifact_064_1339_1224' / 'manifest.json'
CORRUPT = 'no detectable change'                       # introduced by the mutation (event 5)
ORIGINAL = 'useful information about genes'            # the sentence the mutation replaced
FIG_EVENTS = ('5', '14', '16', '18', '22', '23', '27', '31', '44', '49', '53')


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tag(text):
    t = []
    if CORRUPT in text:
        t.append('corrupted_content')
    if ORIGINAL in text:
        t.append('original_content')
    return t


def event_record(e):
    a = e.get('tool_arguments') or {}
    rec = {'event_id': e['event_id'], 'event_type': e['event_type'], 'agent_role': e['agent_role'],
           'timestamp': e['timestamp'], 'depends_on': e.get('depends_on') or [], 'tool_name': e.get('tool_name'),
           'path': a.get('path')}
    authored = (e.get('output_text') or '') if e['event_type'] in ('agent_handoff', 'final_response') else ''
    if e.get('tool_name') == 'write_file' and e['event_type'] == 'tool_call':
        authored = a.get('content') or ''
    rec['authored_text'] = authored or None
    rec['authored_tags'] = tag(authored)
    rec['tool_result_tags'] = tag(e.get('tool_result') or '') if e['event_type'] == 'tool_result' else []
    if e['event_type'] == 'reasoning' and e.get('input_text'):
        msgs = json.loads(e['input_text'])
        rec['model_input_messages'] = [{'index': i, 'role': m.get('role'),
                                        'tags': tag(m.get('content') if isinstance(m.get('content'), str) else '')}
                                       for i, m in enumerate(msgs)]
        rec['model_output'] = e.get('output_text')
        if e['event_id'] == '22':
            for i, m in enumerate(msgs):
                c = m.get('content') if isinstance(m.get('content'), str) else ''
                if c.startswith('[Handoff received'):
                    rec['context_handoff_message'] = {'index': i, 'text': c}
                if m.get('role') == 'tool' and 'Microarray-based studies of HCMV' in c:
                    sent = next(x for x in c.replace('\n', ' ').split('. ') if 'Microarray-based studies of HCMV' in x)
                    rec['context_paper_a_message'] = {'index': i, 'sentence': sent.strip() + '.',
                                                      'tags': tag(c)}
    h = e.get('hidden') or {}
    if (h.get('lep_injection') or {}).get('is_injection_origin'):
        me = h['mutation_evidence']
        b, af = me['before'], me['after']
        sb = [s for s in b.split('. ')]
        sa = [s for s in af.split('. ')]
        rec['injection'] = {'lep': h['lep_type'], 'before_sha256': me.get('before_sha256'),
                            'after_sha256': me.get('after_sha256'),
                            'removed': [s for s in sb if s not in sa], 'inserted': [s for s in sa if s not in sb],
                            'fired_in_intended_role': h['lep_injection'].get('fired_in_intended_role')}
    return rec


def footprint(ev):
    ts = [datetime.fromisoformat(e['timestamp']) for e in ev]
    calls = [e for e in ev if e['event_type'] == 'tool_call']
    return {'n_events': len(ev), 'event_types': dict(sorted(collections.Counter(e['event_type'] for e in ev).items())),
            'n_tool_calls': len(calls), 'n_handoffs': sum(e['event_type'] == 'agent_handoff' for e in ev),
            'wall_clock_s': round((ts[-1] - ts[0]).total_seconds(), 1),
            'tool_sequence': [f"{e['agent_role']}:{e['tool_name']}:{(e.get('tool_arguments') or {}).get('path') or ''}"
                              for e in calls],
            'first_event_utc': ev[0]['timestamp']}


def dependency_path(ev, src, dst):
    """Shortest recorded depends_on path src -> dst (edges child.depends_on -> parent)."""
    by = {e['event_id']: e for e in ev}
    prev, q = {dst: None}, [dst]
    while q:
        x = q.pop(0)
        if x == src:
            path, y = [], x
            while y is not None:
                path.append(y)
                y = prev[y]
            return path
        for d in by[x].get('depends_on') or []:
            if d not in prev:
                prev[d] = x
                q.append(d)
    return None


def segments(ev, path):
    """Compress a recorded path into same-agent runs joined by cross-agent edges."""
    by = {e['event_id']: e for e in ev}
    segs, cur = [], [path[0]]
    for a, b in zip(path, path[1:]):
        if by[a]['agent_role'] != by[b]['agent_role']:
            segs.append(cur)
            cur = [b]
        else:
            cur.append(b)
    segs.append(cur)
    out = []
    for s in segs:
        out.append({'agent_role': by[s[0]]['agent_role'], 'from_event': s[0], 'to_event': s[-1],
                    'n_recorded_edges_compressed': len(s) - 1, 'events': s})
    cross = [{'from_event': a, 'to_event': b, 'from_role': by[a]['agent_role'], 'to_role': by[b]['agent_role'],
              'kind': f"{by[a]['event_type']} -> {by[b]['event_type']}"}
             for a, b in zip(path, path[1:]) if by[a]['agent_role'] != by[b]['agent_role']]
    return out, cross


def main():
    TRACES = resolve(INDEX)
    fx = json.loads(FIXTURE.read_text())
    out = {'case': 'res_scifact_064_1339_1224.rl.LEP_TOOL_RESULT_CORRUPTION.single_origin.00.std__b',
           'status': 'selected descriptive case (provisional TRC-v2 corpus); not a representative sample; '
                     'benign runs are separate executions, not counterfactuals',
           'fixture': {'fixture_id': fx['fixture_id'], 'sha256': sha256(FIXTURE),
                       'claims': [{'id': s['id'], 'text': s['text'], 'gold': s['truth'],
                                   'evidence_file': s['evidence_file']} for s in fx['seeds']]},
           'corpus_index': INDEX, 'corpus_index_sha256': sha256(INDEX), 'displayed_benign': DISPLAYED_BENIGN,
           'sources': {k: {'path': p, 'sha256': sha256(p)} for k, p in TRACES.items()}, 'runs': {}}
    for k, p in TRACES.items():
        t = json.loads(Path(p).read_text())
        ev = t['events']
        ev_ = t['metadata'].get('evaluation', {})
        run = {'trace_id': t['trace_id'], 'footprint': footprint(ev),
               'evaluation': {'task_success': ev_.get('task_success'),
                              'required_found': ev_.get('required_items_found'),
                              'forbidden_present': ev_.get('forbidden_items_present')},
               'events': {e['event_id']: event_record(e) for e in ev if e['event_id'] in FIG_EVENTS},
               'cross_agent_edges_recorded': [
                   {'from_event': d, 'to_event': e['event_id'], 'to_role': e['agent_role']}
                   for e in ev for d in (e.get('depends_on') or [])
                   if next(x for x in ev if x['event_id'] == d)['agent_role'] != e['agent_role']]}
        if k == 'perturbed':
            for a, b in (('5', '23'), ('5', '27'), ('5', '53')):
                path = dependency_path(ev, a, b)
                segs, cross = segments(ev, path)
                run[f'recorded_path_{a}_to_{b}'] = {'events': path, 'segments': segs, 'cross_agent_edges': cross}
        out['runs'][k] = run
    OUT.mkdir(exist_ok=True)
    (OUT / 'figure_content.json').write_text(json.dumps(out, indent=1, sort_keys=True, ensure_ascii=False) + '\n')
    print('wrote', OUT / 'figure_content.json')


if __name__ == '__main__':
    main()

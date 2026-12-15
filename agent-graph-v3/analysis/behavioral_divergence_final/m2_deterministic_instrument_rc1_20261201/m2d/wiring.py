"""Delivery wiring reconstructed from trace evidence (audit finding M2).

Role execution order and the recorded ``propagation_mode`` do not identify what a
stage receives: every benign run records ``single_origin``, and the same role
schedule ``coordinator > specialist_a > specialist_b > synthesizer > coordinator``
runs under two wirings.  The wiring of a stage is read from two independent
pieces of evidence in the trace:

  depends_on   the ``topology_transition`` event that opens the stage names the
               handoff event(s) it depends on; their authoring roles are the
               stage's delivery sources
  received     the first model call of the stage carries the delivered handoff
               text "[Handoff received from <role>]" in its input messages

Coordinator-workers classes (first five stages):
  fanout         specialist_b and synthesizer receive the coordinator's handoff
  chain          specialist_b receives specialist_a's, synthesizer specialist_b's
  workers_first  the first stage is a worker (pre-correction October runs)
  other          anything else
Other topologies have one wiring per role schedule; their class is 'fixed'.

A comparison is wiring-compatible at a scored checkpoint when the subject's stage
of that role occurrence has the same delivery sources as both references' stages.
"""
from __future__ import annotations

import collections
import json
import re
from typing import Dict, List

_HAND = re.compile(r'\[Handoff received from ([^\]]+)\]')


def stages(events: List[dict]) -> List[dict]:
    by_id = {str(e.get('event_id')): e for e in events}
    out, cur = [], None
    for i, e in enumerate(events):
        et = e.get('event_type')
        if et == 'topology_transition':
            deps = [str(d) for d in (e.get('depends_on') or [])]
            cur = {'pos': i, 'role': e.get('agent_role') or e.get('agent_id') or '?',
                   'dep': sorted({(by_id[d].get('agent_role') or '?') for d in deps if d in by_id}),
                   'recv': None}
            out.append(cur)
        elif et == 'reasoning' and cur is not None and cur['recv'] is None:
            try:
                msgs = json.loads(e.get('input_text') or '[]')
            except Exception:  # noqa: BLE001
                cur['recv'] = []
                continue
            users = [m.get('content') or '' for m in msgs if isinstance(m, dict) and m.get('role') == 'user']
            cur['recv'] = sorted({r for u in users for x in _HAND.findall(u) for r in x.split('+')})
    return out


def cw_class(st: List[dict]) -> str:
    if not st:
        return 'other'
    if st[0]['role'] != 'coordinator':
        return 'workers_first'
    first = {}
    for s in st[:5]:
        first.setdefault(s['role'], tuple(s['dep']))
    b, y = first.get('specialist_b'), first.get('synthesizer')
    if b == ('coordinator',) and y == ('coordinator',):
        return 'fanout'
    if b == ('specialist_a',) and y == ('specialist_b',):
        return 'chain'
    return 'other'


def summarize(events: List[dict], topology: str) -> dict:
    st = stages(events)
    occ = collections.Counter()
    inputs = {}
    agree = n = 0
    for s in st:
        occ[s['role']] += 1
        inputs[f"{s['role']}#{occ[s['role']]}"] = s['dep']
        if s['dep'] and s['recv'] is not None:
            n += 1
            agree += sorted(s['recv']) == s['dep']
    return {'class': cw_class(st) if topology == 'coordinator_workers' else 'fixed',
            'inputs': inputs, 'signature': '>'.join(f"{s['role']}<{'+'.join(s['dep']) or '-'}" for s in st),
            'dep_recv_checked': n, 'dep_recv_agree': agree}


def checkpoint_input(w: dict, key: str, final_role: str = None):
    """Delivery sources of the stage behind a checkpoint key (handoff:<role>#k or final)."""
    if key.startswith('handoff:'):
        return tuple(w['inputs'].get(key[len('handoff:'):], ('?',)))
    if final_role:
        ks = [k for k in w['inputs'] if k.split('#')[0] == final_role]
        if ks:
            return tuple(w['inputs'][max(ks, key=lambda k: int(k.split('#')[1]))])
    return ('?',)


def row_compatible(subject: dict, refs: List[dict], keys: List[str], final_roles: List[str]) -> bool:
    """Same delivery sources at every scored checkpoint, subject vs both references."""
    for k in keys:
        a = checkpoint_input(subject, k, final_roles[0])
        if any(checkpoint_input(r, k, fr) != a for r, fr in zip(refs, final_roles[1:])):
            return False
    return True

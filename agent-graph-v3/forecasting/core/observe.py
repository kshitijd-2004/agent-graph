"""Observation boundary: raw AgentProp trace (schema 3.0.0) -> ``ObservedExecution`` + ``EvalMeta``.

This module is the ONLY place that reads raw trace dictionaries on behalf of models.  It is a
whitelist: a raw field reaches a model only if it is copied here.  Everything else -- in
particular the fields listed in :data:`PRIVILEGED_EVENT_FIELDS` and
:data:`PRIVILEGED_TRACE_FIELDS` -- is dropped.  ``tests/test_observe.py`` mutates every
privileged field and asserts the observed view is byte-identical.

Content policy (what text of an event is "observed")
---------------------------------------------------
user_input           ``input_text`` (the task prompt).
system_init          ``output_text`` (agent roster / topology announcement).
topology_transition  ``observable.handoff_summary`` (the routed handoff text, as delivered).
reasoning            the system/user messages NEWLY received by the acting agent since its
                     previous reasoning event (delta of the ``input_text`` chat-message list),
                     followed by ``output_text``.  Tool and assistant messages are excluded from
                     the delta because they are represented by their own tool_result / tool_call
                     events.  This is how a received handoff, including an appended
                     input-disregard note, enters the receiving agent's observed content.
tool_call            tool name and JSON-normalized arguments; for ``handoff`` the sender-authored
                     ``summary`` argument is dropped by default (``FLAGS['handoff_sender_view']``):
                     the delivered text is observed at the agent_handoff event instead.
tool_result          ``tool_result`` (falls back to ``output_text``).
agent_handoff        ``output_text`` (the runtime-delivered handoff message).
final_response       ``output_text``.
protocol_recovery    ``observable.reason``.

Every event's content depends only on that event and on earlier events of the same agent
(the reasoning delta), so content -- and any embedding of it -- is prefix-safe.

Clock: ``t_rel`` is seconds since the first event.  Absolute timestamps are not exposed because
they identify collection campaigns (which are confounded with benign/perturbed composition for
coordinator--workers).  ``EvalMeta.campaign`` (collection window x harness version; month kept as
``campaign_month``) and ``EvalMeta.wiring`` are derived in ``splits/strata.py`` for stratified
REPORTING and campaign splits only (docs/CONFOUNDS.md); models never see EvalMeta.  The handoff
visibility rule implements the receiver-visible observation model (docs/OBSERVATION_MODEL.md).
"""
from __future__ import annotations

import datetime as _dt
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .schema import (EVENT_TYPES, ROLE_SYSTEM, ROLE_USER, EvalMeta, ObservedEvent,
                     ObservedExecution)

#: Raw event fields that carry perturbation provenance, measurement, or identity information.
PRIVILEGED_EVENT_FIELDS = (
    'hidden',            # lep_type, injected, mutation_evidence, propagation_role, origins, ...
    'event_labels',      # is_injection_origin, consumes/forwards_perturbed_info, failure labels
    'provenance_ids',    # provenance annotations (empty on the corpus; excluded regardless)
    'trace_id',          # encodes LEP code, propagation mode and variant
    'input_hash', 'output_hash',
    'tool_call_id',      # backend-generated random identifier; carries no task information
    'source_entity_type', 'target_entity_type',  # empty on the corpus
)
#: Raw trace-level fields that are never observable (completed-execution or privileged).
PRIVILEGED_TRACE_FIELDS = ('trace_id', 'execution_id', 'variant', 'labels', 'metadata',
                           'injection_origin_count', 'num_events', 'file_path')
#: Only these metadata keys may become model-visible deployment context.
CONTEXT_KEYS = ('task_family', 'topology')

#: Content-policy switches.  Defaults define the primary observational setting; alternatives
#: exist for sensitivity analyses and are recorded in experiment manifests.
FLAGS = {
    # The sender-side handoff ``tool_call`` arguments carry the sender-authored ``summary``; the
    # ``agent_handoff`` event (and the following topology_transition / receiver prompt) carry the
    # DELIVERED text.  Audit of real traces (docs/LEAKAGE_AUDIT.md, sec. 3): the two are identical
    # in every benign, TRC, IPI and ID execution sampled, and differ ONLY under handoff
    # corruption.  Keeping both therefore adds no information except a deterministic
    # perturbation-identity channel (the in-transit mutation record).  Default 'delivered_only'
    # drops the ``summary`` argument of the handoff tool_call (target_agent, report_path and
    # source_paths are kept); 'sender_and_delivered' restores it for a sensitivity analysis.
    'handoff_sender_view': 'delivered_only',
}

_WS = re.compile(r'\s+')


def _maybe_json(v: Any) -> Any:
    """Decode (possibly doubly) JSON-encoded strings; return the input when it is not JSON."""
    for _ in range(2):
        if isinstance(v, str):
            s = v.strip()
            if s[:1] in ('{', '[', '"'):
                try:
                    v = json.loads(s)
                    continue
                except (ValueError, TypeError):
                    return v
        break
    return v


def _text(v: Any) -> str:
    v = _maybe_json(v)
    if v is None:
        return ''
    if isinstance(v, str):
        return v
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def norm_path(p: Any) -> Optional[str]:
    if not isinstance(p, str) or not p.strip():
        return None
    p = p.strip().replace('\\', '/')
    p = re.sub(r'^(\./)+', '', p)
    p = re.sub(r'/+', '/', p)
    return p


def _parse_ts(ts: Any) -> Optional[float]:
    if not isinstance(ts, str) or not ts:
        return None
    try:
        return _dt.datetime.fromisoformat(ts.replace('Z', '+00:00')).timestamp()
    except ValueError:
        return None


def _args(e: dict) -> dict:
    a = _maybe_json(e.get('tool_arguments'))
    return a if isinstance(a, dict) else {}


def _observable(e: dict) -> dict:
    o = _maybe_json(e.get('observable'))
    return o if isinstance(o, dict) else {}


def _messages(v: Any) -> Optional[List[dict]]:
    m = _maybe_json(v)
    if isinstance(m, list) and all(isinstance(x, dict) for x in m):
        return m
    return None


def _msg_text(m: dict) -> str:
    c = m.get('content')
    if isinstance(c, list):  # content parts
        c = '\n'.join(_text(x.get('text') if isinstance(x, dict) else x) for x in c)
    return f"[{m.get('role', '')}] {_text(c)}"


def _artifact_paths(etype: str, tool: Optional[str], args: dict) -> Tuple[Optional[str], Tuple[str, ...]]:
    """(primary artifact path, other referenced paths) named by a tool call / result."""
    primary = norm_path(args.get('path')) if etype in ('tool_call', 'tool_result') else None
    refs: List[str] = []
    if etype == 'tool_call' and tool in ('handoff', 'submit_final'):
        rp = norm_path(args.get('report_path'))
        if rp:
            primary = primary or rp
        for k in ('source_paths', 'files', 'paths'):
            v = args.get(k)
            if isinstance(v, list):
                refs.extend(p for p in (norm_path(x) for x in v) if p)
    return primary, tuple(sorted(set(r for r in refs if r != primary)))


def content_of(e: dict, etype: str, args: dict, obs: dict, reasoning_delta: str) -> str:
    if etype == 'user_input':
        return _text(e.get('input_text'))
    if etype == 'system_init':
        return _text(e.get('output_text'))
    if etype == 'topology_transition':
        return _text(obs.get('handoff_summary'))
    if etype == 'reasoning':
        out = _text(e.get('output_text'))
        return (reasoning_delta + ('\n' if reasoning_delta and out else '') + out).strip()
    if etype == 'tool_call':
        a = dict(args)
        if e.get('tool_name') == 'handoff' and FLAGS['handoff_sender_view'] == 'delivered_only':
            a.pop('summary', None)
        return f"{e.get('tool_name') or ''} {json.dumps(a, sort_keys=True, ensure_ascii=False)}"
    if etype == 'tool_result':
        r = e.get('tool_result')
        return _text(r if r is not None else e.get('output_text'))
    if etype in ('agent_handoff', 'final_response'):
        return _text(e.get('output_text'))
    if etype == 'protocol_recovery':
        return _text(obs.get('reason'))
    return _text(e.get('output_text'))


def observe_events(raw_events: Iterable[dict]) -> Tuple[ObservedEvent, ...]:
    """Convert raw events (in recorded order) to observed events.  Pure function of the list;
    the i-th output depends only on raw events 0..i."""
    out: List[ObservedEvent] = []
    id_to_idx: Dict[str, int] = {}
    t0: Optional[float] = None
    last_ts: float = 0.0
    role_of_agent: Dict[str, str] = {}
    last_msgs: Dict[str, List[dict]] = {}
    for i, e in enumerate(raw_events):
        etype = e.get('event_type') if e.get('event_type') in EVENT_TYPES else 'other'
        ts = _parse_ts(e.get('timestamp'))
        if ts is not None and t0 is None:
            t0 = ts
        t_rel = (ts - t0) if (ts is not None and t0 is not None) else last_ts
        t_rel = max(t_rel, last_ts)          # monotone clock (stream order is authoritative)
        last_ts = t_rel
        agent_id = str(e.get('agent_id') or '')
        role = str(e.get('agent_role') or '')
        if role:
            role_of_agent[agent_id] = role
        elif etype == 'user_input':
            role = ROLE_USER
        elif etype in ('system_init',) or e.get('source_entity_id') == 'system':
            role = ROLE_SYSTEM
        else:
            role = role_of_agent.get(agent_id, ROLE_SYSTEM)
        args = _args(e)
        obs = _observable(e)
        tool = e.get('tool_name') if etype in ('tool_call', 'tool_result') else None
        delta = ''
        if etype == 'reasoning':
            msgs = _messages(e.get('input_text'))
            if msgs is not None:
                prev = last_msgs.get(agent_id) or []
                new = msgs[len(prev):] if msgs[:len(prev)] == prev else msgs
                last_msgs[agent_id] = msgs
                delta = '\n'.join(_msg_text(m) for m in new if m.get('role') in ('system', 'user'))
            else:
                delta = _text(e.get('input_text'))
        primary, refs = _artifact_paths(etype, tool, args)
        deps = []
        for d in (e.get('depends_on') or []):
            j = id_to_idx.get(str(d))
            if j is not None and j < i:
                deps.append(j)
        ev = ObservedEvent(
            idx=i, event_id=str(e.get('event_id', i)), event_type=etype, t_rel=float(t_rel),
            role=role, agent_id=agent_id, tool_name=tool, artifact_path=primary, artifact_refs=refs,
            handoff_from=(obs.get('handoff_from') or None) if etype == 'agent_handoff' else None,
            handoff_to=(obs.get('handoff_to') or None) if etype == 'agent_handoff' else None,
            transition_mode=(obs.get('transition_mode') or None) if etype == 'topology_transition' else None,
            prior_stage=(obs.get('prior_stage') or None) if etype == 'topology_transition' else None,
            depends_on=tuple(sorted(set(deps))),
            content=content_of(e, etype, args, obs, delta),
            tool_error=bool(e.get('tool_error')),
            stage_event_index=e.get('stage_event_index') if isinstance(e.get('stage_event_index'), int) else None,
        )
        id_to_idx[ev.event_id] = i
        out.append(ev)
    return tuple(out)


def artifact_refs(raw_event: dict) -> Tuple[str, ...]:
    """Secondary artifact references of a handoff / submit tool call (e.g. ``source_paths``)."""
    etype = raw_event.get('event_type')
    return _artifact_paths(etype, raw_event.get('tool_name'), _args(raw_event))[1]


def observe_trace(trace: dict, uid: str) -> ObservedExecution:
    md = trace.get('metadata') or {}
    ctx = {k: str(md[k]) for k in CONTEXT_KEYS if isinstance(md.get(k), str)}
    return ObservedExecution(uid=uid, events=observe_events(trace.get('events') or []), context=ctx)


def eval_meta(trace: dict, uid: str, path: Optional[str] = None) -> EvalMeta:
    # Evaluation-only strata (generation campaign, delivery wiring): splits/strata.py.  They may
    # read privileged metadata (admission contract, timestamps) because EvalMeta never reaches a model.
    from ..splits.strata import campaign_info, wiring_signature
    md = trace.get('metadata') or {}
    leps = md.get('lep_codes') or []
    cond = 'benign' if (md.get('condition') == 'benign' or not leps) else 'perturbed'
    ci = campaign_info(trace)
    return EvalMeta(
        uid=uid, trace_id=str(trace.get('trace_id')), fixture_id=str(md.get('fixture_id')),
        task_family=str(md.get('task_family')), topology=str(md.get('topology')), condition=cond,
        lep=(leps[0] if leps else None), propagation_mode=md.get('propagation_mode'),
        repetition_index=md.get('repetition_index'), campaign=ci['campaign'],
        campaign_month=ci['campaign_month'],
        wiring=wiring_signature(trace.get('events') or [], md.get('topology')), path=path)

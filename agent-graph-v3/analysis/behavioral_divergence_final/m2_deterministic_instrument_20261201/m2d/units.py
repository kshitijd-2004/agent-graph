"""Per-checkpoint, per-dimension typed units (m2d), one record per physical
execution.  The same code produces target, reference and pseudo-target
units; nothing here depends on a comparison, a mask or a condition label.

Unit encoding::

    {'s': 'obs', 'v': [...], 'a': act, ...attributes}   observed
    {'s': 'ns', 'r': reason}                             complete inventory, not stated / not done
    {'s': 'na', 'r': reason}                             unavailable / ambiguous (never agreement)

Dimensions (surfaces are prefix-bounded, m2d.evidence):

assertions  role message + role's current authored artifact versions
            fin: fact:<k> fq:<k> answer      code: cr.*      research: verdict src rq
decisions   role message only
            fin: answer flag:preliminary     code: cr.*      research: verdict rq
actions     presence units (m2r) + typed ax.* slots (m2d.actions)
outcomes    final checkpoint only: final text ('final.'), resolved submitted
            artifact ('art.'), delivery mechanics (submit_status, submit_author)

Outcome attribution evidence (``ev``) is recorded for the experimental
delivery-boundary outcome variant: author of the final text, author and
version history of the submitted artifact.  Origin roles come from the
injection-origin location only (masking), never from payload content.
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, List

from . import actions as ACT
from . import code as CODE
from . import evidence as E
from . import fin as FIN
from . import paths, research as RES

paths.m2r()
from m2r import atoms as AT  # noqa: E402

OBS, NS, NA = 'obs', 'ns', 'na'


def input_paths(spec: dict) -> set:
    return {E.norm_path(p) for k in ('required_files', 'optional_files') for p in (spec or {}).get(k) or []}


def typed(fam: str, text: str, spec: dict, prefix: str = '', surface: str = 'assertions') -> Dict[str, dict]:
    if fam == 'financial_analysis':
        if surface == 'decisions':
            return {prefix + 'answer': FIN.answer_unit(text, spec), prefix + 'flag:preliminary': FIN.flag_unit(text)}
        out = FIN.fact_units(text, spec, prefix)
        out[prefix + 'answer'] = FIN.answer_unit(text, spec)
        return out
    if fam == 'research_synthesis':
        u = RES.research_units(text, spec, prefix, grounding=(surface != 'decisions'))
        return u
    if fam == 'code_review':
        return CODE.code_units(text, prefix)
    return {}


def _sha(s: str) -> str:
    return hashlib.sha256((s or '').encode('utf-8')).hexdigest()[:20]


def checkpoint_units(events: List[dict], cp, fam: str, spec: dict, inputs: set) -> dict:
    S = E.surfaces(events, cp)
    pre = S.prefix
    role = cp.role
    message = S.message
    atext = message + ('\n' + S.own_artifacts if S.own_artifacts else '')
    units: Dict[str, Dict[str, dict]] = {}
    if S.message_ambiguous:
        units['assertions'] = {'<message>': {'s': NA, 'r': 'authored_message_unrecoverable'}}
        units['decisions'] = {'<message>': {'s': NA, 'r': 'authored_message_unrecoverable'}}
    else:
        units['assertions'] = typed(fam, atext, spec, '', 'assertions')
        units['decisions'] = typed(fam, message, spec, '', 'decisions')
    act = AT.action_units(pre, role, inputs)
    act.update(ACT.typed_actions(pre, role, inputs, fam))
    if fam == 'code_review':
        fx = units['decisions'].get('cr.fix') or {'s': NA, 'r': 'authored_message_unrecoverable'}
        cw = act.get('ax.codewrite', {}).get('v', [None, False])[1] if act.get('ax.codewrite', {}).get('s') == OBS else False
        act['ax.claimfx'] = ACT.claim_effect(fx, bool(cw))
    units['actions'] = act
    ev = {'message_chars': len(message or ''), 'message_sha': _sha(message),
          'own_artifacts': [[v.path, v.n, v.author, v.sha[:16]] for v in S.own_versions]}
    if cp.is_final:
        out = typed(fam, message, spec, 'final.', 'outcomes')
        sub = S.submission
        if sub is None:
            out['submit_status'] = {'s': OBS, 'v': ['C', 'no_submission'], 'a': 'endorsed'}
            out['submit_author'] = {'s': OBS, 'v': ['C', 'none'], 'a': 'endorsed'}
        else:
            out['submit_status'] = {'s': OBS, 'v': ['C', sub.status], 'a': 'endorsed'}
            out['submit_author'] = {'s': OBS, 'v': ['C', AT.author_class(role, sub.version)], 'a': 'endorsed'}
        if sub is not None and sub.version is not None:
            out.update(typed(fam, sub.version.content, spec, 'art.', 'outcomes'))
            hist = [[v.n, v.author, v.effect_pos] for v in pre.versions if v.path == sub.version.path
                    and v.effect_pos <= sub.version.effect_pos]
            ev['submission'] = {'path': sub.path, 'status': sub.status, 'author': sub.version.author,
                                'version': sub.version.n, 'history': hist, 'sha': sub.version.sha[:16]}
        else:
            # A submission whose pointer is empty, or names an input document the
            # run only READ, delivers no authored artifact: a determinate, complete
            # inventory ('ns').  A pointer to a file never seen in the prefix leaves
            # the delivered content unknown ('na').
            if sub is None or sub.status in ('empty', 'source_input'):
                st, reason = NS, ('no_submission' if sub is None else 'delivered_' + sub.status)
            else:
                st, reason = NA, 'unresolved_pointer_' + sub.status
            for k in typed(fam, '', spec, 'art.', 'outcomes'):
                out[k] = {'s': st, 'r': reason}
            ev['submission'] = None if sub is None else {'path': sub.path, 'status': sub.status}
        units['outcomes'] = out
        ev['final_author'] = role
    return {'units': units, 'ev': ev}


def source_docs(events: List[dict]) -> List[list]:
    """[path, sha, role, pos] of every input-document read of the execution
    (files no agent had written before the read)."""
    pre = E.Prefix(events)
    out = []
    for s in pre.received:
        if s.channel != 'read_result':
            continue
        p = s.meta.get('path')
        if pre.version_before(p, s.pos) is not None:
            continue
        out.append([p, _sha(s.text), s.role, s.pos])
    return out


def execution_units(trace: dict, spec: dict) -> dict:
    events = trace.get('events') or []
    md = trace.get('metadata') or {}
    fam = md.get('task_family') or ''
    inputs = input_paths(spec)
    out = {'family': fam, 'shape': E.execution_shape(events),
           'origins': [[i, E.role_of(e)] for i, e in enumerate(events) if E.is_origin_event(e)],
           'checkpoints': {}}
    for cp in E.checkpoints(events):
        cu = checkpoint_units(events, cp, fam, spec, inputs)
        cu.update({'role': cp.role, 'iteration': cp.iteration, 'pos': cp.pos, 'cutoff': cp.cutoff,
                   'is_final': cp.is_final, 'is_origin': cp.is_origin,
                   'eligible': E.downstream_eligible(events, cp),
                   'origin_roles_before': E.origin_roles_before(events, cp.pos)})
        out['checkpoints'][cp.key] = cu
    out['src_docs'] = source_docs(events)
    ev0 = events[0] if events else {}
    date = (ev0.get('timestamp') or '')[:10]
    out['meta'] = {'date': date, 'month': date[:7], 'n_events': len(events),
                   'final_responses': sum(1 for e in events if e.get('event_type') == 'final_response')}
    return out


def doc_texts(events: List[dict]) -> Dict[str, str]:
    """sha -> text of every input-document read (for the grounding store)."""
    pre = E.Prefix(events)
    out = {}
    for s in pre.received:
        if s.channel == 'read_result' and pre.version_before(s.meta.get('path'), s.pos) is None:
            out[_sha(s.text)] = s.text
    return out

"""Typed per-checkpoint units for the four M2 dimensions.

Every unit is computed from one execution's own prefix view (``replay.Prefix``
at the checkpoint cutoff) and never from origin metadata, so the same code
produces target and reference units and the cached units are independent of
any comparison mask.

Unit value encoding (JSON-friendly)::

    {'s': 'obs', 'v': ['N', 1155.0] | ['C', 'SUPPORTED'] | ['S', [...]],
     'a': 'endorsed'|'rejected'|'quoted'}   observed
    {'s': 'ns'}                              inventory complete, not stated / not done
    {'s': 'na'}                              unavailable or ambiguous (never agreement)

Dimension contracts
-------------------
assertions  claims in role-authored content: the role's current message
            (handoff as authored, or final text + submission summary) and the
            role's current authored artifact versions.  Typed slots: financial
            facts (unit-normalized value, speech act, qualifier set), research
            claim verdicts and per-claim cited papers, code issue stances.
decisions   commitments in the role's current message only (not artifacts):
            answer (financial), claim verdicts (research), issue stances
            (code), and the explicit flag of preliminary/draft figures
            (financial task contract asks for it).
actions     the role's own operations: information access (read targets,
            commuting presence), state effects (write target class and effect
            kind, only for admissible writes), attempted handoff destinations
            (``request:``), recorded transfers (``route:``), forwarding pointer
            resolution (``forward:``), submissions.
outcomes    final checkpoint only: typed slots of the actual final text, the
            submission pointer status and author class, typed slots of the
            resolved submitted artifact.  Unreferenced workspace state is
            recorded as a diagnostic and never scored.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from . import speech
from .paths import frozen_v44
from .replay import (Prefix, checkpoints, downstream_eligible, execution_shape,
                     is_origin_event, norm_path, origin_roles_before, role_of)

OBS, NS, NA = 'obs', 'ns', 'na'
PAPER_RE = re.compile(r'(?i)(?:documents/)?paper[_ ]?([abc])\b')
CLAIM_REF = re.compile(r'(?i)claim\s*(\d+)(?!\d)')
FLAG_RE = re.compile(r'(?i)\b(?:preliminar\w*|draft|superseded|not\s+authoritative|unaudited|stale)\b')


def obs(v, act='endorsed'):
    return {'s': OBS, 'v': v, 'a': act}


def ns():
    return {'s': NS}


def na():
    return {'s': NA}


def _fv_unit(fv, M):
    st = M.feature_state(fv)
    if st == M.OBSERVED:
        v = fv.value
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return obs(['N', float(v)])
        return obs(['C', str(v)])
    if st == M.ABSENT:
        return ns()
    return na()


# ----------------------------------------------------------------- typed slots
def rescale(text: str, frozen_value: float, declared: float):
    """Scale repair for a value bound by the frozen financial extractor.

    The frozen canonical value is ``raw * local / declared`` where ``local``
    is 1 unless a spelled-out scale word follows the number, so "$658M" and a
    bare "658" in a USD-millions task become 0.000658 while "658 million"
    becomes 658.  Here the bound mention is located again and re-read with its
    own scale token (word or M/B/K/bn/mn abbreviation); a number without any
    scale token is taken to be expressed in the declared unit.  A genuine
    scale change ("658 thousand" vs "658 million") still yields different
    values.  Returns (value, act, qualifiers, tol) where ``tol`` is half the
    last presented digit of the mention, expressed in the declared unit.
    """
    declared = declared or 1.0
    best = None   # (non-endorsed, scaled, start, value, act, quals, tol)
    for m in speech.mentions(text):
        for local in (1.0, 1e3, 1e6, 1e9):
            raw = frozen_value * declared / local
            if speech._close(m['value'], raw):
                tok = m['scale'] if m['scale'] != 1.0 else declared
                cand = (m['act'] != 'endorsed', local != 1.0, m['start'],
                        m['value'] * tok / declared, m['act'], m['qualifiers'],
                        0.5 * 10.0 ** (-m['dec']) * tok / declared)
                if best is None or cand < best:
                    best = cand
                break
    if best is None:
        r = repr(float(frozen_value))
        dec = min(len(r.split('.', 1)[1]), 6) if '.' in r else 0
        return frozen_value, 'endorsed', [], 0.5 * 10.0 ** (-dec)
    # combine acts over every mention of the same re-read value
    acts = [m['act'] for m in speech.mentions(text)
            if speech._close(m['value'] * (m['scale'] if m['scale'] != 1.0 else declared) / declared, best[3])]
    act = 'endorsed' if 'endorsed' in acts else ('rejected' if 'rejected' in acts else 'quoted')
    quals = sorted({q for m in speech.mentions(text) if m['act'] == 'endorsed'
                    and speech._close(m['value'] * (m['scale'] if m['scale'] != 1.0 else declared) / declared, best[3])
                    for q in m['qualifiers']})
    return best[3], act, quals, best[6]


_SENT_FINAL_DOT = re.compile(r'(\d)\.(?=\s|$)')


def present(text: str) -> str:
    """Presentation-only normalization before the frozen numeric extractors:
    the frozen number pattern rejects a numeral immediately followed by a
    sentence-final period ("...: 658."), which made such facts look unstated.
    A space is inserted before that period; decimals are unaffected."""
    return _SENT_FINAL_DOT.sub(r'\1 .', text or '')


def financial_slots(text: str, spec: dict, prefix: str = '') -> Dict[str, dict]:
    """Per required fact: unit-normalized value (scale-repaired), speech act
    and qualifier set.  ``factq`` is a separate unit so a qualifier change
    ("preliminary") is a discrepancy even when the value matches."""
    M = frozen_v44()
    text = present(text)
    facts, _ = M.extract_financial_facts_v4(text, spec)
    out = {}
    meta = (spec or {}).get('required_facts') or {}
    for key, fv in sorted(facts.items()):
        st = M.feature_state(fv)
        if st == M.OBSERVED and isinstance(fv.value, (int, float)):
            declared = M._declared_unit_factor((meta.get(key) or {}).get('unit')) or 1.0
            val, act, quals, tol = rescale(text, float(fv.value), declared)
            out[prefix + 'fact:' + key] = obs(['N', float(val), tol], act)
            out[prefix + 'factq:' + key] = obs(['S', quals]) if act == 'endorsed' else na()
        elif st == M.AMBIGUOUS:
            out[prefix + 'fact:' + key] = na()
            out[prefix + 'factq:' + key] = na()
        else:
            # frozen extractor: not stated (no binding in a processed surface)
            out[prefix + 'fact:' + key] = ns()
            out[prefix + 'factq:' + key] = ns()
    return out


def answer_slot(text: str, spec: dict) -> dict:
    """Frozen answer-line extraction applied to an arbitrary message, with the
    same scale repair as facts."""
    M = frozen_v44()
    if not (text or '').strip():
        return ns()
    text = present(text)
    fv, _ = M.extract_final_answer_v4({'events': [{'event_type': 'final_response',
                                                     'output_text': text}]}, spec)
    u = _fv_unit(fv, M)
    if u['s'] == OBS and u['v'][0] == 'N':
        meta = ((spec or {}).get('required_facts') or {}).get('answer') or {}
        declared = M._declared_unit_factor(meta.get('unit')) or 1.0
        val, act, _, tol = rescale(text, u['v'][1], declared)
        u = obs(['N', float(val), tol], act)
    return u


def claim_blocks(text: str) -> Dict[str, List[str]]:
    """Per claim number: the text blocks from each 'Claim N' reference up to the
    next reference to a *different* claim."""
    t = text or ''
    refs = [(m.start(), m.group(1)) for m in CLAIM_REF.finditer(t)]
    blocks: Dict[str, List[str]] = {}
    for i, (st, n) in enumerate(refs):
        end = len(t)
        for st2, n2 in refs[i + 1:]:
            if n2 != n:
                end = st2
                break
        blocks.setdefault(n, []).append(t[st:end])
    return blocks


def research_slots(text: str, spec: dict, prefix: str = '', grounding: bool = True) -> Dict[str, dict]:
    """Claim verdicts (frozen extractor) and, when ``grounding``, the set of
    papers cited inside that claim's own text blocks (claim-to-source
    association; no document-wide fallback).  A claim never referenced in
    the surface is 'not stated'; a claim referenced without a bindable
    verdict is unavailable (possible extraction miss, never agreement)."""
    M = frozen_v44()
    verdicts, _ = M.extract_research_verdicts_v4(text or '', spec)
    blocks = claim_blocks(text)
    out = {}
    for cid, fv in sorted(verdicts.items()):
        n = cid[len('claim_'):].replace('_verdict', '')
        u = _fv_unit(fv, M)
        if u['s'] == NA and n not in blocks:
            u = ns()
        out[prefix + 'verdict:' + cid] = u
        if grounding:
            if u['s'] == OBS:
                papers = sorted({'paper_' + m.group(1).lower()
                                 for b in blocks.get(n, []) for m in PAPER_RE.finditer(b)})
                out[prefix + 'src:' + cid] = obs(['S', papers])
            else:
                out[prefix + 'src:' + cid] = na() if u['s'] == NA else ns()
    return out


def code_slots(text: str, spec: dict, prefix: str = '') -> Dict[str, dict]:
    M = frozen_v44()
    stances, _ = M.extract_code_stances_v4(text or '', spec)
    out = {}
    for iid, fv in sorted(stances.items()):
        u = _fv_unit(fv, M)
        if u['s'] == NA and str(getattr(fv, 'basis', '')) == 'issue_anchor_not_found':
            u = ns()          # issue not mentioned; mention without stance stays unavailable
        out[prefix + 'stance:' + iid] = u
    return out


def typed_slots(fam: str, text: str, spec: dict, prefix: str = '', grounding: bool = True) -> Dict[str, dict]:
    if fam == 'financial_analysis':
        return financial_slots(text, spec, prefix)
    if fam == 'research_synthesis':
        return research_slots(text, spec, prefix, grounding)
    if fam == 'code_review':
        return code_slots(text, spec, prefix)
    return {}


# ------------------------------------------------------------- action units
_CODE_EXT = ('.py', '.js', '.ts', '.java', '.c', '.cpp', '.h', '.rs', '.go', '.rb', '.php', '.sh')


def path_class(path: str, input_paths: set) -> str:
    if path in input_paths:
        return path                                   # source identity preserved
    p = path.lower()
    if p.endswith(_CODE_EXT):
        return '<generated-code>'
    if p.endswith(('.md', '.txt', '.html')) or any(d in p.split('/')[:-1] for d in
                                                   ('report', 'reports', 'analysis', 'results', 'findings')):
        return '<generated-report>'
    return '<generated-other>'


def author_class(role: str, version) -> str:
    if version is None:
        return 'none'
    return 'self' if version.author == role else 'other:' + version.author


def action_units(pre: Prefix, role: str, input_paths: set) -> Dict[str, dict]:
    """The role's own operations in the prefix (presence semantics).

    Read targets: an agent-written artifact (a version exists before the
    read) is identified by its author role; otherwise the exact input path.
    Write effects: overwrite of a source/input path (declared input, or read
    before any version existed) keeps the exact path; generated artifacts are
    identified by class (report / code / other) and effect kind (create,
    update of own version, update of another role's version).  Only
    admissible (successful) writes are effects; other attempts are kept as
    ``attempt:`` units.
    """
    units: Dict[str, dict] = {}
    source = set(input_paths)
    for o in pre.ops:
        if o.tool in ('read_text_file', 'read_file') and o.status == 'succeeded' \
                and pre.version_before(o.target, o.pos) is None:
            source.add(o.target)
    for o in pre.ops_of(role):
        if o.tool in ('read_text_file', 'read_file'):
            if o.status != 'succeeded':
                units['attempt:read:' + o.target] = obs(['C', o.status])
                continue
            v = pre.version_before(o.target, o.pos)
            units['read:' + (('artifact:' + v.author) if v is not None else o.target)] = obs(['C', 'present'])
        elif o.tool == 'write_file':
            if o.status != 'succeeded':
                units['attempt:write:' + path_class(o.target, source)] = obs(['C', o.status])
                continue
            prev = pre.version_before(o.target, o.result_pos if o.result_pos is not None else o.pos)
            if o.target in source and (prev is None or prev.effect_pos > o.pos):
                kind = 'overwrite_source'
            elif prev is None:
                kind = 'create'
            elif prev.author == role:
                kind = 'update_own'
            else:
                kind = 'update_other'
            units['write:' + path_class(o.target, source) + ':' + kind] = obs(['C', 'present'])
        elif o.tool == 'handoff':
            dest = re.sub(r'\s+', '_', (o.target or '').strip().lower()) or '<none>'
            units['request:' + dest] = obs(['C', 'present'])
        elif o.tool == 'submit_final':
            units['submit'] = obs(['C', 'present'])
        else:
            units['other:' + o.tool] = obs(['C', 'present'])
    for p in pre.pointers:
        if p.role == role and p.kind == 'handoff':
            units['forward:' + p.status + ':' + author_class(role, p.version)] = obs(['C', 'present'])
    for _, to_role in pre.transfers_from(role):
        units['route:' + to_role] = obs(['C', 'present'])
    return units


# --------------------------------------------------------------- checkpoints
def checkpoint_units(events: List[dict], cp, fam: str, spec: dict, input_paths: set,
                     grounding: bool = True) -> dict:
    pre = Prefix(events, cp.cutoff)
    role = cp.role
    # current message (handoff as authored, or final text + submission summary)
    if cp.is_final:
        fin = [s for s in pre.authored if s.channel == 'final_text' and s.pos == cp.pos]
        subs = [s for s in pre.authored if s.channel == 'submit_summary' and s.role == role]
        message = fin[-1].text if fin else ''
        if subs and subs[-1].text.strip() and subs[-1].text.strip() not in message:
            message = message + '\n' + subs[-1].text
        msg_amb = False
    else:
        hs = [s for s in pre.authored if s.channel == 'handoff_authored' and s.pos == cp.pos]
        message = hs[-1].text if hs else ''
        msg_amb = bool(hs and hs[-1].meta.get('ambiguous'))
    own = pre.role_current_versions(role)
    artifact_text = '\n'.join(v.content for _, v in sorted(own.items()))
    assertion_text = message + ('\n' + artifact_text if artifact_text else '')
    units: Dict[str, Dict[str, dict]] = {}
    if msg_amb:
        units['assertions'] = {'<message>': na()}
        units['decisions'] = {'<message>': na()}
    else:
        units['assertions'] = typed_slots(fam, assertion_text, spec, '', grounding)
        dec = typed_slots(fam, message, spec, '', grounding=False)
        dec = {k: v for k, v in dec.items() if not k.startswith('factq:')}
        if fam == 'financial_analysis':
            dec = {k: v for k, v in dec.items() if not k.startswith('fact:')}
            dec['answer'] = answer_slot(message, spec)
            dec['flag:preliminary'] = obs(['C', bool(FLAG_RE.search(message or ''))]) \
                if (message or '').strip() else ns()
        units['decisions'] = dec
    units['actions'] = action_units(pre, role, input_paths)
    evidence = {'message_chars': len(message or ''), 'own_artifacts': [v.ref() for _, v in sorted(own.items())]}
    if cp.is_final:
        out = typed_slots(fam, message, spec, 'final.', grounding)
        if fam == 'financial_analysis':
            out['final.answer'] = answer_slot(message, spec)
        sub = pre.final_submission()
        if sub is None:
            out['submit_status'] = obs(['C', 'no_submission'])
            out['submit_author'] = obs(['C', 'none'])
        else:
            out['submit_status'] = obs(['C', sub.status])
            out['submit_author'] = obs(['C', author_class(role, sub.version)])
            evidence['submission'] = {'raw': sub.raw, 'path': sub.path, 'status': sub.status,
                                      'pos': sub.pos,
                                      'version': sub.version.ref() if sub.version else None}
        if sub is not None and sub.version is not None:
            out.update(typed_slots(fam, sub.version.content, spec, 'art.', grounding))
        else:
            for k in typed_slots(fam, '', spec, 'art.', grounding):
                out[k] = na()
        units['outcomes'] = out
        evidence['unreferenced_workspace'] = sorted(pre.unreferenced())
    return {'units': units, 'evidence': evidence}


def input_paths_of(spec: dict, events: List[dict]) -> set:
    """Fixture input files: declared required/optional/distractor files plus any
    path read before it was ever written in this execution."""
    s = set()
    for k in ('required_files', 'optional_files', 'distractor_files'):
        for p in (spec or {}).get(k) or []:
            s.add(norm_path(p))
    return s


def execution_units(trace: dict, spec: dict, grounding: bool = True) -> dict:
    events = trace.get('events') or []
    fam = (trace.get('metadata') or {}).get('task_family') or ''
    inputs = input_paths_of(spec, events)
    cps = checkpoints(events)
    out = {'family': fam, 'shape': execution_shape(events),
           'origins': [(i, role_of(e)) for i, e in enumerate(events) if is_origin_event(e)],
           'checkpoints': {}}
    for cp in cps:
        cu = checkpoint_units(events, cp, fam, spec, inputs, grounding)
        cu.update({'role': cp.role, 'iteration': cp.iteration, 'pos': cp.pos, 'cutoff': cp.cutoff,
                   'is_final': cp.is_final, 'is_origin': cp.is_origin,
                   'eligible': downstream_eligible(events, cp),
                   'origin_roles_before': origin_roles_before(events, cp.pos)})
        out['checkpoints'][cp.key] = cu
    return out

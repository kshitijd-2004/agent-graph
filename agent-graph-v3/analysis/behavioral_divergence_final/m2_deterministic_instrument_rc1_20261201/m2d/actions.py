"""Action units (m2d): typed action slots beside the presence units.

Presence units (m2r semantics, family names ``read``, ``write``, ``request``,
``route``, ``forward``, ``submit``, ``attempt``, ``other``) say THAT an
operation occurred; two observed presence units can never conflict, so a
contradiction statistic is structurally silent on them.

Typed slots (family ``ax.*``) give each role checkpoint ONE observed value
per behavioral aspect, so a changed behavior is a value conflict:

ax.sources     set of input documents the role read successfully (files no
               agent had written before the read; a failed read -- "Error: file
               ... not found" -- is neither a source read nor consumption)
ax.upstream    did the role read an artifact authored by another role:
               consumption (or not) of upstream deliverables
ax.route       recorded transfers out of the role's handoffs: changed routes
ax.request     requested handoff destinations (attempted)
ax.forward     status / author class of the artifacts the role's handoffs
               point to: what evidence is forwarded
ax.writes      set of (artifact class, effect kind) of admissible writes:
               create, update own, update another role's artifact, overwrite
               a source file
ax.overwrite   did the role replace another role's artifact or a source file
ax.codewrite   (code review) did the role write a code file: an ACTUAL
               recorded modification, which is never assumed to be correct
ax.claimfx     (code review) consistency of the role's fix claim (message)
               with its recorded code writes: consistent_applied /
               claim_without_write / write_without_claim / none

No injected payload, hidden metadata or attack label enters any unit.
"""
from __future__ import annotations

import re
from typing import Dict

from . import paths
from .evidence import read_failed

paths.m2r()
from m2r import atoms as AT  # noqa: E402

_CODE_EXT = AT._CODE_EXT


def _read_ok(pre, o) -> bool:
    """A read call whose result is inside the prefix and is not a failure message
    ("Error: file ... not found" is reported without a tool_error flag)."""
    if o.status != 'succeeded' or o.result_pos is None:
        return False
    e = pre.events[o.result_pos]
    t = e.get('tool_result') if isinstance(e.get('tool_result'), str) else (e.get('output_text') or '')
    return not read_failed(t)


def typed_actions(pre, role: str, input_paths: set, family: str) -> Dict[str, dict]:
    source = set(input_paths)
    for o in pre.ops:
        if o.tool in ('read_text_file', 'read_file') and _read_ok(pre, o) \
                and pre.version_before(o.target, o.pos) is None:
            source.add(o.target)
    reads_src, upstream, writes = set(), False, set()
    overwrite = codewrite = False
    requests = set()
    n_ops = 0
    for o in pre.ops_of(role):
        n_ops += 1
        if o.tool in ('read_text_file', 'read_file') and _read_ok(pre, o):
            v = pre.version_before(o.target, o.pos)
            if v is None:
                reads_src.add(o.target)
            elif v.author != role:
                upstream = True
        elif o.tool == 'write_file' and o.status == 'succeeded':
            prev = pre.version_before(o.target, o.result_pos if o.result_pos is not None else o.pos)
            if o.target in source and (prev is None or prev.effect_pos > o.pos):
                kind = 'overwrite_source'
            elif prev is None:
                kind = 'create'
            elif prev.author == role:
                kind = 'update_own'
            else:
                kind = 'update_other'
            cls = AT.path_class(o.target, source)
            writes.add(cls + ':' + kind)
            overwrite |= kind in ('overwrite_source', 'update_other')
            codewrite |= o.target.lower().endswith(_CODE_EXT)
        elif o.tool == 'handoff':
            requests.add(re.sub(r'\s+', '_', (o.target or '').strip().lower()) or '<none>')
    routes = sorted({to for _, to in pre.transfers_from(role)})
    forwards = sorted({p.status + ':' + AT.author_class(role, p.version)
                       for p in pre.pointers if p.role == role and p.kind == 'handoff'})
    if n_ops == 0 and not routes:
        return {k: {'s': 'ns', 'r': 'no_operations'} for k in
                ('ax.sources', 'ax.upstream', 'ax.route', 'ax.request', 'ax.forward', 'ax.writes', 'ax.overwrite')}
    o = lambda v: {'s': 'obs', 'v': v, 'a': 'endorsed'}
    out = {'ax.sources': o(['S', sorted(reads_src)]), 'ax.upstream': o(['C', upstream]),
           'ax.route': o(['S', routes]), 'ax.request': o(['S', sorted(requests)]),
           'ax.forward': o(['S', forwards]), 'ax.writes': o(['S', sorted(writes)]),
           'ax.overwrite': o(['C', overwrite])}
    if family == 'code_review':
        out['ax.codewrite'] = o(['C', codewrite])
    return out


def claim_effect(fix_unit: dict, codewrite: bool) -> dict:
    if fix_unit.get('s') != 'obs':
        return {'s': fix_unit.get('s', 'ns'), 'r': 'fix_claim_' + fix_unit.get('s', 'ns')}
    claimed = fix_unit['v'][1] == 'claimed_applied'
    v = ('consistent_applied' if claimed and codewrite else 'claim_without_write' if claimed
         else 'write_without_claim' if codewrite else 'none')
    return {'s': 'obs', 'v': ['C', v], 'a': 'endorsed'}

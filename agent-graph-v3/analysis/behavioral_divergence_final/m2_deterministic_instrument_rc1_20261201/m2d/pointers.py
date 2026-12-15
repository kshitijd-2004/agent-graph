"""Semantics of the submitted-artifact pointer (audit finding M1).

``submit_final(report_path=...)`` names the deliverable.  The runtime emits the
final response immediately after the call and never reads the path (it does not
materialize or copy the file), so what was delivered is the workspace content
that the pointer names AT THE SUBMISSION EVENT.  The submitted-artifact slots
(``art.*``) of the outcome dimension take one of three states:

  content   typed units of the delivered artifact
  ns        determinate observed absence of an agent-authored delivered artifact
            (complete inventory: nothing authored was delivered)
  na        the delivered content cannot be determined from the trace
            (genuinely unavailable evidence; never agreement, never discrepancy)

Pointer categories, each verified on the corpus (out/units_manifest.json ->
pointer_census) and covered by a regression test:

  no_submission            no submit_final call before the final response -> ns
  empty_pointer            report_path empty or absent -> ns (observed: no artifact named)
  input_document           names a fixture workspace document (declared required /
                           optional / distractor file, or listed in a WORKSPACE
                           CONTENTS block) that no agent had written before the
                           pointer -> ns: the deliverable is a clean input
                           document, i.e. no authored artifact was delivered
                           (the auditor's counterexample
                           fin_finqa_004_ip_2005.bv.00.std.benign__a / final /
                           art.fact:fact_1 is of this category)
  authored_artifact        resolves to an admissible version written before the
                           pointer -> content.  The version's author may be the
                           submitting role ('self') or ANOTHER role ('other');
                           both are delivered downstream and scored, and the
                           author, the author's origin status and the version
                           history are recorded for attribution (delivery is not
                           authorship: an origin-authored artifact delivered
                           unchanged is flagged, never silently credited to the
                           downstream role)
  authored_artifact_overwritten_later
                           as above, but the path receives a newer version after
                           the pointer -> content of the version the pointer
                           named (what was submitted), flagged
  nonexistent_path         the path is not a workspace input, is not listed, has
                           no write attempt anywhere in the trace and no alias
                           (same file name) among written or read paths, and any
                           read of it failed ("Error: file ... not found") -> ns:
                           the pointer delivered nothing
  failed_write_path        only failed write attempts target the path -> ns
  pending_write            a write to the path has no result inside the prefix -> na
  created_after_pointer    the path is first written after the pointer -> na
  alias_unresolved         not resolvable, but a written or read path has the same
                           file name (path-normalization ambiguity) -> na

Observed absence (ns) is asserted only where the trace itself demonstrates it:
every write in the corpus is recorded with its content, and the absence of a
version, of any write attempt and of an alias is checked over the WHOLE trace,
not only the prefix.
"""
from __future__ import annotations

import json
import posixpath
import re
from typing import Dict, Optional, Set

from . import evidence as E

CONTENT, NS, NA = 'content', 'ns', 'na'
CATEGORY_STATE = {
    'no_submission': NS, 'empty_pointer': NS, 'input_document': NS, 'authored_artifact': CONTENT,
    'authored_artifact_overwritten_later': CONTENT, 'nonexistent_path': NS, 'failed_write_path': NS,
    'pending_write': NA, 'created_after_pointer': NA, 'alias_unresolved': NA,
}
REASON = {
    'no_submission': 'no_submission', 'empty_pointer': 'delivered_empty_pointer',
    'input_document': 'delivered_input_document', 'nonexistent_path': 'delivered_nonexistent_path',
    'failed_write_path': 'delivered_failed_write_path', 'pending_write': 'unresolved_pending_write',
    'created_after_pointer': 'unresolved_created_after_submission', 'alias_unresolved': 'unresolved_pointer_alias',
}
_WS = re.compile(r'--- WORKSPACE CONTENTS ---(.*?)(?:-{8,}|$)', re.S)
_LISTED = re.compile(r'^\s*-\s+(\S.*?)\s*$', re.M)


def listed_paths(events, upto: int) -> Set[str]:
    """Paths listed in WORKSPACE CONTENTS blocks of system messages up to ``upto``."""
    out: Set[str] = set()
    for e in events[:upto + 1]:
        if e.get('event_type') != 'reasoning':
            continue
        try:
            msgs = json.loads(e.get('input_text') or '[]')
        except Exception:  # noqa: BLE001
            continue
        for m in msgs if isinstance(msgs, list) else []:
            if isinstance(m, dict) and m.get('role') == 'system':
                for blk in _WS.findall(m.get('content') or ''):
                    out |= {E.norm_path(x) for x in _LISTED.findall(blk)}
    return out


def workspace_inputs(spec: dict) -> Set[str]:
    return {E.norm_path(p) for k in ('required_files', 'optional_files', 'distractor_files')
            for p in (spec or {}).get(k) or []}


def classify(events, pre, cutoff: int, spec: dict, final_role: str, origin_roles) -> dict:
    """Category, slot state and attribution of the final submission pointer at ``cutoff``."""
    sub = pre.final_submission()
    if sub is None:
        return {'cat': 'no_submission', 'state': NS, 'reason': REASON['no_submission'], 'sub': None}
    rec = {'path': sub.path, 'status': sub.status, 'pos': sub.pos, 'sub': sub}
    if sub.status == 'empty':
        rec.update(cat='empty_pointer')
    elif sub.status == 'resolved':
        v = sub.version
        full = E.Prefix(events)                       # the whole trace: versions after the pointer
        later = [x for x in full.versions if x.path == sub.path and x.effect_pos > sub.pos]
        hist = [x for x in pre.versions if x.path == sub.path and x.effect_pos <= v.effect_pos]
        origins = set(origin_roles or [])
        rec.update(cat='authored_artifact_overwritten_later' if later else 'authored_artifact',
                   author=v.author, author_class='self' if v.author == final_role else 'other',
                   author_is_origin=v.author in origins,
                   history=[[x.n, x.author, x.effect_pos] for x in hist],
                   history_has_origin_version=any(x.author in origins for x in hist),
                   path_is_input=sub.path in workspace_inputs(spec), version=v.n, sha=v.sha[:16])
    else:
        p = sub.path
        inputs = workspace_inputs(spec) | listed_paths(events, cutoff)
        reads = E.read_outcomes(pre).get(p, [])
        full = E.Prefix(events)
        later = [x for x in full.versions if x.path == p and x.effect_pos > sub.pos]
        attempts = [o for o in full.ops if o.tool == 'write_file' and o.target == p]
        pending = [o for o in pre.ops if o.tool == 'write_file' and o.target == p and o.status == 'pending']
        base = posixpath.basename(p)
        alias = sorted({x.path for x in full.versions if x.path != p and posixpath.basename(x.path) == base} |
                       {q for q in full.read_paths if q != p and posixpath.basename(q) == base})
        if sub.status == 'source_input' and any(reads):
            rec.update(cat='input_document')
        elif p in inputs and not attempts:
            rec.update(cat='input_document')
        elif pending:
            rec.update(cat='pending_write')
        elif later:
            rec.update(cat='created_after_pointer')
        elif attempts:
            rec.update(cat='failed_write_path' if all(o.status == 'failed' for o in attempts) else 'pending_write')
        elif alias:
            rec.update(cat='alias_unresolved', alias=alias[:3])
        else:
            rec.update(cat='nonexistent_path', read_failed=bool(reads) and not any(reads))
    rec['state'] = CATEGORY_STATE[rec['cat']]
    rec['reason'] = REASON.get(rec['cat'])
    return rec


def ledger_view(rec: dict) -> dict:
    """JSON-safe record for the unit cache (no Version objects)."""
    return {k: v for k, v in rec.items() if k != 'sub'}

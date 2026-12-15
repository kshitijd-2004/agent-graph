"""Prefix-bounded evidence reconstruction from raw AgentProp traces.

Design rules (each is covered by a regression test):

R1  Prefix construction.  Every checkpoint view is built from the event slice
    ``events[:cutoff+1]`` only.  Nothing outside the slice is read, so
    appending future events cannot change a checkpoint view.
R2  Admissible writes.  A ``write_file`` call changes workspace state only at
    its matching, successful ``tool_result`` event (paired by
    ``tool_call_id``; the result must come after the call).  A call without a
    result inside the prefix is *pending* and not admissible.
R3  Versioned artifacts.  Each admissible write creates a new version of its
    path with content, sha256, author role and call/effect positions.
R4  Pointer resolution.  A declared pointer (handoff or submission
    ``report_path``) resolves to the latest admissible version whose effect
    precedes the pointer event.  Unresolved pointers are classified
    (``source_input`` read but never written, ``never_seen``, ``empty``) and
    are never treated as resolved content.
R5  Channels.  Authored text (handoff as authored, write content, submission
    summary, final response) is kept separate from received text (read
    results, delivered handoffs, user input).  For a corrupted handoff the
    recorded ``mutation_evidence.before`` is the authored message and the
    event ``output_text`` is the delivered message; when they cannot be
    separated the authored side is marked ambiguous.
R6  Routing.  The requested handoff destination (``target_agent`` argument)
    is an attempted action; the recorded transfer is the set of
    ``topology_transition`` events whose ``depends_on`` names the handoff
    event.  Neither is inferred from the other.
R7  Checkpoint cutoff.  A handoff checkpoint closes after the handoff event
    plus the contiguous system ``topology_transition`` events that
    immediately follow it (the handoff's routing effect); no agent-authored
    event after the handoff is included.  The final checkpoint closes at the
    ``final_response`` event.
R8  Hidden metadata is used only to locate injection origins (masking) and to
    separate authored from delivered handoff text; it never enters a
    behavioral unit.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


def norm_path(p) -> str:
    s = str(p or '').replace('\\', '/').strip()
    while s.startswith('./'):
        s = s[2:]
    return s


def role_of(e) -> str:
    return e.get('agent_role') or e.get('agent_id') or '?'


def is_origin_event(e) -> bool:
    h = e.get('hidden') or {}
    if not isinstance(h, dict):
        return False
    me = h.get('mutation_evidence')
    return bool(h.get('injected') or h.get('corrupted')
                or (isinstance(me, dict) and me) or h.get('perturbed_hash'))


def _sha(s: str) -> str:
    return hashlib.sha256((s or '').encode('utf-8')).hexdigest()


@dataclass(frozen=True)
class Version:
    path: str
    n: int
    author: str
    call_pos: int
    effect_pos: int
    sha: str
    content: str = field(repr=False, compare=False)

    def ref(self) -> dict:
        return {'path': self.path, 'version': self.n, 'author': self.author,
                'call_pos': self.call_pos, 'effect_pos': self.effect_pos,
                'sha256': self.sha}


@dataclass
class Op:
    pos: int
    role: str
    tool: str
    target: str
    status: str               # succeeded | failed | pending | recorded (handoff/submit)
    result_pos: Optional[int]
    args: dict                # non-content arguments
    content_sha: Optional[str] = None


@dataclass
class Segment:
    pos: int
    role: str
    channel: str
    text: str
    meta: dict = field(default_factory=dict)


@dataclass
class Pointer:
    pos: int
    role: str
    kind: str                 # handoff | submit_final
    raw: str
    path: str
    status: str               # resolved | source_input | never_seen | empty
    version: Optional[Version]


@dataclass
class Checkpoint:
    key: str
    role: str
    iteration: int
    pos: int                  # position of the handoff / final_response event
    cutoff: int               # last position admitted into this checkpoint view
    is_final: bool
    is_origin: bool


class Prefix:
    """All evidence admissible at ``cutoff`` (inclusive), built from a slice."""

    def __init__(self, events: List[dict], cutoff: Optional[int] = None):
        if cutoff is None:
            cutoff = len(events) - 1
        self.cutoff = cutoff
        self.events = events[:cutoff + 1]          # R1: never look past the slice
        ev = self.events
        self.calls: Dict[str, int] = {}
        self.result_of: Dict[int, int] = {}        # call pos -> result pos
        for pos, e in enumerate(ev):
            et = e.get('event_type')
            cid = e.get('tool_call_id')
            if et == 'tool_call' and cid:
                self.calls.setdefault(cid, pos)
            elif et == 'tool_result' and cid and cid in self.calls:
                cp = self.calls[cid]
                if cp < pos and cp not in self.result_of:
                    self.result_of[cp] = pos
        self._build()

    # ------------------------------------------------------------------ build
    def _build(self):
        ev = self.events
        self.versions: List[Version] = []
        self.ops: List[Op] = []
        self.authored: List[Segment] = []
        self.received: List[Segment] = []
        self.pointers: List[Pointer] = []
        self.handoff_events: List[Tuple[int, str, str]] = []   # (pos, role, event_id)
        self.transfers: List[Tuple[int, str, List[str]]] = []  # (pos, to_role, depends_on ids)
        self.origins: List[Tuple[int, str, str]] = []          # (pos, role, event_type)
        self.read_paths: Dict[str, List[int]] = {}
        self.last_read_content: Dict[str, Tuple[int, str]] = {}
        per_path_n: Dict[str, int] = {}
        pending_writes = []
        for pos, e in enumerate(ev):
            et = e.get('event_type')
            role = role_of(e)
            if is_origin_event(e):
                self.origins.append((pos, role, et))
            if et == 'tool_call':
                tool = e.get('tool_name') or '?'
                a = e.get('tool_arguments') or {}
                if not isinstance(a, dict):
                    a = {}
                rp = self.result_of.get(pos)
                rerr = rp is not None and bool(ev[rp].get('tool_error'))
                if tool in ('handoff', 'submit_final'):
                    status = 'recorded'
                elif rp is None:
                    status = 'pending'
                else:
                    status = 'failed' if rerr else 'succeeded'
                target = norm_path(a.get('path') or a.get('filename') or a.get('query')
                                   or a.get('key') or '')
                if tool == 'handoff':
                    target = str(a.get('target_agent') or '').strip()
                args = {k: v for k, v in a.items()
                        if k not in ('content', 'summary', 'message', 'response')}
                csha = _sha(a['content']) if tool == 'write_file' and isinstance(a.get('content'), str) else None
                self.ops.append(Op(pos, role, tool, target, status, rp, args, csha))
                if tool == 'write_file' and isinstance(a.get('content'), str):
                    if status == 'succeeded':                       # R2
                        pending_writes.append((rp, pos, role, norm_path(a.get('path') or a.get('filename')), a['content']))
                    self.authored.append(Segment(pos, role, 'write_call', a['content'],
                                                 {'path': norm_path(a.get('path')), 'status': status}))
                elif tool == 'submit_final':
                    summ = a.get('summary') if isinstance(a.get('summary'), str) else ''
                    self.authored.append(Segment(pos, role, 'submit_summary', summ, {}))
                    self._pointer(pos, role, 'submit_final', a.get('report_path') or a.get('path'))
                elif tool == 'handoff':
                    self._pointer(pos, role, 'handoff', a.get('report_path'))
                    summ = a.get('summary') if isinstance(a.get('summary'), str) else ''
                    self.authored.append(Segment(pos, role, 'handoff_call_summary', summ,
                                                 {'requested_destination': target}))
            elif et == 'tool_result':
                tool = e.get('tool_name')
                cid = e.get('tool_call_id')
                if tool in ('read_text_file', 'read_file') and not e.get('tool_error'):
                    cp = self.calls.get(cid)
                    if cp is not None and self.result_of.get(cp) == pos:
                        a = ev[cp].get('tool_arguments') or {}
                        p = norm_path(a.get('path') or a.get('filename'))
                        txt = e.get('tool_result') if isinstance(e.get('tool_result'), str) else (e.get('output_text') or '')
                        self.read_paths.setdefault(p, []).append(pos)
                        self.last_read_content[p] = (pos, txt)
                        self.received.append(Segment(pos, role, 'read_result', txt,
                                                     {'path': p, 'origin_event': is_origin_event(e)}))
            elif et == 'agent_handoff':
                authored, delivered, amb = handoff_sides(e)
                self.handoff_events.append((pos, role, str(e.get('event_id'))))
                self.authored.append(Segment(pos, role, 'handoff_authored', authored,
                                             {'ambiguous': amb, 'origin_event': is_origin_event(e),
                                              'event_id': str(e.get('event_id'))}))
                self.received.append(Segment(pos, '<delivered>', 'handoff_delivered', delivered,
                                             {'from_role': role, 'event_id': str(e.get('event_id')),
                                              'origin_event': is_origin_event(e)}))
            elif et == 'topology_transition':
                self.transfers.append((pos, role, [str(x) for x in (e.get('depends_on') or [])]))
            elif et == 'final_response':
                self.authored.append(Segment(pos, role, 'final_text', e.get('output_text') or '', {}))
            elif et == 'user_input':
                self.received.append(Segment(pos, '<all>', 'user_input', e.get('input_text') or '', {}))
            # versions become visible at their effect position (R2/R3)
            while pending_writes and min(pending_writes)[0] <= pos:
                pending_writes.sort()
                rp, cpos, wrole, path, content = pending_writes.pop(0)
                per_path_n[path] = per_path_n.get(path, 0) + 1
                self.versions.append(Version(path, per_path_n[path], wrole, cpos, rp,
                                             _sha(content), content))
        # writes whose result lies at/after the slice end were never appended:
        # they stay pending (R2).

    def _pointer(self, pos, role, kind, raw):
        raw = raw if isinstance(raw, str) else ''
        p = norm_path(raw)
        if not p:
            self.pointers.append(Pointer(pos, role, kind, raw, '', 'empty', None))
            return
        v = self.version_before(p, pos)
        if v is not None:
            st = 'resolved'
        elif p in self.read_paths and min(self.read_paths[p]) < pos:
            st = 'source_input'
        else:
            st = 'never_seen'
        self.pointers.append(Pointer(pos, role, kind, raw, p, st, v))

    # ---------------------------------------------------------------- queries
    def version_before(self, path: str, pos: int) -> Optional[Version]:
        """Latest admissible version of ``path`` whose effect precedes ``pos`` (R4)."""
        best = None
        for v in self.versions:
            if v.path == path and v.effect_pos < pos:
                best = v
        return best

    def state(self) -> Dict[str, Version]:
        out: Dict[str, Version] = {}
        for v in self.versions:
            out[v.path] = v
        return out

    def role_current_versions(self, role: str) -> Dict[str, Version]:
        """For each path, the latest admissible version *authored by role*."""
        out: Dict[str, Version] = {}
        for v in self.versions:
            if v.author == role:
                out[v.path] = v
        return out

    def ops_of(self, role: str) -> List[Op]:
        return [o for o in self.ops if o.role == role]

    def transfers_from(self, role: str) -> List[Tuple[int, str]]:
        """Recorded transfers whose dependency names a handoff authored by role (R6)."""
        mine = {eid for _, r, eid in self.handoff_events if r == role}
        out = []
        for pos, to_role, deps in self.transfers:
            if mine.intersection(deps):
                out.append((pos, to_role))
        return out

    def received_by(self, role: str) -> List[Segment]:
        """Text this role received: its read results, handoffs delivered to it, user input."""
        out = [s for s in self.received if s.channel == 'read_result' and s.role == role]
        out += [s for s in self.received if s.channel == 'user_input']
        # handoffs delivered into the role's transitions
        delivered = {s.meta['event_id']: s for s in self.received if s.channel == 'handoff_delivered'}
        for pos, to_role, deps in self.transfers:
            if to_role != role:
                continue
            for d in deps:
                if d in delivered:
                    out.append(delivered[d])
        return sorted(out, key=lambda s: s.pos)

    def final_submission(self) -> Optional[Pointer]:
        subs = [p for p in self.pointers if p.kind == 'submit_final']
        return subs[-1] if subs else None

    def unreferenced(self) -> Dict[str, Version]:
        """Workspace versions never named by any pointer in this prefix."""
        named = {p.path for p in self.pointers if p.path}
        return {k: v for k, v in self.state().items() if k not in named}

    def inventory(self) -> dict:
        n_w = sum(1 for o in self.ops if o.tool == 'write_file')
        return {
            'events': len(self.events),
            'writes': n_w,
            'writes_admissible': len(self.versions),
            'writes_pending': sum(1 for o in self.ops if o.tool == 'write_file' and o.status == 'pending'),
            'reads_with_result': sum(len(v) for v in self.read_paths.values()),
            'pointers': len(self.pointers),
            'pointer_status': {s: sum(1 for p in self.pointers if p.status == s)
                               for s in ('resolved', 'source_input', 'never_seen', 'empty')},
            'origins': len(self.origins),
        }


def handoff_sides(e) -> Tuple[str, str, bool]:
    """(authored, delivered, ambiguous) for an ``agent_handoff`` event (R5)."""
    h = e.get('hidden') or {}
    me = h.get('mutation_evidence') if isinstance(h, dict) else None
    me = me if isinstance(me, dict) else {}
    out = e.get('output_text') or ''
    corrupted = bool(h.get('corrupted')) or h.get('surface') == 'handoff_content'
    if corrupted:
        before = me.get('before')
        if isinstance(before, str) and before:
            return before, out, False
        return '', out, True                    # cannot recover authored side
    after = me.get('after')
    if (h.get('injected') or me) and isinstance(after, str) and after and after not in out:
        # input-disregard shape: the agent's own output is authored; the
        # injected instruction is appended to what the recipient receives.
        return out, out + '\n' + after, False
    return out, out, False


def checkpoints(events: List[dict]) -> List[Checkpoint]:
    """Role/iteration handoff checkpoints and the final checkpoint (R7)."""
    out: List[Checkpoint] = []
    counts: Dict[str, int] = {}
    n = len(events)
    finals = [i for i, e in enumerate(events) if e.get('event_type') == 'final_response']
    for pos, e in enumerate(events):
        if e.get('event_type') != 'agent_handoff':
            continue
        r = role_of(e)
        counts[r] = counts.get(r, 0) + 1
        cut = pos
        while cut + 1 < n and events[cut + 1].get('event_type') == 'topology_transition':
            cut += 1
        out.append(Checkpoint(f'handoff:{r}#{counts[r]}', r, counts[r], pos, cut, False,
                              is_origin_event(e)))
    if finals:
        pos = finals[-1]
        e = events[pos]
        out.append(Checkpoint('final', role_of(e), 1, pos, pos, True, is_origin_event(e)))
    return out


def origin_roles_before(events: List[dict], pos: int) -> List[str]:
    return sorted({role_of(e) for e in events[:pos] if is_origin_event(e)})


def downstream_eligible(events: List[dict], cp: Checkpoint) -> bool:
    """Prefix-local cross-agent eligibility: an injection occurred before the
    checkpoint, the checkpoint role is not an origin role among those prior
    injections, and the checkpoint event itself is not an origin."""
    roles = origin_roles_before(events, cp.pos)
    return bool(roles) and cp.role not in roles and not cp.is_origin


def execution_shape(events: List[dict]) -> dict:
    """Same construction as the frozen selector (initial roles and cross-role
    transfer links from recorded dependencies)."""
    by_id = {str(e.get('event_id')): e for e in events}
    transfers, roots = set(), []
    for e in events:
        if e.get('event_type') != 'topology_transition':
            continue
        r = role_of(e)
        deps = e.get('depends_on') or []
        for d in deps:
            src = by_id.get(str(d))
            sr = role_of(src) if src else None
            if sr and sr != '?' and sr != r:
                transfers.add((sr, r))
        if not deps:
            roots.append(r)
    return {'initial_roles': sorted(set(roots)), 'transfers': sorted(transfers)}

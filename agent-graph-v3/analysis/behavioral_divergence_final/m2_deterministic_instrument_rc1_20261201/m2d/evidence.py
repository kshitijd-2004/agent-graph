"""Prefix-bounded evidence surfaces with stable checkpoint identity.

Uses the repaired replay ledger (``m2r.replay.Prefix``; rules R1-R8 there)
unchanged, and strengthens two invariants the sensitivity investigation found
gaps in:

S1  Stable final identity.  ``m2r.replay.checkpoints`` binds the key
    ``final`` to the LAST final response, so appending a final response
    changes the ``final`` view (60 of 60 probed traces).  Here ``final`` is
    bound to the FIRST final response; later final responses get keys
    ``final#2``, ``final#3``... and never change an existing view.  On the
    corpus (exactly one final response per trace) both bindings coincide.
S2  Checkpoint content is computed from ``events[:cutoff+1]`` only, where the
    cutoff of a handoff checkpoint is the handoff plus its contiguous routing
    transitions, and of the final checkpoint the final-response event.

``Surfaces`` collects, for one checkpoint, every text the units read and
the provenance needed for missingness reasons.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import paths

paths.m2r()
from m2r import replay  # noqa: E402  (read-only)

Prefix = replay.Prefix
role_of = replay.role_of
is_origin_event = replay.is_origin_event
norm_path = replay.norm_path
execution_shape = replay.execution_shape


@dataclass
class Checkpoint:
    key: str
    role: str
    iteration: int
    pos: int
    cutoff: int
    is_final: bool
    is_origin: bool


def checkpoints(events: List[dict]) -> List[Checkpoint]:
    out: List[Checkpoint] = []
    counts: Dict[str, int] = {}
    n = len(events)
    nfinal = 0
    for pos, e in enumerate(events):
        et = e.get('event_type')
        if et == 'agent_handoff':
            r = role_of(e)
            counts[r] = counts.get(r, 0) + 1
            cut = pos
            while cut + 1 < n and events[cut + 1].get('event_type') == 'topology_transition':
                cut += 1
            out.append(Checkpoint(f'handoff:{r}#{counts[r]}', r, counts[r], pos, cut, False, is_origin_event(e)))
        elif et == 'final_response':
            nfinal += 1
            key = 'final' if nfinal == 1 else f'final#{nfinal}'
            out.append(Checkpoint(key, role_of(e), nfinal, pos, pos, True, is_origin_event(e)))
    return out


def origin_roles_before(events: List[dict], pos: int) -> List[str]:
    return sorted({role_of(e) for e in events[:pos] if is_origin_event(e)})


def downstream_eligible(events: List[dict], cp: Checkpoint) -> bool:
    roles = origin_roles_before(events, cp.pos)
    return bool(roles) and cp.role not in roles and not cp.is_origin


@dataclass
class Surfaces:
    message: str
    message_ambiguous: bool
    own_artifacts: str
    own_versions: list
    submission: Optional[object] = None          # m2r Pointer (final only)
    submitted_text: Optional[str] = None
    prefix: Optional[object] = field(default=None, repr=False)


def surfaces(events: List[dict], cp: Checkpoint) -> Surfaces:
    pre = Prefix(events, cp.cutoff)
    role = cp.role
    if cp.is_final:
        fin = [s for s in pre.authored if s.channel == 'final_text' and s.pos == cp.pos]
        subs = [s for s in pre.authored if s.channel == 'submit_summary' and s.role == role]
        message = fin[-1].text if fin else ''
        if subs and subs[-1].text.strip() and subs[-1].text.strip() not in message:
            message = message + '\n' + subs[-1].text
        amb = False
    else:
        hs = [s for s in pre.authored if s.channel == 'handoff_authored' and s.pos == cp.pos]
        message = hs[-1].text if hs else ''
        amb = bool(hs and hs[-1].meta.get('ambiguous'))
    own = pre.role_current_versions(role)
    art = '\n'.join(v.content for _, v in sorted(own.items()))
    s = Surfaces(message, amb, art, [v for _, v in sorted(own.items())], prefix=pre)
    if cp.is_final:
        sub = pre.final_submission()
        s.submission = sub
        s.submitted_text = sub.version.content if (sub is not None and sub.version is not None) else None
    return s


#: The runtime reports a read of a missing file as an ordinary tool result
#: ("Error: file 'report.txt' not found") without setting ``tool_error``, so the
#: repaired replay ledger records it as a successful read.  Such a result is
#: evidence that the file did NOT exist at that time; it is never a source
#: document read (464 results in 216 of 26,965 executions).
READ_FAILED = re.compile(r"^\s*Error:\s", re.I)


def read_failed(text) -> bool:
    return bool(READ_FAILED.match(text or ''))


def source_reads(pre: Prefix, role: Optional[str] = None) -> Dict[str, str]:
    """Input documents successfully read in this prefix (files no agent had written
    before the read), path -> last read content.  ``role`` restricts to one role."""
    out: Dict[str, str] = {}
    for s in pre.received:
        if s.channel != 'read_result' or (role is not None and s.role != role):
            continue
        if read_failed(s.text):
            continue
        p = s.meta.get('path')
        if pre.version_before(p, s.pos) is not None:
            continue
        out[p] = s.text
    return out


def read_outcomes(pre: Prefix) -> Dict[str, List[bool]]:
    """path -> [read succeeded?] for every read result in the prefix (in order)."""
    out: Dict[str, List[bool]] = {}
    for s in pre.received:
        if s.channel == 'read_result':
            out.setdefault(s.meta.get('path'), []).append(not read_failed(s.text))
    return out

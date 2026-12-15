"""Checkpoint positions, restated from the frozen M2 instrument.

Source of truth: ``analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201/
m2d/evidence.py::checkpoints`` (with ``m2r.replay.role_of``).  Restated (not imported) so that
the forecasting package does not import the measurement code at training time;
``tests/test_checkpoints.py`` cross-checks this restatement against the frozen implementation
when it is importable.

Definition (m2d-1.0.0-rc1):
  * every ``agent_handoff`` event at stream position ``pos`` is a checkpoint with key
    ``handoff:{role}#{n}`` (``n`` = 1-based count of handoffs by that role so far); its CUTOFF is
    ``pos`` extended over the contiguous ``topology_transition`` events that immediately follow;
  * the FIRST ``final_response`` is checkpoint ``final`` (later ones ``final#k``), cutoff = pos;
  * role = ``agent_role`` or ``agent_id`` or ``'?'`` (raw fields, as in m2r).

M2 at checkpoint u depends only on ``events[: cutoff(u) + 1]``.

Issue position (forecasting addition, not part of m2d)
-----------------------------------------------------
The runtime emits a checkpoint event in response to the acting agent's ISSUING tool call, which is
the event immediately before it: ``tool_call handoff`` -> ``agent_handoff`` and
``tool_call submit_final`` -> ``final_response`` (same agent).  The issuing call already carries
the checkpoint's content: ``submit_final.summary`` is the final answer (real-trace audit,
docs/LABELS.md sec. 3.1), and ``handoff.summary`` is the sender-side handoff text (dropped from
the default observation, restored by the sender-view sensitivity).  ``issue(u)`` is the position of
that call when it immediately precedes ``pos(u)`` and is made by the same agent, else ``pos(u)``.
The forecasting boundary ``checkpoint_issue`` (default) is ``t < issue(l)``, and every
execution's eligible prefixes end before ``issue(final)`` (:func:`final_issue_pos`), so no
forecasting prefix contains any part of the checkpoint act it forecasts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Union

from .schema import ObservedEvent


@dataclass(frozen=True)
class Checkpoint:
    key: str
    role: str
    iteration: int
    pos: int        # position of the checkpoint event (handoff or final response)
    cutoff: int     # last position of the checkpoint's prefix view
    is_final: bool
    issue: int = -1  # position of the issuing tool call (pos - 1), or pos when there is none


#: checkpoint event type -> tool whose call issues it
ISSUING_TOOL = {'agent_handoff': 'handoff', 'final_response': 'submit_final'}


def _role_raw(e: dict) -> str:
    return e.get('agent_role') or e.get('agent_id') or '?'


def checkpoints(events: Sequence[Union[dict, ObservedEvent]]) -> List[Checkpoint]:
    """Checkpoints of a raw event list (dicts) or of an observed event tuple.

    For observed events the role is ``ObservedEvent.role`` when the raw role was set, which
    coincides with the raw rule for handoff events (handoffs always carry ``agent_role`` on
    the corpus).  Positions and cutoffs depend only on event types and therefore agree exactly.
    """
    def etype(e):
        return e.get('event_type') if isinstance(e, dict) else e.event_type

    def role(e):
        return _role_raw(e) if isinstance(e, dict) else (e.role or e.agent_id or '?')

    def issue(pos):
        return issue_pos(events, pos)

    out: List[Checkpoint] = []
    counts: Dict[str, int] = {}
    n = len(events)
    nfinal = 0
    for pos, e in enumerate(events):
        et = etype(e)
        if et == 'agent_handoff':
            r = role(e)
            counts[r] = counts.get(r, 0) + 1
            cut = pos
            while cut + 1 < n and etype(events[cut + 1]) == 'topology_transition':
                cut += 1
            out.append(Checkpoint(f'handoff:{r}#{counts[r]}', r, counts[r], pos, cut, False, issue(pos)))
        elif et == 'final_response':
            nfinal += 1
            key = 'final' if nfinal == 1 else f'final#{nfinal}'
            out.append(Checkpoint(key, role(e), nfinal, pos, pos, True, issue(pos)))
    return out


def handoff_cutoffs(events: Sequence[ObservedEvent]) -> List[int]:
    """Cutoff positions c(u) of handoff checkpoints -- the handoff-level prediction times.

    Prefix-safety note: the cutoff of a handoff extends over FOLLOWING transition events, so
    whether position t is a handoff cutoff is known only once event t+1 is observed (or the
    stream has ended).  This affects only WHICH instances exist in the handoff-level setting,
    never the inputs of a prediction; the instance's input is still ``events[: t + 1]``.
    """
    return [c.cutoff for c in checkpoints(events) if not c.is_final]


def first_final_pos(events: Sequence[Union[dict, ObservedEvent]]) -> int:
    """Position of the first final response, or len(events) when there is none."""
    for c in checkpoints(events):
        if c.is_final:
            return c.pos
    return len(events)


def _field(e, k):
    return e.get(k) if isinstance(e, dict) else getattr(e, k, None)


def issue_pos(events: Sequence[Union[dict, ObservedEvent]], pos: int) -> int:
    """Position of the tool call that issued the checkpoint event at ``pos`` (``pos - 1`` when that
    event is the same agent's ``handoff`` / ``submit_final`` call), else ``pos``."""
    if pos <= 0 or pos >= len(events):
        return pos
    e, p = events[pos], events[pos - 1]
    tool = ISSUING_TOOL.get(_field(e, 'event_type'))
    if (tool is not None and _field(p, 'event_type') == 'tool_call' and _field(p, 'tool_name') == tool
            and str(_field(p, 'agent_id') or '') == str(_field(e, 'agent_id') or '')):
        return pos - 1
    return pos


def final_issue_pos(events: Sequence[Union[dict, ObservedEvent]]) -> int:
    """Start of the final-answer act: the issuing ``submit_final`` call of the first final response
    (or the final response itself when it has none); ``len(events)`` when there is no final
    response.  Prefixes ending at or after this position already contain the final answer."""
    for c in checkpoints(events):
        if c.is_final:
            return c.issue
    return len(events)


#: end of every execution's eligible prefixes (``labels.instances``)
INSTANCE_ENDS = ('final_issue', 'final_event')


def instance_end(events: Sequence[Union[dict, ObservedEvent]], mode: str = 'final_issue') -> int:
    """First position that may NOT carry a prediction instance in any execution.

    final_issue  (default) the issuing submit_final call of the first final response
    final_event  the first final response itself (legacy; prefixes ending on submit_final already
                 contain the final answer)"""
    if mode == 'final_issue':
        return final_issue_pos(events)
    if mode == 'final_event':
        return first_final_pos(events)
    raise ValueError(f'unknown instance_end {mode!r}; expected one of {INSTANCE_ENDS}')

"""Evaluation-only strata of an execution: generation CAMPAIGN and delivery WIRING.

Both are ``EvalMeta`` fields (filled by ``core.observe.eval_meta``).  They are used for split
settings (``within_campaign``, ``heldout_campaign``), stratified reporting and the confound audit
(``scripts/confound_audit.py``, docs/CONFOUNDS.md).  They are NEVER model inputs.

Campaign
--------
No raw trace records a campaign or run identifier: the workflow configuration (model, temperature,
sharing / memory / verification modes, limits), the system descriptor and the task prompts are
identical across collection periods, and ``attempt_id`` is a random per-attempt UUID.  Two pieces
of evidence do identify a generation campaign:

  collection window  the date of the first event.  Collection happened in three windows separated
                     by gaps of >= 10 days (provisional corpus: 2026-10-03..10-26, 11-11..11-20,
                     11-30..12-02); within a window no gap exceeds 4 days.  Calendar MONTH is a
                     poor proxy: it splits the TRC-v2 rerun (Nov 30 / Dec 2) across two months and
                     pools its Nov-30 half with the November production runs.
  harness version    ``metadata.admission_contract`` (admission protocol, recorded workflow
                     configuration) is absent from the earliest October runs (Oct 3-7 on a sample)
                     and present in every later run: a recorded harness difference.

``campaign`` = window label, with suffix ``_preadmission`` for runs without an admission contract:
``oct_preadmission``, ``oct``, ``nov``, ``rerun`` on the provisional corpus.  ``campaign_month``
(``YYYY-MM`` of the first event) is kept for comparison.  Window boundaries
(:data:`CAMPAIGN_WINDOWS`) are data-derived; :func:`segment_dates` recomputes the gap
segmentation over a corpus and :func:`check_windows` verifies that the boundaries agree with it
(``confound_audit.py`` runs the check and reports any disagreement).

Wiring
------
Who delivers to whom, read from trace STRUCTURE (never from a timestamp): every stage opens with a
``topology_transition`` whose ``depends_on`` names the handoff event(s) delivered to the stage; the
authoring roles of those handoffs are the stage's delivery sources.  This restates
``m2d/wiring.py`` (``stages`` / ``cw_class``) of the frozen M2 instrument, whose calls ledger
carries the same class (``wiring[0]``) for every perturbed target.  ``transition_mode`` and
``prior_stage`` are constant per stage position within a topology on the sampled corpus and do
not enter the label.

  coordinator_workers  cw_fanout         coordinator first; specialist_b and synthesizer receive
                                         the coordinator's handoff
                       cw_chain          coordinator first; specialist_b receives specialist_a's
                                         handoff and synthesizer specialist_b's
                       cw_workers_first  the first stage is a worker (early-October runs)
                       cw_other          anything else (m2d 'other', incl. no stage)
  branch_and_verify    bv_standard       the first two stages open without delivery, the third
                                         receives both earlier roles' handoffs
                       bv_other / bv_undetermined (fewer than three stages)
  review_loop          rl_standard       every stage after the first receives exactly the previous
                                         stage's handoff
                       rl_other / rl_undetermined (fewer than two stages)
  other topologies     other

Coordinator-first = {cw_fanout, cw_chain}.
"""
from __future__ import annotations

import datetime as _dt
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: (label, first date of the window, inclusive).  A date belongs to the last window starting on
#: or before it; dates before the first window get ``None``.
CAMPAIGN_WINDOWS: Tuple[Tuple[str, str], ...] = (('oct', '2026-10-01'), ('nov', '2026-11-01'),
                                                 ('rerun', '2026-11-25'))
#: minimum gap (days without any execution) that separates two collection windows
MIN_GAP_DAYS = 7
PREADMISSION_SUFFIX = '_preadmission'
CAMPAIGN_FIELDS = ('campaign', 'campaign_window', 'campaign_month')
WIRING_PREFIX = {'coordinator_workers': 'cw', 'branch_and_verify': 'bv', 'review_loop': 'rl'}
COORDINATOR_FIRST = frozenset({'cw_fanout', 'cw_chain'})

Stage = Tuple[str, Tuple[str, ...]]          # (role opening the stage, sorted delivery-source roles)


# ------------------------------------------------------------------------------------ campaign
def first_timestamp(events: Iterable) -> Optional[str]:
    for e in events or ():
        ts = e.get('timestamp') if isinstance(e, Mapping) else None
        if isinstance(ts, str) and ts:
            return ts
    return None


def campaign_month(ts: Optional[str]) -> Optional[str]:
    return ts[:7] if isinstance(ts, str) and len(ts) >= 7 else None


def campaign_window(ts: Optional[str], windows: Sequence[Tuple[str, str]] = CAMPAIGN_WINDOWS) -> Optional[str]:
    if not isinstance(ts, str) or len(ts) < 10:
        return None
    d = ts[:10]
    lab = None
    for name, start in sorted(windows, key=lambda w: w[1]):
        if d >= start:
            lab = name
    return lab


def harness_of(trace: Mapping) -> str:
    """Recorded harness version: the admission-contract version, or 'pre_admission'."""
    ac = (trace.get('metadata') or {}).get('admission_contract')
    if isinstance(ac, Mapping) and ac:
        return str(ac.get('version') or 'admission_unversioned')
    return 'pre_admission'


def campaign_label(window: Optional[str], harness: str) -> Optional[str]:
    if window is None:
        return None
    return window + (PREADMISSION_SUFFIX if harness == 'pre_admission' else '')


def campaign_info(trace: Mapping, windows: Sequence[Tuple[str, str]] = CAMPAIGN_WINDOWS) -> Dict[str, Optional[str]]:
    ts = first_timestamp(trace.get('events') or ())
    h = harness_of(trace)
    w = campaign_window(ts, windows)
    return {'campaign': campaign_label(w, h), 'campaign_window': w, 'campaign_month': campaign_month(ts),
            'harness': h, 'first_date': ts[:10] if ts else None}


def segment_dates(dates: Iterable[str], min_gap_days: int = MIN_GAP_DAYS) -> List[Tuple[str, str]]:
    """Maximal collection windows [(first date, last date)] of a set of ISO dates: consecutive
    observed dates more than ``min_gap_days`` apart start a new window."""
    ds = sorted({d[:10] for d in dates if isinstance(d, str) and len(d) >= 10})
    out: List[Tuple[str, str]] = []
    for d in ds:
        if out and (_dt.date.fromisoformat(d) - _dt.date.fromisoformat(out[-1][1])).days <= min_gap_days:
            out[-1] = (out[-1][0], d)
        else:
            out.append((d, d))
    return out


def check_windows(dates: Iterable[str], windows: Sequence[Tuple[str, str]] = CAMPAIGN_WINDOWS,
                  min_gap_days: int = MIN_GAP_DAYS) -> Dict[str, object]:
    """Do the window boundaries agree with the gap segmentation of ``dates``?  Agreement = every
    observed segment lies inside exactly one window and every window holds at most one segment."""
    segs = segment_dates(dates, min_gap_days)
    seg_lab = []
    problems = []
    for a, b in segs:
        la, lb = campaign_window(a, windows), campaign_window(b, windows)
        if la != lb or la is None:
            problems.append(f'segment {a}..{b} spans windows {la}..{lb}')
        seg_lab.append(la)
    for lab in set(seg_lab):
        if lab is not None and seg_lab.count(lab) > 1:
            problems.append(f'window {lab} holds {seg_lab.count(lab)} separate collection segments')
    return {'segments': [list(s) for s in segs], 'segment_labels': seg_lab, 'agree': not problems,
            'problems': problems, 'min_gap_days': min_gap_days, 'windows': [list(w) for w in windows]}


# ------------------------------------------------------------------------------------ wiring
def _is_raw(events: Sequence) -> bool:
    return bool(events) and isinstance(events[0], Mapping)


def stages_from_raw(events: Sequence[Mapping]) -> List[Stage]:
    """Stages of a raw trace (restates m2d.wiring.stages' role / depends_on part)."""
    by_id = {str(e.get('event_id')): e for e in events}
    out: List[Stage] = []
    for e in events:
        if e.get('event_type') == 'topology_transition':
            deps = [str(d) for d in (e.get('depends_on') or [])]
            src = tuple(sorted({(by_id[d].get('agent_role') or '?') for d in deps if d in by_id}))
            out.append((str(e.get('agent_role') or e.get('agent_id') or '?'), src))
    return out


def stages_from_observed(events: Sequence) -> List[Stage]:
    """Stages of an observed execution (``ObservedEvent`` sequence; same result as the raw view)."""
    out: List[Stage] = []
    for ev in events:
        if ev.event_type == 'topology_transition':
            src = tuple(sorted({(events[j].role or '?') for j in ev.depends_on}))
            out.append((ev.role or ev.agent_id or '?', src))
    return out


def stages_of(events: Sequence) -> List[Stage]:
    return stages_from_raw(events) if _is_raw(events) else stages_from_observed(events)


def cw_class(stages: Sequence[Stage]) -> str:
    """Restates m2d.wiring.cw_class: fanout | chain | workers_first | other."""
    if not stages:
        return 'other'
    if stages[0][0] != 'coordinator':
        return 'workers_first'
    first: Dict[str, Tuple[str, ...]] = {}
    for role, dep in stages[:5]:
        first.setdefault(role, tuple(dep))
    b, y = first.get('specialist_b'), first.get('synthesizer')
    if b == ('coordinator',) and y == ('coordinator',):
        return 'fanout'
    if b == ('specialist_a',) and y == ('specialist_b',):
        return 'chain'
    return 'other'


def _bv(stages: Sequence[Stage]) -> str:
    if len(stages) < 3:
        return 'undetermined'
    (r0, d0), (r1, d1), (_, d2) = stages[:3]
    return 'standard' if (not d0 and not d1 and d2 == tuple(sorted({r0, r1}))) else 'other'


def _rl(stages: Sequence[Stage]) -> str:
    if len(stages) < 2:
        return 'undetermined'
    ok = not stages[0][1] and all(stages[k][1] == (stages[k - 1][0],) for k in range(1, len(stages)))
    return 'standard' if ok else 'other'


def wiring_label(stages: Sequence[Stage], topology: Optional[str]) -> str:
    if topology == 'coordinator_workers':
        return 'cw_' + cw_class(stages)
    if topology == 'branch_and_verify':
        return 'bv_' + _bv(stages)
    if topology == 'review_loop':
        return 'rl_' + _rl(stages)
    return 'other'


def wiring_signature(events: Sequence, topology: Optional[str]) -> str:
    """Short wiring label of an execution (raw event dicts or ``ObservedEvent`` objects)."""
    return wiring_label(stages_of(list(events)), topology)


def wiring_detail(events: Sequence) -> str:
    """Full delivery signature 'role<src+src>' per stage (diagnostics; m2d's ``signature``)."""
    return '>'.join(f"{r}<{'+'.join(d) or '-'}" for r, d in stages_of(list(events)))


def m2d_class_of(label: Optional[str]) -> Optional[str]:
    """Our label -> the class the frozen m2d ledger records (``fixed`` for BV / RL)."""
    if label is None:
        return None
    if label.startswith('cw_'):
        return label[3:]
    return 'fixed'

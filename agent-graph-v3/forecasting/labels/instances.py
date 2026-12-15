"""Prediction instances (execution prefixes) from execution-level labels.

Instance definition (0-based stream positions; the prefix at cutoff t is events[0..t] inclusive)
-----------------------------------------------------------------------------------------------
event-level (primary)    every t < E(x), E(x) = the instance end (``end``, below);
                         for alarmed executions additionally t < b(x), the onset boundary.
handoff-level (second.)  the event-level instances whose t is a handoff-checkpoint cutoff c(u)
                         (``is_handoff_cutoff``); same labels, same splits, a subset by construction.

Instance end E(x) (``end``; core.checkpoints.instance_end):
  final_issue   issue(final): the agent's ``submit_final`` call that issues the first final
                response -- DEFAULT.  That call's ``summary`` argument IS the final answer
                (real-trace audit, docs/LABELS.md sec. 3.1), so a prefix ending on it already
                contains the outcome that M2's ``final`` checkpoint and M3 grade.
  final_event   F(x), the first final_response (legacy; one post-outcome prefix per execution)

M2 target: y_t = 1 for EVERY eligible prefix of an alarmed execution (a future alarm will occur);
y_t = 0 for every eligible prefix of a negative execution.  Prefixes at/after the onset boundary of
an alarmed execution are excluded (detection, not forecasting), and prefixes at/after E(x) are
excluded from both classes.

Onset boundary b(x) (``boundary``):
  checkpoint_issue    issue(ell)  -- DEFAULT (approved rule: strictly before the event that carries
                                     the first alarming checkpoint): no positive prefix contains
                                     any event of the alarming checkpoint act -- neither the
                                     agent_handoff / final_response event nor the issuing
                                     handoff / submit_final call immediately before it
  checkpoint_event    pos(ell)    -- the checkpoint event itself is excluded, its issuing call is
                                     not (sensitivity; differs from the default only for handoff
                                     onsets, whose issuing call carries no message text under the
                                     default observation)
  checkpoint_cutoff   c(ell)      -- the manuscript's literal Eq. (forecast); prefixes ending in
                                     [pos(ell), c(ell)) already contain the alarming handoff
  stage_start         start of the alarmed role's stage (sensitivity: before the alarmed agent
                                     acts at all, so none of its divergent writes are visible)

Lead-time fields of positive instances:
  events_to_onset       b - t  (>= 1)
  checkpoints_to_onset  #{checkpoints u : t < c(u) <= c(ell)}  (>= 1; counts ell itself)
  seconds_to_onset      t_rel(b) - t_rel(t)

M3 target: y_t = M3(x) for every t < E(x) of a grading-eligible perturbed execution (M3 grades
the final answer, so the same end applies).

Weights: execution-balanced, each execution's instances in the RETURNED list sum to 1;
:func:`rebalance` recomputes them after any filtering (population, handoff level).
"""
from __future__ import annotations

import dataclasses
from typing import Dict, Iterable, List, Optional, Sequence

from ..core.checkpoints import INSTANCE_ENDS, checkpoints, handoff_cutoffs, instance_end
from ..core.schema import ObservedExecution, PredictionInstance
from .m2 import POPULATION_SETS, M2Label
from .m3 import M3Label

LEVELS = ('event', 'handoff')
#: population sets of both tasks (M2 sets from labels.m2; the M3 task has a single set)
SETS = dict(POPULATION_SETS, m3=frozenset({'m3_degraded', 'm3_not_degraded'}))


DEFAULT_BOUNDARY = 'checkpoint_issue'
DEFAULT_END = 'final_issue'


def m2_instances(ex: ObservedExecution, label: M2Label, boundary: str = DEFAULT_BOUNDARY,
                 end: str = DEFAULT_END) -> List[PredictionInstance]:
    if not label.determinate:
        return []
    ev = ex.events
    ffp = instance_end(ev, end)
    hcut = set(handoff_cutoffs(ev))
    if label.status == 'alarm':
        b = label.onset.boundary(boundary)
        stop = min(b, ffp)
        cuts = sorted(c.cutoff for c in checkpoints(ev))
        c_ell = label.onset.cutoff
        t_b = ev[b].t_rel if b < len(ev) else ev[-1].t_rel
    else:
        stop = ffp
    n = max(stop, 0)
    if n == 0:
        return []
    w = 1.0 / n
    out: List[PredictionInstance] = []
    for t in range(n):
        if label.status == 'alarm':
            k = sum(1 for c in cuts if t < c <= c_ell)
            out.append(PredictionInstance(ex.uid, t, 1, t in hcut, label.population, events_to_onset=b - t,
                                          checkpoints_to_onset=k, seconds_to_onset=float(t_b - ev[t].t_rel),
                                          weight=w))
        else:
            out.append(PredictionInstance(ex.uid, t, 0, t in hcut, label.population, weight=w))
    return out


def m3_instances(ex: ObservedExecution, label: M3Label, end: str = DEFAULT_END) -> List[PredictionInstance]:
    if not label.determinate:
        return []
    ev = ex.events
    n = instance_end(ev, end)
    if n == 0:
        return []
    hcut = set(handoff_cutoffs(ev))
    y = 1 if label.status == 'positive' else 0
    return [PredictionInstance(ex.uid, t, y, t in hcut, label.population, weight=1.0 / n) for t in range(n)]


def rebalance(instances: Sequence[PredictionInstance]) -> List[PredictionInstance]:
    """Execution-balanced weights: each execution's instances sum to 1."""
    cnt: Dict[str, int] = {}
    for i in instances:
        cnt[i.uid] = cnt.get(i.uid, 0) + 1
    return [dataclasses.replace(i, weight=1.0 / cnt[i.uid]) for i in instances]


def select(instances: Iterable[PredictionInstance], population: Optional[str] = 'primary', level: str = 'event',
           populations: Optional[Iterable[str]] = None) -> List[PredictionInstance]:
    """Instances of a population set (``POPULATION_SETS`` name, or explicit ``populations``) at a level,
    with execution-balanced weights recomputed on the selection."""
    if level not in LEVELS:
        raise ValueError(f'unknown level {level!r}')
    allowed = set(populations) if populations is not None else (
        None if population is None else set(SETS.get(population, {population})))
    sel = [i for i in instances if (allowed is None or i.population in allowed)
           and (level == 'event' or i.is_handoff_cutoff)]
    return rebalance(sel)

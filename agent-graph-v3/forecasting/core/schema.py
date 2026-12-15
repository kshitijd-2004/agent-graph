"""Core data contract of the AgentProp forecasting framework.

Two strictly separated views of one execution exist:

``ObservedExecution``  -- everything a forecaster may read.  Built ONLY by
                          :func:`forecasting.core.observe.observe_trace`, which
                          whitelists observable fields.  Every model, feature
                          extractor, graph builder and content encoder consumes
                          this type and nothing else.
``EvalMeta``           -- grouping and stratification metadata (fixture,
                          related-document cluster, family, topology, LEP,
                          condition, campaign).  Used by labels, splits and
                          evaluation.  NEVER passed to a model.

``PredictionInstance`` is one (execution, cutoff) pair with its label.  The
prefix at cutoff ``t`` is ``events[0 .. t]`` inclusive (0-based stream
positions), i.e. the model's score at ``t`` may incorporate event ``t`` but
never event ``t+1`` or later.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

#: Event types of trace schema 3.0.0 (observed on the corpus); anything else maps to 'other'.
EVENT_TYPES: Tuple[str, ...] = (
    'user_input', 'system_init', 'topology_transition', 'reasoning', 'tool_call',
    'tool_result', 'agent_handoff', 'final_response', 'protocol_recovery', 'other',
)

#: Pseudo-roles for events without an acting agent role.
ROLE_SYSTEM = '<system>'
ROLE_USER = '<user>'


@dataclass(frozen=True)
class ObservedEvent:
    """One observable runtime event.  All fields are available at the event's own time.

    idx              0-based position in the chronological stream of the execution.
    event_id         the trace's event identifier (string), only used to resolve ``depends_on``.
    event_type       one of :data:`EVENT_TYPES`.
    t_rel            seconds since the execution's first event (relative clock only; absolute
                     wall-clock time is never exposed because it identifies collection campaigns).
    role             acting agent role; :data:`ROLE_SYSTEM` / :data:`ROLE_USER` for runtime events.
    agent_id         runtime agent identifier (e.g. ``agent_002``); '' when absent.
    tool_name        tool of a tool_call / tool_result, else None.
    artifact_path    normalized workspace path named by a read/write/submit tool call or result.
    artifact_refs    other workspace paths referenced by a handoff / submit call (report, sources).
    handoff_from/to  roles of an ``agent_handoff`` (runtime routing record).
    transition_mode  ``topology_transition`` mode; ``prior_stage`` its previous stage role.
    depends_on       stream positions of EARLIER events recorded as consumed by this event
                     (runtime dependency record; forward or self references are dropped).
    content          observed content text (see ``observe.content_of``); may be ''.
    tool_error       True when the runtime recorded a tool error.
    stage_event_index runtime per-stage counter (observable), None when absent.
    """
    idx: int
    event_id: str
    event_type: str
    t_rel: float
    role: str
    agent_id: str = ''
    tool_name: Optional[str] = None
    artifact_path: Optional[str] = None
    artifact_refs: Tuple[str, ...] = ()
    handoff_from: Optional[str] = None
    handoff_to: Optional[str] = None
    transition_mode: Optional[str] = None
    prior_stage: Optional[str] = None
    depends_on: Tuple[int, ...] = ()
    content: str = ''
    tool_error: bool = False
    stage_event_index: Optional[int] = None


@dataclass(frozen=True)
class ObservedExecution:
    """The observable view of one execution.

    uid       opaque identifier assigned by the dataset builder.  It is a join key for labels
              and evaluation; it MUST NOT be used as a model feature.
    events    chronologically ordered observed events.
    context   deployment-context values known before the first event.  Whitelisted keys only:
              ``task_family`` and ``topology`` (a monitor knows which workflow it runs; the
              topology is also announced by the ``system_init`` event).
    """
    uid: str
    events: Tuple[ObservedEvent, ...]
    context: Mapping[str, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.events)

    def prefix(self, t: int) -> 'ObservedExecution':
        """The execution truncated after event ``t`` (inclusive)."""
        return ObservedExecution(self.uid, self.events[: t + 1], self.context)


@dataclass(frozen=True)
class EvalMeta:
    """Grouping / stratification metadata.  Never a model input.

    ``condition`` is 'benign' or 'perturbed'; ``lep`` is None for benign executions.
    ``campaign`` is the generation campaign (collection window of the first event, suffixed
    ``_preadmission`` for runs without an admission contract; ``campaign_month`` is the calendar
    month), ``wiring`` the delivery wiring read from trace structure (splits/strata.py).  Both are
    evaluation-only strata (splits, stratified reporting, docs/CONFOUNDS.md).
    """
    uid: str
    trace_id: str
    fixture_id: str
    task_family: str
    topology: str
    condition: str
    lep: Optional[str]
    propagation_mode: Optional[str]
    repetition_index: Optional[int]
    campaign: Optional[str] = None
    cluster: Optional[str] = None          # related-document cluster (filled by splits.clusters)
    company: Optional[str] = None          # coarser company / repository group
    path: Optional[str] = None
    wiring: Optional[str] = None           # e.g. cw_fanout / cw_chain / cw_workers_first / bv_standard
    campaign_month: Optional[str] = None   # YYYY-MM of the first event (the former ``campaign``)
    split_group: Optional[str] = None      # group of the split manifest's grouping (evaluation only; bootstrap unit)


@dataclass(frozen=True)
class PredictionInstance:
    """One prediction instance (execution prefix ending at ``cutoff``) and its label.

    y                     1 = a future calibrated M2 alarm (or M3 degradation for the M3 task).
    is_handoff_cutoff     the cutoff is a handoff-checkpoint cutoff c(u) (handoff-level setting).
    events_to_onset       for positives: onset boundary position minus cutoff (>= 1); else None.
    checkpoints_to_onset  for positives: number of checkpoints strictly between cutoff and onset,
                          plus one (the onset checkpoint itself); else None.
    seconds_to_onset      for positives: t_rel(onset event) - t_rel(cutoff); else None.
    population            label population tag, e.g. 'alarm', 'neg_complete',
                          'neg_incomplete_robust', 'neg_incomplete_decision_relevant',
                          'benign_alarm', 'benign_neg_complete', ... (see labels.instances).
    weight                execution-balancing weight (each execution's instances sum to 1 by default).
    """
    uid: str
    cutoff: int
    y: int
    is_handoff_cutoff: bool
    population: str
    events_to_onset: Optional[int] = None
    checkpoints_to_onset: Optional[int] = None
    seconds_to_onset: Optional[float] = None
    weight: float = 1.0


@dataclass
class ForecastDataset:
    """Executions plus labelled prediction instances for one split and one setting.

    ``meta`` is held for evaluation only; trainers and models receive ``executions`` and
    ``instances`` (labels, cutoffs, weights).  ``by_uid`` gives fast access.
    """
    executions: Sequence[ObservedExecution]
    instances: Sequence[PredictionInstance]
    meta: Mapping[str, EvalMeta] = field(default_factory=dict)
    name: str = ''

    def __post_init__(self):
        self.by_uid: Dict[str, ObservedExecution] = {e.uid: e for e in self.executions}

    def cutoffs_by_uid(self) -> Dict[str, list]:
        out: Dict[str, list] = {}
        for inst in self.instances:
            out.setdefault(inst.uid, []).append(inst.cutoff)
        for v in out.values():
            v.sort()
        return out

    def model_view(self) -> 'ForecastDataset':
        """The same dataset without evaluation metadata (what a model's ``fit`` receives)."""
        return ForecastDataset(self.executions, self.instances, {}, self.name)

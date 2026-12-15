"""(B) Operational-telemetry baseline: XGBoost on conventional runtime telemetry only.

Inputs at cutoff t (feature groups of ``features/prefix_features.py``):
  telemetry  event counts by type, LLM calls (reasoning events), tool calls by tool, tool errors,
             protocol recoveries, per-role event counts, number of active agents, events of the
             current agent, stage_event_index, content LENGTH statistics (overall and per event
             type -- lengths are telemetry; no content semantics are read);
  temporal   relative elapsed time, inter-event gap statistics (overall and per event type), event
             rate, time since the last event of each main type;
  context    deployment context (task_family, topology) -- the workflow a monitor knows it runs.
No graph structure, no dependency records, no content semantics.

Same classifier, tuning protocol, weights and early stopping as the full XGBoost baseline
(``models/xgboost_model.py``) -- the baseline is not weakened.

Confound (documented, not exploited and not hidden): absolute timestamps are never observed, but
RELATIVE timing differs between collection campaigns (e.g. LLM-call gaps on a real sample are
~1.6-1.7 s in November vs ~1.2-1.4 s in October for branch-and-verify / review-loop), and benign
executions are November-skewed in branch-and-verify and coordinator-workers.  Timing features can
therefore act as a partial condition proxy.  Report campaign-stratified results and the
time-ablated sensitivity configuration (``configs/telemetry_xgb_notime.yaml``, groups
[telemetry, context]).
"""
from __future__ import annotations

from ..features.prefix_features import TELEMETRY_GROUPS
from .base import register
from .xgboost_model import _XGBBase


@register
class TelemetryXGBForecaster(_XGBBase):
    name = 'telemetry_xgb'
    allowed_groups = TELEMETRY_GROUPS
    default_groups = TELEMETRY_GROUPS

"""Model selection and early stopping on the PRIMARY ENDPOINT (approved N10 as modified by the author, 2026-12-14).

Every learned method -- neural early stopping (training/neural.py), XGBoost / telemetry-XGBoost / position-control
round selection, and the HPO trial choice of every method (scripts/train.py::select) -- maximizes the SAME
validation statistic as the confirmatory test: the pair-weighted design-cell x handoff-landmark AUROC of
evaluation/endpoint.py on the selection population (perturbed validation executions, D3), evidence-free rows,
k <= 4.  The design-cell level is fixed once per run from validation LABEL COUNTS (endpoint.choose_level, never
from scores) and recorded; every trial, refit and ablation of a run uses it (scripts/train.py binds it to the run
directory).  The pooled execution-balanced AUPRC (the former selection metric) is computed and recorded as a
secondary metric only.

The selector is built by the training driver from validation EvalMeta and labels and handed to a model as opaque
rows (execution uid, cutoff, cell index, label).  A model never reads EvalMeta: the rows only tell it WHERE to score
validation executions and how the protocol aggregates the scores (exactly as validation labels do).  With the rows
held fixed, scores remain invariant to every EvalMeta field (tests/test_lep_prohibition.py).

Deterministic fallbacks (pre-registered):
  * cell ladder L0 -> L3 when validation support is insufficient (endpoint.SUPPORT);
  * an undefined statistic (no within-cell pair, e.g. a tiny unit-test split) falls back to the pooled
    execution-balanced AUPRC on the same validation instances, recorded per call (``last_fallback``);
  * non-finite scores -> -inf (a diverged trial never ranks).
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..evaluation import endpoint as EP

SELECTION_METRIC_NAME = EP.ENDPOINT_ID


class EndpointSelector:
    """Validation rows of the primary endpoint and the statistic over them."""

    def __init__(self, rows: EP.EndpointRows, record: Mapping[str, object]):
        self.rows = rows
        self.pairs = EP.within_cell_pairs(rows)
        self.record = dict(record)
        self._key_index = {k: i for i, k in enumerate(rows.keys())}
        self.last_fallback: Optional[str] = None

    # ------------------------------------------------------------------ what to score
    def cutoffs_by_uid(self) -> Dict[str, List[int]]:
        return self.rows.cutoffs_by_uid()

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    # ------------------------------------------------------------------ the statistic
    def metric_from_array(self, scores: np.ndarray, fallback: Optional[Tuple[Sequence, Sequence, Sequence]] = None) -> float:
        s = np.asarray(scores, np.float64)
        if s.size and not np.all(np.isfinite(s)):
            self.last_fallback = None
            return float('-inf')
        v = EP.pair_auroc(s, self.pairs)
        if math.isnan(v):
            self.last_fallback = 'pooled_exec_balanced_auprc (no within-cell pair)'
            if fallback is None:
                return float('nan')
            from .hpo import selection_metric
            return float(selection_metric(*fallback))
        self.last_fallback = None
        return v

    def metric(self, score_map: Mapping[Tuple[str, int], float], fallback=None) -> float:
        return self.metric_from_array(EP.scores_for(self.rows, score_map), fallback)

    def index_of(self, keys: Sequence[Tuple[str, int]]) -> np.ndarray:
        """For validation instances in the order ``keys`` (uid, cutoff): the position of every endpoint row in
        ``keys`` (raises if an endpoint row is not among them)."""
        pos = {k: i for i, k in enumerate(keys)}
        miss = [k for k in self.rows.keys() if k not in pos]
        if miss:
            raise KeyError(f'{len(miss)} endpoint rows are not validation instances, e.g. {miss[:3]}')
        return np.asarray([pos[k] for k in self.rows.keys()], np.int64)

    def metric_from_keys(self, keys: Sequence[Tuple[str, int]], scores: Sequence[float], fallback=None,
                         index: Optional[np.ndarray] = None) -> float:
        idx = self.index_of(keys) if index is None else index
        return self.metric_from_array(np.asarray(scores, np.float64)[idx], fallback)


def build_selector(val_ds, val_labels: Mapping[str, object], level: Optional[str] = None,
                   boundary: str = EP.DEFAULT_BOUNDARY, k_max: int = EP.K_MAX) -> EndpointSelector:
    """Selector for one run.  ``level`` None: choose it from the validation label counts (endpoint.choose_level);
    otherwise use the given (pre-registered / bound) level and record its support."""
    if level is None:
        rows, rec = EP.choose_level(val_ds, val_labels, k_max, boundary, unit='execution')
    else:
        rows = EP.endpoint_rows(val_ds, val_labels, EP.level_fields(level), level, k_max, boundary, unit='execution')
        cov = EP.coverage(rows, EP.within_cell_pairs(rows))
        rec = {'chosen': level, 'fields': list(EP.level_fields(level)), 'given': True, 'rows_digest': rows.digest(),
               'support_ok': EP.support_ok(cov), 'endpoint': EP.ENDPOINT_ID, 'boundary': boundary, 'k_max': k_max,
               **{k: cov[k] for k in ('n_pairs', 'alarmed_executions_covered', 'alarmed_covered_share')}}
    rec['selection_metric'] = SELECTION_METRIC_NAME
    return EndpointSelector(rows, rec)

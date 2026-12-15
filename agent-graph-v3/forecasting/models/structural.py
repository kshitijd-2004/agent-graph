"""(A) Structural reachability heuristic -- a TASK-SPECIFIC CONSTRUCTION, not a published algorithm.

Transparent prefix-only risk score on the time-respecting information-flow graph of the prefix
(``features/flow.py``; a projection of ``core.graph`` relations onto event nodes).  Grounding:
distance-decayed path counting (Katz 1953 index), and reachability / exposure ideas from taint
and information-flow tracking and from cascade models.

Candidate risk sources are identified from observable event types only (retrieved tool results,
delivered handoffs, optionally received transitions -- see ``features/flow.py``); the injection
origin and every hidden / provenance annotation are never used.  For a source s with origin
agent A(s), "downstream" nodes are event nodes of a different agent role.

Components at cutoff t (all incremental, O(#parents x #origin agents) per event):

  katz_downstream    log(1 + K_t),  K_t = sum_{v<=t} sum_{A != agent(v)} sum_{s in S_A} sum_{walks s->v} beta^len
                     (Katz index between the source set and downstream event nodes)
  reached_agents     number of agent roles with an event reached from another agent's source
  proximity          beta^{d_min}, d_min = shortest flow distance from a source to a downstream node
                     (0 when nothing downstream is reached)
  fanout_pairs       number of distinct (origin agent, reached agent) pairs (downstream fan-out)
  dep_depth          depth of the dependency DAG (longest depends_on chain)
  artifact_exposure  cross-agent artifact flows (written by one agent, read by another) whose
                     writing event is reached by a source
  n_sources          log(1 + number of candidate sources)

Score
  combine='katz'      p_t = 1 - exp(-K_t)          (single interpretable parameter beta)
  combine='logistic'  p_t = sigma(b + sum_k w_k z_k(t)), z = components standardized with TRAINING
                      statistics, (w, b) by weighted L2 logistic regression on TRAINING instances.
Optional Platt scaling on validation.  beta, the source definition, the combination and the L2
strength are selected on validation under the shared HPO protocol.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from ..core.content import ContentEmbeddings
from ..core.schema import ForecastDataset, ObservedExecution
from ..features.flow import DEFAULT_SOURCE_TYPES, FLOW_RELATIONS, FlowGraph, SourceExposure
from ..training.hpo import execution_balanced_weights, selection_metric
from .base import Forecaster, register
from .classical_common import (Platt, fit_logistic, grouped_instances, read_json, sigmoid,
                               training_weights, write_json)

COMPONENTS = ('katz_downstream', 'reached_agents', 'proximity', 'fanout_pairs', 'dep_depth',
              'artifact_exposure', 'n_sources')

STRUCT_DEFAULTS: Dict[str, Any] = {
    'beta': 0.7, 'source_types': list(DEFAULT_SOURCE_TYPES), 'relations': list(FLOW_RELATIONS),
    'combine': 'logistic', 'components': list(COMPONENTS), 'l2': 1e-2, 'class_balance': 'balanced',
    'calibrate': 'platt', 'seed': 0,
}


def structural_components(ex: ObservedExecution, cutoffs: Sequence[int], beta: float,
                          source_types: Sequence[str] = DEFAULT_SOURCE_TYPES,
                          relations: Sequence[str] = FLOW_RELATIONS) -> np.ndarray:
    """Raw component matrix [len(cutoffs), len(COMPONENTS)] (rows follow ``cutoffs``)."""
    cut = np.asarray(list(cutoffs), np.int64)
    out = np.zeros((len(cut), len(COMPONENTS)))
    if len(cut) == 0:
        return out
    order = np.argsort(cut, kind='mergesort')
    tmax = int(cut[order[-1]])
    if not 0 <= int(cut[order[0]]) <= tmax < len(ex.events):
        raise IndexError('cutoffs out of range')
    flow = FlowGraph(source_types, relations)
    expo = SourceExposure((float(beta),))
    k = 0
    for i, ev in enumerate(ex.events[: tmax + 1]):
        expo.update(flow.add(ev))
        while k < len(order) and cut[order[k]] == i:
            K = float(expo.katz_down[0])
            dmin = expo.min_dist
            out[order[k]] = [math.log1p(K), len(expo.reached_agents),
                             beta ** dmin if dmin < math.inf else 0.0, len(expo.reached_pairs),
                             expo.dep_depth_max, expo.n_cross_artifact_exposed,
                             math.log1p(sum(expo.n_src.values()))]
            k += 1
    return out


@register
class StructuralReachabilityForecaster(Forecaster):
    name = 'structural'
    uses_content = False

    def __init__(self, config: Mapping[str, Any], content: Optional[ContentEmbeddings] = None):
        super().__init__(config, content)
        c = dict(STRUCT_DEFAULTS)
        c.update(self.config)
        if not 0.0 < float(c['beta']) < 1.0:
            raise ValueError('beta must lie in (0, 1)')
        if c['combine'] not in ('katz', 'logistic'):
            raise ValueError(f"unknown combine {c['combine']!r}")
        bad = [x for x in c['components'] if x not in COMPONENTS]
        if bad:
            raise ValueError(f'unknown components {bad}')
        self.p = c
        self.cols = [COMPONENTS.index(x) for x in c['components']]
        self.mu = np.zeros(len(self.cols))
        self.sd = np.ones(len(self.cols))
        self.coef = np.zeros(len(self.cols))
        self.intercept = 0.0
        self.platt = Platt()

    def components(self, ex: ObservedExecution, cutoffs: Sequence[int]) -> np.ndarray:
        return structural_components(ex, cutoffs, float(self.p['beta']), self.p['source_types'],
                                     self.p['relations'])

    def _raw(self, C: np.ndarray) -> np.ndarray:
        if self.p['combine'] == 'katz':
            return -np.expm1(-np.expm1(C[:, COMPONENTS.index('katz_downstream')]))   # 1 - exp(-K)
        Z = (C[:, self.cols] - self.mu) / self.sd
        return sigmoid(Z @ self.coef + self.intercept)

    def _matrix(self, ds: ForecastDataset):
        rows, ys, ws, us = [], [], [], []
        for uid, cut, y, w in grouped_instances(ds):
            rows.append(self.components(ds.by_uid[uid], cut))
            ys.append(y)
            ws.append(w)
            us.extend([uid] * len(cut))
        if not rows:
            return np.zeros((0, len(COMPONENTS))), np.zeros(0), np.zeros(0), []
        return np.concatenate(rows), np.concatenate(ys), np.concatenate(ws), us

    def fit(self, train: ForecastDataset, val: ForecastDataset) -> Dict[str, Any]:
        t0 = time.time()
        train, val = train.model_view(), val.model_view()
        report: Dict[str, Any] = {'method': self.name, 'beta': self.p['beta'], 'combine': self.p['combine'],
                                  'source_types': list(self.p['source_types'])}
        if self.p['combine'] == 'logistic':
            Ctr, ytr, wtr, _ = self._matrix(train)
            X = Ctr[:, self.cols]
            self.mu = X.mean(0)                                   # TRAINING statistics only
            sd = X.std(0)
            self.sd = np.where(sd > 1e-12, sd, 1.0)
            w = training_weights(ytr, wtr, self.p['class_balance'])
            self.coef, self.intercept = fit_logistic((X - self.mu) / self.sd, ytr, w, float(self.p['l2']))
            report['weights'] = {COMPONENTS[c]: float(v) for c, v in zip(self.cols, self.coef)}
            report['intercept'] = self.intercept
            report['n_train_instances'] = int(len(ytr))
        Cva, yva, _, uva = self._matrix(val)
        raw = self._raw(Cva) if len(Cva) else np.zeros(0)
        wva = execution_balanced_weights(uva)
        if self.p['calibrate'] == 'platt':
            self.platt = Platt().fit(raw, yva, wva)
        s = self.platt(raw) if len(raw) else raw
        report['platt'] = self.platt.state()
        report['val_eb_auprc'] = float(selection_metric(yva, s, uva)) if len(yva) and yva.max() > 0 else float('nan')
        report['wall_time_s'] = time.time() - t0
        self.fit_report = report
        return report

    def score_execution(self, ex: ObservedExecution, cutoffs: Sequence[int]) -> np.ndarray:
        return self.platt(self._raw(self.components(ex, cutoffs)))

    def _save_state(self, path: Path) -> None:
        write_json(path / 'state.json', {'mu': self.mu, 'sd': self.sd, 'coef': self.coef,
                                         'intercept': self.intercept, 'platt': self.platt.state()})

    def _load_state(self, path: Path) -> None:
        s = read_json(path / 'state.json')
        self.mu, self.sd, self.coef = (np.asarray(s[k], np.float64) for k in ('mu', 'sd', 'coef'))
        self.intercept = float(s['intercept'])
        self.platt = Platt.from_state(s['platt'])

"""Position-only reference control (not a competing method).

Why it exists: alarmed executions contribute only prefixes strictly before the onset boundary,
negatives every prefix before the final response, so prefix POSITION alone carries label
information (docs/LEAKAGE_AUDIT.md, sec. 3 item 7).  This control sees nothing but where the
prefix is: features at cutoff t are

    log1p(t + 1)          number of events observed so far
    log1p(t_rel(e_t))     elapsed relative time
    #handoffs so far      handoff checkpoints passed (agent_handoff events in e_0..e_t)
    #roles active so far  distinct acting agent roles in e_0..e_t
    context one-hots      task family, topology (vocabularies fitted on training executions)

and fits a small gradient-boosted tree model (xgboost, fixed shallow configuration, early
stopping on the validation selection metric).  Every method's skill should be read against it,
and against matched-position comparisons (evaluation by events remaining to onset).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..core.content import ContentEmbeddings
from ..core.schema import ROLE_SYSTEM, ROLE_USER, ForecastDataset, ObservedExecution
from ..training.hpo import selection_metric
from .base import Forecaster, register
from .classical_common import grouped_instances, read_json, training_weights, write_json

DEFAULTS: Dict[str, Any] = {'max_depth': 3, 'eta': 0.1, 'max_rounds': 300, 'early_stopping_rounds': 30,
                            'class_balance': 'balanced', 'n_jobs': 4, 'seed': 0,
                            # APPROVED D-k (2026-12-14): the enhanced control (acting role, last event type, events
                            # since the stage started, issuing-call flag) WITHOUT elapsed time (a campaign proxy);
                            # 'basic' = the pre-2026-12-14 control; use_t_rel: true = the +t_rel variant
                            'features': 'enhanced', 'use_t_rel': False}

#: tool calls that issue a checkpoint (core/checkpoints.ISSUING_TOOL)
ISSUING_TOOLS = ('handoff', 'submit_final')


def position_features(ex: ObservedExecution, cutoffs: Sequence[int], families: List[str],
                      topologies: List[str], roles: Optional[List[str]] = None, features: str = 'basic',
                      use_t_rel: bool = True) -> np.ndarray:
    """Where the prefix ends -- never what it says.

    basic     log1p(t+1), [log1p(t_rel)], handoffs so far, active roles so far, family / topology one-hots
    enhanced  basic + acting-role one-hot (training vocabulary + other), last-event-type one-hot, log1p(events since
              the last topology transition = since the current stage started), and whether the prefix ends on a
              checkpoint-issuing tool call (handoff / submit_final)"""
    from ..core.schema import EVENT_TYPES
    cut = list(cutoffs)
    roles = list(roles or [])
    enh = features == 'enhanced'
    n_base = 3 + (1 if use_t_rel else 0)
    n_enh = (len(roles) + 1 + len(EVENT_TYPES) + 2) if enh else 0
    out = np.zeros((len(cut), n_base + len(families) + len(topologies) + n_enh), np.float32)
    fam = ex.context.get('task_family')
    top = ex.context.get('topology')
    ctx = np.zeros(len(families) + len(topologies), np.float32)
    if fam in families:
        ctx[families.index(fam)] = 1
    if top in topologies:
        ctx[len(families) + topologies.index(top)] = 1
    hand, act = 0, set()
    since_stage = 0
    want = {t: k for k, t in enumerate(cut)}
    for i, e in enumerate(ex.events[: (max(cut) + 1) if cut else 0]):
        hand += e.event_type == 'agent_handoff'
        if e.role not in (ROLE_SYSTEM, ROLE_USER):
            act.add(e.role)
        since_stage = 0 if e.event_type == 'topology_transition' else since_stage + 1
        if i in want:
            row = out[want[i]]
            base = [math.log1p(i + 1)] + ([math.log1p(max(e.t_rel, 0.0))] if use_t_rel else []) + [hand, len(act)]
            row[:n_base] = base
            row[n_base:n_base + len(ctx)] = ctx
            if enh:
                o = n_base + len(ctx)
                row[o + (roles.index(e.role) if e.role in roles else len(roles))] = 1
                o += len(roles) + 1
                row[o + EVENT_TYPES.index(e.event_type)] = 1
                o += len(EVENT_TYPES)
                row[o] = math.log1p(since_stage)
                row[o + 1] = float(e.event_type == 'tool_call' and e.tool_name in ISSUING_TOOLS)
    return out


@register
class PositionControl(Forecaster):
    name = 'position_control'
    uses_content = False

    def __init__(self, config: Mapping[str, Any], content: Optional[ContentEmbeddings] = None):
        c = dict(DEFAULTS)
        c.update((config or {}).get('model', config or {}))
        super().__init__(c, None)
        self.families: List[str] = []
        self.topologies: List[str] = []
        self.roles: List[str] = []
        self.booster = None
        self.best_iteration = 0

    def _X(self, ds: ForecastDataset):
        X, Y, W, U = [], [], [], []
        self._last_keys = []
        for uid, cut, y, w in grouped_instances(ds):
            X.append(self._features(ds.by_uid[uid], cut))
            Y.append(y)
            W.append(w)
            U += [uid] * len(cut)
            self._last_keys.extend((uid, int(c)) for c in cut)
        if not X:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0), []
        return np.concatenate(X), np.concatenate(Y), np.concatenate(W), U

    def fit(self, train: ForecastDataset, val: ForecastDataset) -> Dict[str, Any]:
        import xgboost as xgb
        self.families = sorted({e.context.get('task_family', '') for e in train.executions})
        self.topologies = sorted({e.context.get('topology', '') for e in train.executions})
        self.roles = sorted({e.role for ex in train.executions for e in ex.events
                             if e.role not in (ROLE_SYSTEM, ROLE_USER) and e.role})
        Xtr, ytr, wtr, _ = self._X(train)
        Xva, yva, _, uva = self._X(val)
        kva = list(self._last_keys)
        sel = getattr(self, 'selector', None)
        sel_idx = sel.index_of(kva) if (sel is not None and len(yva)) else None
        p = self.config
        params = {'objective': 'binary:logistic', 'eta': p['eta'], 'max_depth': p['max_depth'],
                  'tree_method': 'hist', 'nthread': p['n_jobs'], 'seed': p['seed'], 'eval_metric': 'logloss'}
        dtr = xgb.DMatrix(Xtr, label=ytr, weight=training_weights(ytr, wtr, p['class_balance']))
        best, best_it, bad = -math.inf, 0, 0
        self.booster = xgb.train(params, dtr, num_boost_round=0)
        for it in range(int(p['max_rounds'])):
            self.booster.update(dtr, it)
            if len(yva):
                pv = self.booster.predict(xgb.DMatrix(Xva), iteration_range=(0, it + 1))
                m = (sel.metric_from_keys(kva, pv, fallback=(yva, pv, uva), index=sel_idx) if sel_idx is not None
                     else selection_metric(yva, pv, uva))
                if m > best:
                    best, best_it, bad = m, it + 1, 0
                else:
                    bad += 1
                    if bad >= int(p['early_stopping_rounds']):
                        break
            else:
                best_it = it + 1
        self.best_iteration = best_it
        return {'method': self.name, 'best_iteration': best_it, 'best_val_selection_metric': best,
                'n_features': int(Xtr.shape[1])}

    def _features(self, ex: ObservedExecution, cutoffs: Sequence[int]) -> np.ndarray:
        return position_features(ex, cutoffs, self.families, self.topologies, self.roles,
                                 self.config.get('features', 'basic'), bool(self.config.get('use_t_rel', True)))

    def score_execution(self, ex: ObservedExecution, cutoffs: Sequence[int]) -> np.ndarray:
        import xgboost as xgb
        X = self._features(ex, sorted(cutoffs))
        return self.booster.predict(xgb.DMatrix(X), iteration_range=(0, self.best_iteration)).astype(np.float64)

    def _save_state(self, path: Path) -> None:
        self.booster.save_model(str(path / 'booster.json'))
        write_json(path / 'state.json', {'families': self.families, 'topologies': self.topologies,
                                         'roles': self.roles, 'best_iteration': self.best_iteration})

    def _load_state(self, path: Path) -> None:
        import xgboost as xgb
        self.booster = xgb.Booster()
        self.booster.load_model(str(path / 'booster.json'))
        st = read_json(path / 'state.json')
        self.families, self.topologies, self.best_iteration = st['families'], st['topologies'], st['best_iteration']
        self.roles = st.get('roles', [])
        if 'roles' not in st:                       # saved before 2026-12-14: the basic control with elapsed time
            self.config['features'], self.config['use_t_rel'] = 'basic', True

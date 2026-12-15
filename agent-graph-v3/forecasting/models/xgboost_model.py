"""(D) XGBoost on incremental prefix features, with feature-group ablations, and the shared
XGBoost machinery of (B) the operational-telemetry baseline (``models/telemetry_xgb.py``).

Library: XGBoost (Chen & Guestrin, KDD 2016, arXiv:1603.02754), Apache-2.0; installed 3.2.0;
reference clone pinned at 7adb2746bfd05d31056568a1325ae0f2f151dc01.  The library is used as is:

* objective  ``binary:logistic`` -- regularized logistic loss
      L = sum_i w_i l(y_i, yhat_i) + sum_k [gamma T_k + (lambda/2)||w_k||^2 + alpha ||w_k||_1]
  minimized by second-order (gradient + Hessian) additive tree boosting with shrinkage ``eta``,
  row subsampling ``subsample`` and column subsampling ``colsample_bytree / _bynode``;
* ``tree_method='hist'`` (histogram / quantile split finding, ``max_bin`` bins);
* sparsity-aware split finding: undefined features are NaN and each split learns a default
  direction for them;
* early stopping on the VALIDATION split with the benchmark's selection metric
  (execution-balanced AUPRC, ``training.hpo.selection_metric``) as a custom metric.

Training weights: each instance's execution-balancing weight (an execution's instances sum to
1), rescaled to mean 1 so that ``min_child_weight`` / ``lambda`` keep their usual scale, with
optional class re-balancing (``class_balance``: none | balanced | sqrt; equivalent to
``scale_pos_weight``).  Optional Platt scaling on validation (monotone).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..core.content import ContentEmbeddings
from ..core.schema import ForecastDataset, ObservedExecution
from ..features.prefix_features import (CONTENT_FREE_GROUPS, EXTRACTOR_DEFAULTS, GROUPS,
                                        PrefixFeatureExtractor)
from ..training.hpo import execution_balanced_weights, selection_metric
from .base import Forecaster, register
from .classical_common import Platt, grouped_instances, read_json, training_weights, write_json

XGB_DEFAULTS: Dict[str, Any] = dict(
    EXTRACTOR_DEFAULTS,
    eta=0.1, max_depth=6, min_child_weight=1.0, subsample=0.8, colsample_bytree=0.8,
    colsample_bynode=1.0, reg_lambda=1.0, reg_alpha=0.0, gamma=0.0, max_bin=256,
    class_balance='balanced', max_rounds=2000, early_stopping_rounds=50, n_jobs=4, seed=0,
    calibrate='platt', tree_method='hist',
)


def _xgb():
    import xgboost
    return xgboost


class _XGBBase(Forecaster):
    """Shared implementation; subclasses fix the registry name and the allowed groups."""
    allowed_groups = GROUPS
    default_groups = CONTENT_FREE_GROUPS

    def __init__(self, config: Mapping[str, Any], content: Optional[ContentEmbeddings] = None):
        super().__init__(config, content)
        c = dict(XGB_DEFAULTS)
        c['groups'] = list(self.default_groups)
        c.update(self.config)
        bad = [g for g in c['groups'] if g not in self.allowed_groups]
        if bad:
            raise ValueError(f'{self.name}: feature groups {bad} not allowed (allowed {self.allowed_groups})')
        self.p = c
        self.uses_content = 'content' in c['groups']
        if self.uses_content and content is None:
            raise ValueError(f"{self.name}: content-aware configuration needs a ContentEmbeddings object")
        self.extractor: Optional[PrefixFeatureExtractor] = None
        self.booster = None
        self.best_iteration: Optional[int] = None
        self.platt = Platt()

    # ------------------------------------------------------------------ matrices
    def _matrix(self, ds: ForecastDataset):
        rows, ys, ws, us = [], [], [], []
        self._last_keys = []
        for uid, cut, y, w in grouped_instances(ds):
            rows.append(self.extractor.transform(ds.by_uid[uid], cut, self.content))
            ys.append(y)
            ws.append(w)
            us.extend([uid] * len(cut))
            self._last_keys.extend((uid, int(c)) for c in cut)
        F = len(self.extractor.feature_names)
        X = np.concatenate(rows).astype(np.float32) if rows else np.zeros((0, F), np.float32)
        y = np.concatenate(ys) if ys else np.zeros(0)
        w = np.concatenate(ws) if ws else np.zeros(0)
        return X, y, w, us

    def xgb_params(self) -> Dict[str, Any]:
        p = self.p
        return {'objective': 'binary:logistic', 'tree_method': p['tree_method'], 'eta': float(p['eta']),
                'max_depth': int(p['max_depth']), 'min_child_weight': float(p['min_child_weight']),
                'subsample': float(p['subsample']), 'colsample_bytree': float(p['colsample_bytree']),
                'colsample_bynode': float(p['colsample_bynode']), 'lambda': float(p['reg_lambda']),
                'alpha': float(p['reg_alpha']), 'gamma': float(p['gamma']), 'max_bin': int(p['max_bin']),
                'nthread': int(p['n_jobs']), 'seed': int(p['seed']), 'disable_default_eval_metric': 1,
                'verbosity': 0}

    # ------------------------------------------------------------------ fit
    def fit(self, train: ForecastDataset, val: ForecastDataset) -> Dict[str, Any]:
        xgb = _xgb()
        t0 = time.time()
        train, val = train.model_view(), val.model_view()
        self.extractor = PrefixFeatureExtractor.from_config(self.p).fit(
            train.executions, train.cutoffs_by_uid(), self.content if self.uses_content else None)
        Xtr, ytr, wtr, _ = self._matrix(train)
        Xva, yva, _, uva = self._matrix(val)
        kva = list(self._last_keys)
        wtr = training_weights(ytr, wtr, self.p['class_balance'])
        wva = execution_balanced_weights(uva)
        sel = getattr(self, 'selector', None)
        sel_idx = sel.index_of(kva) if (sel is not None and len(yva)) else None
        dtr = xgb.DMatrix(Xtr, label=ytr, weight=wtr, missing=np.nan)
        dva = xgb.DMatrix(Xva, label=yva, weight=wva, missing=np.nan)

        def eb_auprc(predt, dmat):
            # round selection on the primary endpoint when a selector is given (approved N10 as modified,
            # 2026-12-14), else the pooled execution-balanced AUPRC; both maximized
            if sel_idx is not None:
                v = sel.metric_from_keys(kva, predt, fallback=(dmat.get_label(), predt, uva), index=sel_idx)
                return 'primary_endpoint', float(0.0 if (np.isnan(v) or np.isinf(v)) else v)
            from ..training.hpo import weighted_average_precision
            v = weighted_average_precision(dmat.get_label(), predt, dmat.get_weight())
            return 'eb_aucpr', float(0.0 if np.isnan(v) else v)

        evals_result: Dict[str, Any] = {}
        has_val = len(yva) > 0 and yva.max() > 0
        self.booster = xgb.train(
            self.xgb_params(), dtr, num_boost_round=int(self.p['max_rounds']),
            evals=[(dva, 'val')] if has_val else [], custom_metric=eb_auprc if has_val else None,
            maximize=True, early_stopping_rounds=int(self.p['early_stopping_rounds']) if has_val else None,
            evals_result=evals_result, verbose_eval=False)
        self.best_iteration = int(getattr(self.booster, 'best_iteration', self.booster.num_boosted_rounds() - 1)) \
            if has_val else self.booster.num_boosted_rounds() - 1
        raw_va = self._raw(Xva)
        if self.p['calibrate'] == 'platt':
            self.platt = Platt().fit(raw_va, yva, wva)
        sva = self.platt(raw_va) if len(raw_va) else raw_va
        report = {'method': self.name, 'n_features': int(Xtr.shape[1]), 'groups': list(self.extractor.groups),
                  'n_train_instances': int(len(ytr)), 'n_val_instances': int(len(yva)),
                  'best_iteration': self.best_iteration, 'rounds_run': int(self.booster.num_boosted_rounds()),
                  'val_eb_auprc': float(selection_metric(yva, sva, uva)) if has_val else float('nan'),
                  'early_stopping_metric': 'primary_endpoint' if sel_idx is not None else 'pooled_exec_balanced_auprc',
                  'platt': self.platt.state(), 'top_features_gain': self.top_features(20),
                  'wall_time_s': time.time() - t0, 'uses_content': self.uses_content}
        self.fit_report = report
        return report

    def _raw(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0)
        return np.asarray(self.booster.inplace_predict(X, iteration_range=(0, self.best_iteration + 1),
                                                       missing=np.nan), np.float64)

    def top_features(self, k: int = 20) -> List[List[Any]]:
        names = self.extractor.feature_names
        sc = self.booster.get_score(importance_type='gain')
        items = sorted(((v, names[int(f[1:])]) for f, v in sc.items()), reverse=True)[:k]
        return [[n, float(v)] for v, n in items]

    # ------------------------------------------------------------------ inference
    def score_execution(self, ex: ObservedExecution, cutoffs: Sequence[int]) -> np.ndarray:
        X = self.extractor.transform(ex, cutoffs, self.content if self.uses_content else None).astype(np.float32)
        return self.platt(self._raw(X))

    # ------------------------------------------------------------------ persistence
    def _save_state(self, path: Path) -> None:
        meta, arrays = self.extractor.state()
        write_json(path / 'extractor.json', meta)
        np.savez(path / 'extractor_arrays.npz', **arrays)
        self.booster.save_model(str(path / 'booster.json'))
        write_json(path / 'state.json', {'best_iteration': self.best_iteration, 'platt': self.platt.state(),
                                         'feature_names': self.extractor.feature_names})

    def _load_state(self, path: Path) -> None:
        xgb = _xgb()
        with np.load(path / 'extractor_arrays.npz') as z:
            arrays = {k: z[k] for k in z.files}
        self.extractor = PrefixFeatureExtractor.from_state(read_json(path / 'extractor.json'), arrays)
        self.booster = xgb.Booster()
        self.booster.load_model(str(path / 'booster.json'))
        self.booster.set_param({'nthread': int(self.p['n_jobs'])})
        st = read_json(path / 'state.json')
        self.best_iteration = int(st['best_iteration'])
        self.platt = Platt.from_state(st['platt'])


@register
class XGBoostForecaster(_XGBBase):
    name = 'xgboost'
    allowed_groups = GROUPS
    default_groups = CONTENT_FREE_GROUPS


def ablation_configs(base: Mapping[str, Any], groups: Sequence[str] = GROUPS) -> Dict[str, Dict[str, Any]]:
    """Drop-one-group and only-one-group configurations derived from ``base`` (whose ``groups``
    is the full set of the configuration family).  Keys: ``drop_<g>`` / ``only_<g>``."""
    full = [g for g in GROUPS if g in set(base.get('groups', groups))]
    out: Dict[str, Dict[str, Any]] = {}
    for g in full:
        rest = [h for h in full if h != g]
        if rest:
            c = dict(base)
            c['groups'] = rest
            c['ablation'] = f'drop_{g}'
            out[f'drop_{g}'] = c
        c = dict(base)
        c['groups'] = [g]
        c['ablation'] = f'only_{g}'
        out[f'only_{g}'] = c
    return out

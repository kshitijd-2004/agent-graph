"""Shared helpers of the classical baselines (structural heuristic, Independent Cascade-based
forecaster, telemetry XGBoost, XGBoost).

Nothing here reads EvalMeta, uids (other than as a join key between an execution and its own
instances), trace ids or paths.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from ..core.schema import ForecastDataset
from ..training.hpo import DEFAULT_N_TRIALS, execution_balanced_weights, sample_configs, selection_metric


# ------------------------------------------------------------------------------ data access
def grouped_instances(ds: ForecastDataset) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """[(uid, cutoffs, y, weight)] per execution, in first-appearance order of ``ds.instances``;
    instances of one execution are sorted by cutoff (stable)."""
    by: Dict[str, List] = {}
    order: List[str] = []
    for inst in ds.instances:
        if inst.uid not in by:
            by[inst.uid] = []
            order.append(inst.uid)
        by[inst.uid].append(inst)
    out = []
    for u in order:
        lst = sorted(by[u], key=lambda i: i.cutoff)
        out.append((u, np.asarray([i.cutoff for i in lst], np.int64), np.asarray([i.y for i in lst], np.float64),
                    np.asarray([i.weight for i in lst], np.float64)))
    return out


def training_weights(y: np.ndarray, w: np.ndarray, class_balance: str = 'none') -> np.ndarray:
    """Instance weights for training: the execution-balancing weights of the instances,
    rescaled to mean 1, optionally re-balanced between classes.

    class_balance  'none'      as is
                   'balanced'  positives scaled so that total positive weight = total negative
                   'sqrt'      positives scaled by sqrt(neg / pos)"""
    w = np.asarray(w, np.float64)
    y = np.asarray(y, np.float64)
    if len(w) == 0:
        return w
    w = w * (len(w) / max(w.sum(), 1e-300))
    pos, neg = float((w * y).sum()), float((w * (1 - y)).sum())
    if class_balance not in ('none', 'balanced', 'sqrt'):
        raise ValueError(f'unknown class_balance {class_balance!r}')
    if class_balance != 'none' and pos > 0 and neg > 0:
        f = neg / pos if class_balance == 'balanced' else math.sqrt(neg / pos)
        w = np.where(y > 0, w * f, w)
    return w


def logit(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.abs(x))), np.exp(-np.abs(x)) / (1.0 + np.exp(-np.abs(x))))


# ------------------------------------------------------------------------------ logistic fits
def fit_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 0.0,
                 max_iter: int = 1000) -> Tuple[np.ndarray, float]:
    """Weighted L2-regularized logistic regression (intercept unpenalized), deterministic L-BFGS.

    minimize  (1/sum w) sum_i w_i * logloss(y_i, sigma(x_i . coef + b))  +  (l2/2) ||coef||^2"""
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.float64)
    w = np.asarray(w, np.float64)
    W = max(w.sum(), 1e-300)
    d = X.shape[1]

    def f(theta):
        coef, b = theta[:d], theta[d]
        z = X @ coef + b
        # logloss = softplus(z) - y z
        sp = np.logaddexp(0.0, z)
        loss = float((w * (sp - y * z)).sum() / W + 0.5 * l2 * coef @ coef)
        r = w * (sigmoid(z) - y) / W
        g = np.concatenate([X.T @ r + l2 * coef, [r.sum()]])
        return loss, g

    res = minimize(f, np.zeros(d + 1), jac=True, method='L-BFGS-B', options={'maxiter': max_iter})
    return res.x[:d].copy(), float(res.x[d])


class Platt:
    """Platt scaling  p' = sigma(a * logit(p) + b)  fitted on VALIDATION scores (execution-
    balanced weights).  Monotone (a > 0 enforced), so ranking metrics are unchanged.  Identity
    when validation holds a single class."""

    def __init__(self, a: float = 1.0, b: float = 0.0, fitted: bool = False):
        self.a, self.b, self.fitted = float(a), float(b), bool(fitted)

    def fit(self, p: np.ndarray, y: np.ndarray, w: np.ndarray) -> 'Platt':
        y = np.asarray(y, np.float64)
        if len(y) == 0 or y.min() == y.max():
            self.a, self.b, self.fitted = 1.0, 0.0, False
            return self
        z = logit(p)[:, None]
        coef, b = fit_logistic(z, y, w, l2=1e-6)
        if coef[0] <= 0:                          # degenerate (anti-correlated) -- keep identity
            self.a, self.b, self.fitted = 1.0, 0.0, False
        else:
            self.a, self.b, self.fitted = float(coef[0]), b, True
        return self

    def __call__(self, p: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return np.asarray(p, np.float64)
        return sigmoid(self.a * logit(p) + self.b)

    def state(self) -> dict:
        return {'a': self.a, 'b': self.b, 'fitted': self.fitted}

    @classmethod
    def from_state(cls, s: Mapping) -> 'Platt':
        return cls(s['a'], s['b'], s['fitted'])


# ------------------------------------------------------------------------------ evaluation glue
def score_dataset(model, ds: ForecastDataset) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """(y, scores, uids) over the instances of ``ds`` (grouped order) using score_execution."""
    ys, ss, us = [], [], []
    for uid, cut, y, _ in grouped_instances(ds):
        s = np.asarray(model.score_execution(ds.by_uid[uid], cut), np.float64)
        ys.append(y)
        ss.append(s)
        us.extend([uid] * len(cut))
    if not ys:
        return np.zeros(0), np.zeros(0), []
    return np.concatenate(ys), np.concatenate(ss), us


def val_selection_metric(model, val: ForecastDataset) -> float:
    y, s, u = score_dataset(model, val)
    return float(selection_metric(y, s, u)) if len(y) else float('nan')


def merge_trial(base: Mapping[str, Any], trial: Mapping[str, Any]) -> Dict[str, Any]:
    cfg = copy.deepcopy(dict(base))
    cfg.update(copy.deepcopy(dict(trial)))
    return cfg


def run_shared_hpo(model_cls, base_config: Mapping[str, Any], train: ForecastDataset, val: ForecastDataset,
                   content=None, n_trials: Optional[int] = None, seed: Optional[int] = None):
    """The shared protocol of ``training/hpo.py`` for one classical method: seeded random search
    over ``base_config['hpo']['space']`` with ``n_trials`` (default ``DEFAULT_N_TRIALS``), each
    trial fit on train only, selected by execution-balanced validation AUPRC.  Returns
    (best fitted model, trial log).  Test data are never touched."""
    hp = dict(base_config.get('hpo') or {})
    n = int(n_trials if n_trials is not None else hp.get('n_trials', DEFAULT_N_TRIALS))
    sd = int(seed if seed is not None else hp.get('seed', 0))
    trials = sample_configs(hp.get('space') or {}, n, sd)
    log: List[Dict[str, Any]] = []
    best = None
    for k, tr in enumerate(trials):
        cfg = merge_trial(base_config, tr)
        cfg['hpo_trial'] = k
        m = model_cls(cfg, content)
        rep = m.fit(train.model_view(), val.model_view())
        s = val_selection_metric(m, val)
        log.append({'trial': k, 'params': _jsonable(tr), 'val_eb_auprc': s, 'fit': _jsonable(rep)})
        key = -math.inf if math.isnan(s) else s
        if best is None or key > best[0]:
            best = (key, k, m)
    return (best[2] if best else None), log


def load_method_config(path) -> Tuple[str, Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Read a method YAML (configs/*.yaml convention: ``method``, ``model`` [, ``trainer``],
    ``hpo``, ``ablations``).  Returns (method, flat forecaster config incl. ``hpo``, ablations).
    Trial configs from ``hpo.space`` override the flat config (``merge_trial``); ablations are
    overrides applied at the selected (best-validation) trial."""
    import yaml
    y = yaml.safe_load(Path(path).read_text()) or {}
    flat: Dict[str, Any] = dict(y.get('trainer') or {})
    flat.update(y.get('model') or {})
    flat['hpo'] = dict(y.get('hpo') or {})
    return str(y['method']), flat, dict(y.get('ablations') or {})


def _jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(_jsonable(obj), sort_keys=True, indent=1))


def read_json(path: Path):
    return json.loads(Path(path).read_text())

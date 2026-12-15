"""Fair hyperparameter-search protocol shared by every learned method.

Protocol (requirement 6, 2026-12-03: a modest, validation-based search with literature defaults,
equal tuning opportunity for competing neural methods and repeated training seeds; recorded in
every experiment manifest):

1. Each method declares a search space in its config (``hpo.space``) whose ``default`` is the
   literature / official default configuration of the method (adapted to this task only where the
   method's documentation says so; cited in each config), and an explicit ``hpo.n_trials``:
   * NEURAL methods (PropHunter, DyGFormer, R-GCN): the SAME budget, :data:`NEURAL_N_TRIALS` = 8
     trials = trial 0 (the default) + 7 seeded random draws, the same ``hpo.max_epochs`` and the
     trainer's early-stopping patience.  No exhaustive neural search.
   * CLASSICAL CPU methods (structural heuristic, Independent Cascade, telemetry-XGBoost, XGBoost):
     :data:`CLASSICAL_N_TRIALS` = 20 trials (the same for all of them; CPU-only and cheap).  Tuning
     the baselines more than the proposed model is conservative for PropHunter.
   Equality is required WITHIN each class (tests/test_hpo.py), not across classes.
2. Trial configurations are drawn by seeded random search (``sample_configs``; trial 0 is the
   ``default``) -- no method gets adaptive / Bayesian search unless all do.  A space may declare
   ``exclude`` (cells that are not part of the method, e.g. PropHunter's dropped mean + MLP cell,
   author decision D5); excluded draws are re-drawn from the same seeded stream.
3. Each trial is fit on the training split only and scored on the validation split with
   :func:`selection_metric` (execution-balanced AUPRC) restricted to the SELECTION POPULATION
   (:func:`restrict_condition`; default ``perturbed`` = perturbed validation executions only, matching
   the primary evaluation scope; ``all`` = every validation execution of the training population).
   By default the validation data passed to ``fit`` (early stopping, Platt scaling) are restricted the
   same way (``fit_val='selection'``), so epoch / round selection optimizes the same target.  The
   restriction never changes the trial budget: every method gets the same trials.
4. The best trial is refit (or its checkpoint kept); decision thresholds are chosen on the
   validation split, per evaluation scope (evaluation/report.py::scope_thresholds).  Test data are
   never touched before step 5.
5. Final evaluation on test, once.  Final comparisons use :data:`FINAL_TRAINING_SEEDS` (5
   independent training seeds) at the selected configuration: the selected trial (seed 0) plus
   refits with seeds 1-4 (``scripts/train.py --refit-seeds 1,2,3,4``; never re-tuned).

Execution balancing: every execution's instances carry weights summing to 1, so long executions
do not dominate selection.
"""
from __future__ import annotations

import dataclasses
import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

#: trials per neural method (PropHunter, DyGFormer, R-GCN): default + 7 seeded draws (requirement 6)
NEURAL_N_TRIALS = 8
#: trials per classical CPU method (structural, Independent Cascade, telemetry-XGBoost, XGBoost)
CLASSICAL_N_TRIALS = 20
#: fallback when a config omits ``hpo.n_trials`` (every shipped config states it explicitly)
DEFAULT_N_TRIALS = CLASSICAL_N_TRIALS
#: training seeds of the final comparison: the selected trial (seed 0) + ``--refit-seeds 1,2,3,4``
FINAL_TRAINING_SEEDS = (0, 1, 2, 3, 4)
#: keys of ``hpo.space`` that are not search dimensions
RESERVED_SPACE_KEYS = ('default', 'exclude')
#: redraws allowed per trial before declaring the exclusions (practically) exhaustive
MAX_REDRAWS = 10000
#: selection populations (EvalMeta.condition filter on validation executions)
SELECTION_POPULATIONS = ('perturbed', 'all')
DEFAULT_SELECTION_POPULATION = 'perturbed'
#: validation instances passed to ``fit``: the selection population, or all validation executions
FIT_VAL_CHOICES = ('selection', 'all')
DEFAULT_FIT_VAL = 'selection'


def space_dimensions(space: Mapping[str, Any]) -> List[str]:
    """The search dimensions of ``space`` (sorted; reserved keys ``default`` / ``exclude`` removed)."""
    return sorted(k for k in (space or {}) if k not in RESERVED_SPACE_KEYS)


def _matches(config: Mapping[str, Any], rule: Mapping[str, Any]) -> bool:
    return all(k in config and config[k] == v for k, v in rule.items())


def excluded_by(config: Mapping[str, Any], space: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The first ``space['exclude']`` rule that ``config`` matches (all of the rule's key/value
    pairs equal), or None."""
    for rule in (space or {}).get('exclude') or []:
        if _matches(config, rule):
            return dict(rule)
    return None


def _check_exclusions(space: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Validate ``space['exclude']``: a list of non-empty mappings over CATEGORICAL (list) or fixed
    dimensions, each value one of the dimension's choices, leaving at least one cell."""
    rules = space.get('exclude') or []
    if not isinstance(rules, list) or not all(isinstance(r, Mapping) and r for r in rules):
        raise ValueError(f"hpo.space.exclude must be a list of non-empty mappings, got {rules!r}")
    for r in rules:
        for k, v in r.items():
            if k in RESERVED_SPACE_KEYS or k not in space:
                raise ValueError(f'exclusion {dict(r)} names {k!r}, which is not a search dimension')
            dim = space[k]
            choices = dim if isinstance(dim, list) else ([dim] if not isinstance(dim, Mapping) else None)
            if choices is None:
                raise ValueError(f'exclusion {dict(r)} names the continuous dimension {k!r}; only categorical '
                                 'or fixed dimensions can be excluded')
            if v not in choices:
                raise ValueError(f'exclusion {dict(r)}: {k}={v!r} is not one of the choices {choices}')
    # at least one cell of the excluded dimensions must survive (enumerate their product)
    keys = sorted({k for r in rules for k in r})
    if keys:
        import itertools
        grids = [space[k] if isinstance(space[k], list) else [space[k]] for k in keys]
        if all(any(_matches(dict(zip(keys, cell)), r) for r in rules) for cell in itertools.product(*grids)):
            raise ValueError(f'hpo.space.exclude removes every cell of {keys}: the search space is empty')
    return [dict(r) for r in rules]


def sample_configs(space: Mapping[str, Any], n_trials: int, seed: int) -> List[Dict[str, Any]]:
    """Seeded random search.  Space entries:
       [a, b, ...]                    categorical choice
       {'log_uniform': [lo, hi]}      log-uniform float
       {'uniform': [lo, hi]}          uniform float
       {'int': [lo, hi]}              uniform integer (inclusive)
       scalar                         fixed value
    Reserved keys:
       default                        trial 0 (when given), unchanged by exclusions
       exclude: [{k: v, ...}, ...]    cells that are never drawn: a draw matching every pair of a
                                      rule is discarded and re-drawn from the same seeded stream,
                                      so the trial count is unchanged and the result deterministic.
                                      Rules may name categorical / fixed dimensions only; a default
                                      that matches a rule, or rules that remove every cell, raise.
    """
    space = space or {}
    rules = _check_exclusions(space)
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    default = space.get('default') if isinstance(space, Mapping) else None
    if default:
        hit = excluded_by(default, space)
        if hit is not None:
            raise ValueError(f'the default configuration matches the exclusion {hit}')
        out.append(dict(default))
    keys = space_dimensions(space)
    while len(out) < n_trials:
        for _ in range(MAX_REDRAWS):
            c: Dict[str, Any] = {}
            for k in keys:
                v = space[k]
                if isinstance(v, list):
                    c[k] = rng.choice(v)
                elif isinstance(v, dict) and 'log_uniform' in v:
                    lo, hi = v['log_uniform']
                    c[k] = math.exp(rng.uniform(math.log(lo), math.log(hi)))
                elif isinstance(v, dict) and 'uniform' in v:
                    lo, hi = v['uniform']
                    c[k] = rng.uniform(lo, hi)
                elif isinstance(v, dict) and 'int' in v:
                    lo, hi = v['int']
                    c[k] = rng.randint(int(lo), int(hi))
                else:
                    c[k] = v
            if not rules or excluded_by(c, space) is None:
                break
        else:                                   # unreachable after _check_exclusions; a safety net
            raise ValueError(f'{MAX_REDRAWS} consecutive draws were excluded by {rules}')
        out.append(c)
    return out[:n_trials]


def execution_balanced_weights(uids: Sequence[str]) -> np.ndarray:
    """w_i = 1 / (#instances of the same execution)."""
    uids = list(uids)
    counts: Dict[str, int] = {}
    for u in uids:
        counts[u] = counts.get(u, 0) + 1
    return np.asarray([1.0 / counts[u] for u in uids], np.float64)


def weighted_average_precision(y: np.ndarray, s: np.ndarray, w: Optional[np.ndarray] = None) -> float:
    """Weighted AUPRC (step-wise average precision, sklearn convention), ties handled by
    grouping equal scores."""
    y = np.asarray(y, np.float64)
    s = np.asarray(s, np.float64)
    w = np.ones_like(y) if w is None else np.asarray(w, np.float64)
    pos = float((w * y).sum())
    if pos <= 0:
        return float('nan')
    order = np.argsort(-s, kind='mergesort')
    s, y, w = s[order], y[order], w[order]
    tp = np.cumsum(w * y)
    fp = np.cumsum(w * (1 - y))
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]   # end of each tie group
    tp, fp = tp[last], fp[last]
    prec = tp / np.maximum(tp + fp, 1e-300)
    rec = tp / pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def selection_metric(y: Sequence[int], scores: Sequence[float], uids: Sequence[str]) -> float:
    """Model-selection metric: execution-balanced AUPRC on validation instances (callers pass the
    selection population, :func:`restrict_condition`)."""
    s = np.asarray(scores, np.float64)
    if s.size and not np.all(np.isfinite(s)):
        return float('-inf')          # a diverged trial (NaN / inf scores) never ranks (audit 2026-12-13, fairness F5)
    return weighted_average_precision(np.asarray(y), s, execution_balanced_weights(uids))


def restrict_condition(ds, condition: Optional[str]) -> Tuple[Any, str]:
    """(dataset restricted to executions whose ``EvalMeta.condition == condition``, effective population).

    ``condition`` in (None, 'all') returns ``ds`` unchanged.  Execution-balanced weights are recomputed on
    the restriction.  A dataset WITHOUT any EvalMeta (e.g. a model view) cannot be restricted: it is
    returned unchanged with effective population ``'all'`` (recorded by the caller); a dataset with
    EvalMeta for only some executions is an error."""
    from ..core.schema import ForecastDataset
    if condition in (None, 'all'):
        return ds, 'all'
    if condition not in SELECTION_POPULATIONS:
        raise ValueError(f'unknown selection population {condition!r}; expected one of {SELECTION_POPULATIONS}')
    if not ds.meta:
        return ds, 'all'
    missing = [u for u in ds.by_uid if u not in ds.meta]
    if missing:
        raise ValueError(f'{len(missing)} executions without EvalMeta, e.g. {missing[:3]}')
    keep = {u for u in ds.by_uid if ds.meta[u].condition == condition}
    insts = [i for i in ds.instances if i.uid in keep]
    cnt: Dict[str, int] = {}
    for i in insts:
        cnt[i.uid] = cnt.get(i.uid, 0) + 1
    insts = [dataclasses.replace(i, weight=1.0 / cnt[i.uid]) for i in insts]
    return ForecastDataset([e for e in ds.executions if e.uid in keep], insts,
                           {u: m for u, m in ds.meta.items() if u in keep}, f'{ds.name}|{condition}'), condition


def choose_threshold(y: Sequence[int], scores: Sequence[float], uids: Sequence[str],
                     rule: str = 'max_f1', target_alert_rate: Optional[float] = None,
                     fast: bool = True) -> float:
    """Decision threshold chosen on VALIDATION instances (execution-balanced).

    rule 'max_f1'              maximize execution-balanced F1;
    rule 'alert_rate'          largest threshold whose execution-balanced alert rate on
                               validation NEGATIVES does not exceed ``target_alert_rate``."""
    if fast:
        # O(n log n) implementation with identical rules (evaluation/thresholds.py; equality with
        # the reference loop below is tested in tests/test_metrics.py).  Imported lazily: that
        # module imports this one.
        from ..evaluation.thresholds import choose_threshold_fast
        return choose_threshold_fast(y, scores, uids, rule=rule, target_alert_rate=target_alert_rate)
    y = np.asarray(y, np.float64)
    s = np.asarray(scores, np.float64)
    w = execution_balanced_weights(uids)
    cand = np.unique(s)
    if rule == 'alert_rate':
        assert target_alert_rate is not None
        neg = y == 0
        best = float(cand.max()) + 1e-12
        for c in cand[::-1]:
            rate = float((w[neg] * (s[neg] >= c)).sum() / max(w[neg].sum(), 1e-300))
            if rate <= target_alert_rate:
                best = float(c)
            else:
                break
        return best
    best_f, best_c = -1.0, float(cand.max())
    pos = float((w * y).sum())
    for c in cand:
        pred = s >= c
        tp = float((w * y * pred).sum())
        fp = float((w * (1 - y) * pred).sum())
        f = 2 * tp / max(2 * tp + fp + (pos - tp), 1e-300)
        if f > best_f:
            best_f, best_c = f, float(c)
    return best_c

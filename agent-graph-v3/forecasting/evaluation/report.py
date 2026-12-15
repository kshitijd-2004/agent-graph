"""Full evaluation report of one method on one evaluation dataset (see docs/EVALUATION.md).

Scopes (approved evaluation populations):
  primary       HEADLINE scientific result: perturbed executions only, alarms vs complete-evidence negatives
                (population set 'primary' restricted to condition 'perturbed').
  operational   broader monitoring setting, reported separately: benign and perturbed executions, alarms
                vs complete-evidence negatives (population set 'primary', all conditions).
Each scope has its own decision threshold, chosen on the MATCHING validation population
(:func:`scope_thresholds`).  Unknown M2 calls are never instances (labels/), so they stay excluded.
M3 has only the primary scope (no labels for benign executions).

Per scope, ``evaluate`` reports (JSON-serializable):
  event_level / handoff_level   both weightings (prefix / execution-balanced): ranking (AUROC, AUPRC,
                                prevalence), thresholded metrics at the scope threshold, recall at alert
                                budgets, calibration, alert-rate curve, horizon bins, execution-level early
                                warning / false alerts / lead time; cluster-bootstrap CIs
  incomplete_evidence_sensitivity  the same blocks with robust or decision-relevant incomplete-evidence
                                negatives added (M2; evaluation-only sensitivities, never selection)
  by_negative_population        alarms vs one completeness population at a time
  by_onset_type                 handoff- vs final-localized alarms (M2, when labels are given)
  strata                        LEP, task family, topology, campaign, wiring (+ condition in the operational
                                scope): metrics + CIs when >= n_min alarmed AND >= n_min negative executions,
                                counts otherwise
  position_sensitivity          landmark / matched-opportunity / position-stratified sensitivities
                                (evaluation/landmark.py)
  within_lep                    (primary scope) within-LEP and joint LEP x prefix-position metrics for the
                                method, the position-only control (when given) and the LEP oracle diagnostic
                                (when given), with paired differences method - control (evaluation/within.py)
and, at the top level, ``headline_summary``: pooled perturbed-only and within-LEP / position-matched / joint
metrics side by side (evaluation/within.py::headline_summary).

Thresholds (D3): the primary threshold is chosen on PERTURBED validation executions, the operational
threshold separately on ALL validation executions (benign + perturbed), both with alarms vs complete-
evidence negatives; each scope block records its threshold's validation population
(``threshold_record``).  Probability calibration (Platt) and early stopping happen inside ``fit`` on the
fit-validation population (perturbed only by default; scripts/train.py), the same for both scopes.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..core.schema import ForecastDataset
from ..labels.instances import SETS
from . import metrics as M
from .bootstrap import DEFAULT_N_BOOT, DEFAULT_SEED, bootstrap, bootstrap_many, cluster_counts, paired_bootstrap
from .execution import execution_level, per_execution
from .landmark import LandmarkConfig, compare_position_sensitivity, position_sensitivity
from . import within as W
from .table import InstanceTable, build_table
from .thresholds import choose_threshold_fast

STRATA_FIELDS = ('lep', 'task_family', 'topology', 'campaign', 'wiring')
OPERATIONAL_EXTRA_STRATA = ('condition',)
DEFAULT_STRATA_N_MIN = 20
SENSITIVITY_SETS = ('robust_incomplete', 'decision_relevant')
HEADLINE = 'primary'
ALERT_BUDGETS = (0.01, 0.05, 0.10, 0.20)
WEIGHTINGS = ('prefix', 'exec_balanced')


@dataclass(frozen=True)
class Scope:
    name: str
    condition: str             # 'perturbed' | 'all'
    population_set: str        # labels.instances.SETS key
    role: str


def scopes_for(task: str = 'm2') -> List[Scope]:
    if task == 'm3':
        return [Scope('primary', 'perturbed', 'm3', 'headline: M3 (perturbed executions only by construction)')]
    return [Scope('primary', 'perturbed', 'primary',
                  'headline scientific result: perturbed executions only, alarms vs complete-evidence negatives'),
            Scope('operational', 'all', 'primary',
                  'operational monitoring setting (reported separately): benign and perturbed executions, '
                  'alarms vs complete-evidence negatives')]


def scope_mask(tab: InstanceTable, condition: str, population_set: str) -> np.ndarray:
    m = np.isin(tab.population, sorted(SETS[population_set]))
    if condition != 'all':
        m &= tab.meta_values('condition') == condition
    return m


def condition_mask(tab: InstanceTable, condition: str) -> np.ndarray:
    return np.ones(len(tab), bool) if condition == 'all' else tab.meta_values('condition') == condition


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if (math.isnan(float(x)) or math.isinf(float(x))) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ----------------------------------------------------------------------------------------- thresholds
def validation_threshold(val_ds: ForecastDataset, val_scores: Mapping, rule: str = 'max_f1',
                         target_alert_rate: Optional[float] = None) -> float:
    """Decision threshold from ALL validation predictions: the rule of training/hpo.py::choose_threshold,
    computed by its vectorized equivalent (evaluation/thresholds.py; equality tested)."""
    tab = build_table(val_ds, val_scores)
    return choose_threshold_fast(tab.y, tab.score, tab.uid.tolist(), rule=rule, target_alert_rate=target_alert_rate)


def scope_thresholds(val_ds: ForecastDataset, val_scores: Mapping, task: str = 'm2', rule: str = 'max_f1',
                     target_alert_rate: Optional[float] = None) -> Dict[str, dict]:
    """One threshold per scope, each chosen on the MATCHING validation population (primary: perturbed
    validation executions, alarms vs complete-evidence negatives; operational: all conditions)."""
    tab = build_table(val_ds, val_scores)
    out = {}
    for sc in scopes_for(task):
        sub = tab.subset(scope_mask(tab, sc.condition, sc.population_set))
        if len(sub) == 0:
            raise ValueError(f'no validation instances in scope {sc.name!r} (condition {sc.condition}, '
                             f'population set {sc.population_set})')
        y_ex = sub.ex_label()
        cond = np.asarray(['NA' if m is None else str(m.condition) for m in sub.ex_meta], dtype=object)
        by_cond = {c: {'n_executions': int((cond == c).sum()), 'n_alarmed_executions': int(y_ex[cond == c].sum())}
                   for c in sorted(set(cond.tolist()))}
        out[sc.name] = {
            'threshold': choose_threshold_fast(sub.y, sub.score, sub.uid.tolist(), rule=rule,
                                               target_alert_rate=target_alert_rate),
            'rule': rule, 'target_alert_rate': target_alert_rate, 'source': 'validation',
            'condition': sc.condition, 'population_set': sc.population_set,
            'populations': sorted(set(sub.population.tolist())),
            'validation_population': (f"validation executions with condition {sc.condition!r} "
                                      f"(population set {sc.population_set!r}: alarms vs complete-evidence negatives)"),
            'n_instances': int(len(sub)), 'n_executions': int(sub.n_exec),
            'n_alarmed_executions': int(y_ex.sum()), 'n_negative_executions': int(len(y_ex) - y_ex.sum()),
            'by_condition': by_cond}
    return out


def _resolve_thresholds(task: str, threshold: Optional[float], thresholds: Optional[Mapping]) -> Dict[str, float]:
    names = [s.name for s in scopes_for(task)]
    if thresholds is not None:
        out = {k: float(v['threshold'] if isinstance(v, Mapping) else v) for k, v in thresholds.items()}
        missing = [n for n in names if n not in out]
        if missing:
            raise ValueError(f'thresholds missing for scopes {missing}')
        return out
    if threshold is None:
        raise ValueError('give threshold (all scopes) or thresholds (per scope)')
    return {n: float(threshold) for n in names}


# ----------------------------------------------------------------------------------------- blocks
def _weights(tab: InstanceTable, weighting: str) -> np.ndarray:
    return np.ones(len(tab)) if weighting == 'prefix' else tab.w_bal


def _point(tab: InstanceTable, threshold: float, weighting: str, ece_bins: int, budgets, horizon_bins) -> dict:
    w = _weights(tab, weighting)
    out = {'ranking': M.ranking_metrics(tab.y, tab.score, w),
           'thresholded': M.threshold_metrics(tab.y, tab.score, threshold, w),
           'budgets': {'recall_at_alert_rate': M.recall_at_alert_rate(tab.y, tab.score, budgets, w, 'all'),
                       'recall_at_false_alert_rate': M.recall_at_alert_rate(tab.y, tab.score, budgets, w, 'negatives')}}
    if (tab.score >= 0).all() and (tab.score <= 1).all():
        out['calibration'] = {'ece': M.ece(tab.y, tab.score, w, ece_bins), 'ece_bins': ece_bins,
                              'brier': M.brier(tab.y, tab.score, w)}
    else:
        out['calibration'] = {'ece': None, 'brier': None, 'note': 'scores outside [0, 1]'}
    out['curve'] = M.alert_recall_curve(tab.y, tab.score, w)
    out['horizon'] = M.by_horizon(tab.y, tab.score, tab.events_to_onset, w, horizon_bins, threshold)
    return out


def _block(tab: InstanceTable, threshold: float, n_boot: int, seed: int, ece_bins: int, budgets,
           horizon_bins, with_ci: bool = True) -> dict:
    y_ex = tab.ex_label() if len(tab) else np.zeros(0)
    out = {'n_instances': int(len(tab)), 'n_executions': int(tab.n_exec), 'n_bootstrap_units': len(tab.groups),
           'n_alarmed_executions': int(y_ex.sum()), 'n_negative_executions': int(len(y_ex) - y_ex.sum())}
    if len(tab) == 0:
        return out
    rk = M.Ranker(tab.y, tab.score)
    alert = (tab.score >= threshold).astype(np.float64)
    counts = cluster_counts(len(tab.groups), n_boot, seed) if with_ci else None
    for wt in WEIGHTINGS:
        base = _weights(tab, wt)
        blk = _point(tab, threshold, wt, ece_bins, budgets, horizon_bins)
        if with_ci:
            def rec(mi, me, base=base):
                ww = base * mi
                p = (ww * tab.y).sum()
                return float((ww * tab.y * alert).sum() / p) if p > 0 else float('nan')

            def far(mi, me, base=base):
                ww = base * mi
                n = (ww * (1 - tab.y)).sum()
                return float((ww * (1 - tab.y) * alert).sum() / n) if n > 0 else float('nan')
            blk['ci'] = {
                'auroc': bootstrap(tab, lambda mi, me, base=base: rk.auroc(base * mi), counts=counts),
                'auprc': bootstrap(tab, lambda mi, me, base=base: rk.auprc(base * mi), counts=counts),
                'recall': bootstrap(tab, rec, counts=counts),
                'false_alert_rate': bootstrap(tab, far, counts=counts)}
        out[wt] = blk
    pe = per_execution(tab, threshold)
    ex = {'point': execution_level(tab, threshold, pe=pe)}
    if with_ci:
        ex['ci'] = {k: bootstrap(tab, lambda mi, me, k=k: execution_level(tab, threshold, ex_w=me, pe=pe)[k], counts=counts)
                    for k in ('early_warning_recall', 'false_alert_rate', 'exec_auroc_max_score', 'lead_events_median')}
    out['execution'] = ex
    return out


def _strata(tab: InstanceTable, threshold: float, fields: Sequence[str], n_min: int, n_boot: int, seed: int,
            with_ci: bool = True) -> dict:
    """Strata by EvalMeta field.  Metrics (and cluster-bootstrap CIs) only for strata with >= n_min alarmed
    AND >= n_min negative executions; counts for every stratum.  A field absent from every execution's
    EvalMeta (e.g. ``wiring`` before it is recorded) is reported as unavailable.  None -> 'NA' (in the
    operational scope, LEP 'NA' are the benign executions)."""
    out = {}
    for f in fields:
        if all(m is None or getattr(m, f, None) is None for m in tab.ex_meta):
            out[f] = {'available': False, 'reason': 'no EvalMeta value for this field'}
            continue
        vals = tab.meta_values(f)
        res = {}
        for v in sorted(set(vals.tolist())):
            sub = tab.subset(vals == v)
            y_ex = sub.ex_label()
            na, nn = int(y_ex.sum()), int(len(y_ex) - y_ex.sum())
            r = {'n_instances': int(len(sub)), 'n_executions': int(sub.n_exec), 'n_alarmed_executions': na,
                 'n_negative_executions': nn, 'n_bootstrap_units': len(sub.groups),
                 'reported': bool(na >= n_min and nn >= n_min)}
            if r['reported']:
                for wt in WEIGHTINGS:
                    w = _weights(sub, wt)
                    tm = M.threshold_metrics(sub.y, sub.score, threshold, w)
                    r[wt] = dict(M.ranking_metrics(sub.y, sub.score, w),
                                 **{k: tm[k] for k in ('recall', 'precision', 'false_alert_rate', 'alert_rate')})
                pe = per_execution(sub, threshold)
                r['execution'] = execution_level(sub, threshold, pe=pe)
                if with_ci:
                    rk = M.Ranker(sub.y, sub.score)

                    def stat(mi, me, sub=sub, rk=rk, pe=pe):
                        e = execution_level(sub, threshold, ex_w=me, pe=pe)
                        return {'exec_balanced.auroc': rk.auroc(sub.w_bal * mi), 'exec_balanced.auprc': rk.auprc(sub.w_bal * mi),
                                'prefix.auroc': rk.auroc(mi), 'execution.early_warning_recall': e['early_warning_recall'],
                                'execution.false_alert_rate': e['false_alert_rate'],
                                'execution.exec_auroc_max_score': e['exec_auroc_max_score']}
                    r['ci'] = bootstrap_many(sub, stat, n_boot, seed)
            else:
                r['reason'] = f'fewer than {n_min} alarmed or negative executions'
            res[v] = r
        out[f] = {'available': True, 'values': res,
                  'within_stratum': _within_stratum(tab, vals, n_min, n_boot, seed, with_ci)}
    return out


def _within_stratum(tab: InstanceTable, vals: np.ndarray, n_min: int, n_boot: int, seed: int,
                    with_ci: bool = True) -> dict:
    """Pooled WITHIN-stratum ranking metrics over the ELIGIBLE strata (>= n_min alarmed and >= n_min
    negative executions): AUROC over (alarm, negative) pairs of the same stratum (``auroc_pairs`` =
    sum_s P_s N_s AUROC_s / sum_s P_s N_s), AUPRC averaged over positives with its chance level, equal-weight
    means, and coverage.  Removes all between-stratum signal: e.g. for the LEP field it measures ranking
    among executions of the SAME perturbation type, which a score that only identifies the LEP cannot do
    (its within-LEP AUROC is 0.5).  Same aggregation as ``within_lep`` (evaluation/within.py)."""
    from .landmark import _Strata
    levels = sorted(set(vals.tolist()))
    idx = {v: i for i, v in enumerate(levels)}
    key = np.asarray([idx[v] for v in vals.tolist()], np.int64)
    st = _Strata(tab.y, tab.score, key, tab.inst_ex)
    elig = st.eligible(n_min)
    per_eb = st.per_stratum(tab.w_bal)
    out = {'definition': 'pairs within the same stratum value only, over strata with >= n_min alarmed and >= n_min '
                         'negative executions (auroc_pairs = sum P_s N_s AUROC_s / sum P_s N_s); equal-weight means '
                         'over the same strata (evaluation/within.py)',
           'n_strata': len(levels), 'n_strata_meeting_min': len(elig),
           'exec_balanced': W.pool_eligible(per_eb, elig),
           'prefix': W.pool_eligible(st.per_stratum(np.ones(len(tab))), elig),
           'coverage': W.coverage(st, per_eb, elig)}
    if with_ci and len(tab):
        out['ci'] = {'exec_balanced.auroc_pairs': bootstrap(
            tab, lambda mi, me: W.pool_eligible(st.per_stratum(tab.w_bal * mi), elig)['auroc_pairs'], n_boot, seed)}
    return out


def _by_negative_population(tab: InstanceTable, threshold: float) -> dict:
    """Alarms against the negatives of ONE completeness population at a time."""
    out = {}
    pos = tab.y == 1
    for p in sorted(set(tab.population[tab.y == 0].tolist())):
        sub = tab.subset(pos | (tab.population == p))
        negm = sub.y == 0
        r = {'n_negative_instances': int(negm.sum()),
             'n_negative_executions': int(len(np.unique(sub.inst_ex[negm])))}
        for wt in WEIGHTINGS:
            w = _weights(sub, wt)
            r[wt] = dict(M.ranking_metrics(sub.y, sub.score, w),
                         false_alert_rate=M.threshold_metrics(sub.y, sub.score, threshold, w)['false_alert_rate'])
        r['execution_false_alert_rate'] = execution_level(sub, threshold)['false_alert_rate']
        out[p] = r
    return out


def _by_onset_type(tab: InstanceTable, labels: Mapping, threshold: float) -> dict:
    """Alarmed executions grouped by localization type (handoff vs final checkpoint), each against
    ALL negatives.  ``labels``: uid -> execution label with ``onset`` (labels.m2.M2Label)."""
    kind = np.asarray([('final' if getattr(labels.get(u), 'onset', None) is not None
                        and labels[u].onset.key.startswith('final') else
                        'handoff' if getattr(labels.get(u), 'onset', None) is not None else 'none')
                       for u in tab.ex_uid], dtype=object)[tab.inst_ex] if len(tab) else np.zeros(0, object)
    out = {}
    for k in ('handoff', 'final'):
        m = (tab.y == 0) | ((tab.y == 1) & (kind == k))
        if not ((tab.y == 1) & (kind == k)).any():
            continue
        sub = tab.subset(m)
        out[k] = {'n_alarmed_executions': int(len(np.unique(sub.inst_ex[sub.y == 1]))),
                  'exec_balanced': M.ranking_metrics(sub.y, sub.score, sub.w_bal),
                  'early_warning_recall': execution_level(sub, threshold)['early_warning_recall']}
    return out


def _scope_report(tab: InstanceTable, sc: Scope, threshold: float, *, task: str, level: str, labels, cfg,
                  n_boot: int, seed: int, ece_bins: int, budgets, horizon_bins, strata_fields, strata_n_min: int,
                  sensitivity_ci: bool, threshold_record: Optional[Mapping] = None,
                  within: Optional[Mapping] = None) -> dict:
    blk = lambda t, ci: _block(t, threshold, n_boot, seed, ece_bins, budgets, horizon_bins, with_ci=ci)
    cond_tab = tab.subset(condition_mask(tab, sc.condition))
    st = cond_tab.subset(np.isin(cond_tab.population, sorted(SETS[sc.population_set])))
    out = {'definition': {'condition': sc.condition, 'population_set': sc.population_set,
                          'populations': sorted(SETS[sc.population_set]), 'role': sc.role},
           'threshold': threshold,
           'threshold_record': (dict(threshold_record) if threshold_record is not None else
                                {'source': 'given as a number', 'validation_population': 'not recorded'}),
           'event_level': blk(st, True),
           'handoff_level': blk(st.subset(st.handoff), True)}
    if within is not None:
        ref = within.get('reference_tab')
        ref_st = None
        if ref is not None:
            rc = ref.subset(condition_mask(ref, sc.condition))
            ref_st = rc.subset(np.isin(rc.population, sorted(SETS[sc.population_set])))
        out['within_lep'] = W.within_lep_block(
            st, cfg, level=level, n_min=strata_n_min, n_boot=n_boot, seed=seed, with_ci=True,
            reference_tab=ref_st, reference_name=within.get('reference_name') or 'reference',
            oracle_record=within.get('oracle'), families=within.get('families') or W.ALL_FAMILIES)
    if task == 'm2':
        sens = {}
        for s in SENSITIVITY_SETS:
            extra = sorted(SETS[s] - SETS[sc.population_set])
            sub = cond_tab.subset(np.isin(cond_tab.population, sorted(SETS[s])))
            n_inc = int(len(np.unique(sub.inst_ex[np.isin(sub.population, extra)]))) if len(sub) else 0
            r = {'population_set': s, 'added_populations': extra, 'n_incomplete_negative_executions': n_inc}
            if n_inc == 0:
                r['available'] = False
                r['reason'] = 'no executions of the added populations in the evaluated (and predicted) population'
            else:
                r['available'] = True
                r['event_level'] = blk(sub, sensitivity_ci)
                r['handoff_level'] = blk(sub.subset(sub.handoff), False)
            sens[s] = r
        out['incomplete_evidence_sensitivity'] = sens
        out['by_negative_population'] = _by_negative_population(cond_tab, threshold)
        if labels is not None:
            out['by_onset_type'] = _by_onset_type(st, labels, threshold)
    fields = tuple(strata_fields) + (OPERATIONAL_EXTRA_STRATA if sc.condition == 'all' else ())
    out['strata'] = _strata(st, threshold, fields, strata_n_min, n_boot, seed)
    out['position_sensitivity'] = position_sensitivity(st, threshold, cfg, n_boot=n_boot, seed=seed, level=level)
    return out


def evaluate(ds: ForecastDataset, scores: Mapping, *, threshold: Optional[float] = None,
             thresholds: Optional[Mapping] = None, task: str = 'm2', level: str = 'event', unit: str = 'cluster',
             n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED, ece_bins: int = 10,
             budgets: Sequence[float] = ALERT_BUDGETS, horizon_bins=M.HORIZON_BINS,
             strata_fields: Sequence[str] = STRATA_FIELDS, strata_n_min: int = DEFAULT_STRATA_N_MIN,
             landmarks: Optional[LandmarkConfig] = None, runtime: Optional[Mapping] = None,
             threshold_source: str = 'validation', labels: Optional[Mapping] = None,
             sensitivity_ci: bool = True, reference_scores: Optional[Mapping] = None,
             reference_name: str = 'position_control', lep_oracle: Optional[Mapping] = None,
             within_families: Sequence[str] = W.ALL_FAMILIES, method_name: str = 'method') -> dict:
    """Report with the ``primary`` (headline) and ``operational`` scopes.  ``thresholds``: scope -> threshold
    (or the records of :func:`scope_thresholds`); a single ``threshold`` is applied to every scope.
    ``reference_scores``: the position-only control's test scores (same instances) for the within-LEP block and
    the headline summary; ``lep_oracle``: record of :func:`evaluation.within.lep_oracle_rates` (training-split
    LEP alarm rates) for the PRIVILEGED ORACLE DIAGNOSTIC blocks."""
    thr = _resolve_thresholds(task, threshold, thresholds)
    records = ({k: v for k, v in thresholds.items() if isinstance(v, Mapping)} if thresholds is not None else {})
    cfg = landmarks or LandmarkConfig()
    tab = build_table(ds, scores, unit=unit)
    within = {'reference_tab': build_table(ds, reference_scores, unit=unit) if reference_scores is not None else None,
              'reference_name': reference_name, 'oracle': lep_oracle, 'families': tuple(within_families)}
    rep = {'dataset': ds.name, 'task': task, 'level': level, 'headline': HEADLINE,
           'scope_definitions': {s.name: {'condition': s.condition, 'population_set': s.population_set,
                                          'role': s.role} for s in scopes_for(task)},
           'thresholds': thr, 'threshold_source': threshold_source,
           'bootstrap': {'unit': unit, 'n_boot': n_boot, 'seed': seed},
           'strata_rule': {'fields': list(strata_fields), 'operational_extra_fields': list(OPERATIONAL_EXTRA_STRATA),
                           'n_min_alarmed_executions': strata_n_min, 'n_min_negative_executions': strata_n_min},
           'landmark_config': cfg.to_dict()}
    if task == 'm3':
        rep['operational'] = {'available': False, 'reason': 'M3 has no labels for benign executions'}
    for sc in scopes_for(task):
        rep[sc.name] = _scope_report(tab, sc, thr[sc.name], task=task, level=level, labels=labels, cfg=cfg,
                                     n_boot=n_boot, seed=seed, ece_bins=ece_bins, budgets=budgets,
                                     horizon_bins=horizon_bins, strata_fields=strata_fields,
                                     strata_n_min=strata_n_min, sensitivity_ci=sensitivity_ci,
                                     threshold_record=records.get(sc.name),
                                     within=within if sc.name == HEADLINE else None)
    rep['threshold_populations'] = {sc.name: rep[sc.name]['threshold_record'].get('validation_population')
                                    for sc in scopes_for(task)}
    rep['headline_summary'] = W.headline_summary(
        jsonable(rep[HEADLINE]['within_lep']), method_name=method_name,
        reference_name=reference_name if reference_scores is not None else None, level=level)
    rep['runtime'] = dict(runtime or {})
    return jsonable(rep)


def reference_report(ds: ForecastDataset, scores: Mapping, *, thresholds: Mapping, task: str = 'm2',
                     level: str = 'event', unit: str = 'cluster', n_boot: int = DEFAULT_N_BOOT,
                     seed: int = DEFAULT_SEED, ece_bins: int = 10, budgets: Sequence[float] = ALERT_BUDGETS,
                     horizon_bins=M.HORIZON_BINS, landmarks: Optional[LandmarkConfig] = None) -> dict:
    """A reference method (the position-only control) under the same scopes, thresholds rule and position
    sensitivities as the evaluated method (point blocks; position sensitivities with CIs)."""
    thr = _resolve_thresholds(task, None, thresholds)
    cfg = dataclasses.replace(landmarks or LandmarkConfig(), probe=False)     # the probe is score-independent
    tab = build_table(ds, scores, unit=unit)
    out = {'thresholds': thr}
    for sc in scopes_for(task):
        st = tab.subset(scope_mask(tab, sc.condition, sc.population_set))
        blk = lambda t: _block(t, thr[sc.name], n_boot, seed, ece_bins, budgets, horizon_bins, with_ci=False)
        out[sc.name] = {'event_level': blk(st), 'handoff_level': blk(st.subset(st.handoff)),
                        'position_sensitivity': position_sensitivity(st, thr[sc.name], cfg, n_boot=n_boot, seed=seed,
                                                                     level=level)}
    return jsonable(out)


# ----------------------------------------------------------------------------------------- comparisons
def compare_tables(ta: InstanceTable, tb: InstanceTable, *, threshold_a: float, threshold_b: float,
                   n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED) -> dict:
    """Paired cluster bootstrap of (A - B) on two tables holding the same instances."""
    if len(ta) != len(tb) or not ((ta.uid == tb.uid).all() and (ta.cutoff == tb.cutoff).all()):
        raise ValueError('paired comparison needs identical instances')
    if len(ta) == 0:
        return {'n_instances': 0}
    ra, rb = M.Ranker(ta.y, ta.score), M.Ranker(tb.y, tb.score)
    pa, pb = per_execution(ta, threshold_a), per_execution(tb, threshold_b)
    out = {'n_instances': int(len(ta)), 'n_executions': int(ta.n_exec)}
    for wt in WEIGHTINGS:
        base = _weights(ta, wt)
        out[wt] = {'auroc': paired_bootstrap(ta, lambda mi, me: ra.auroc(base * mi), lambda mi, me: rb.auroc(base * mi),
                                             n_boot, seed),
                   'auprc': paired_bootstrap(ta, lambda mi, me: ra.auprc(base * mi), lambda mi, me: rb.auprc(base * mi),
                                             n_boot, seed)}
    out['execution'] = {k: paired_bootstrap(ta, lambda mi, me, k=k: execution_level(ta, threshold_a, me, pa)[k],
                                            lambda mi, me, k=k: execution_level(tb, threshold_b, me, pb)[k], n_boot, seed)
                        for k in ('early_warning_recall', 'false_alert_rate', 'exec_auroc_max_score')}
    return out


def compare(ds: ForecastDataset, scores_a: Mapping, scores_b: Mapping, *, threshold_a: float, threshold_b: float,
            unit: str = 'cluster', n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED, level: str = 'event') -> dict:
    """Paired cluster bootstrap of method differences (A - B) on ALL instances of ``ds`` (no scope filter)."""
    ta, tb = build_table(ds, scores_a, unit=unit), build_table(ds, scores_b, unit=unit)
    if level == 'handoff':
        ta, tb = ta.subset(ta.handoff), tb.subset(tb.handoff)
    out = compare_tables(ta, tb, threshold_a=threshold_a, threshold_b=threshold_b, n_boot=n_boot, seed=seed)
    out.update({'level': level, 'unit': unit})
    return jsonable(out)


def compare_scopes(ds: ForecastDataset, scores_a: Mapping, scores_b: Mapping, *, thresholds_a: Mapping,
                   thresholds_b: Mapping, task: str = 'm2', level: str = 'event', unit: str = 'cluster',
                   n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                   landmarks: Optional[LandmarkConfig] = None, within_lep: bool = True,
                   strata_n_min: int = DEFAULT_STRATA_N_MIN) -> dict:
    """Paired comparisons (A - B) per scope; each method keeps its own scope thresholds.
    primary: event level, handoff level, the position sensitivities and (``within_lep``) the within-LEP /
    joint statistics of evaluation/within.py; operational: event level."""
    tha, thb = _resolve_thresholds(task, None, thresholds_a), _resolve_thresholds(task, None, thresholds_b)
    cfg = landmarks or LandmarkConfig()
    fa, fb = build_table(ds, scores_a, unit=unit), build_table(ds, scores_b, unit=unit)
    out = {'unit': unit, 'level': level}
    for sc in scopes_for(task):
        m = scope_mask(fa, sc.condition, sc.population_set)
        ta, tb = fa.subset(m), fb.subset(m)
        kw = dict(threshold_a=tha[sc.name], threshold_b=thb[sc.name], n_boot=n_boot, seed=seed)
        r = {'event_level': compare_tables(ta, tb, **kw)}
        if sc.name == HEADLINE:
            r['handoff_level'] = compare_tables(ta.subset(ta.handoff), tb.subset(tb.handoff), **kw)
            r['position_sensitivity'] = compare_position_sensitivity(ta, tb, cfg, n_boot=n_boot, seed=seed, level=level)
            if within_lep and len(ta):
                evs = {'a': W.WithinEvaluator(ta, cfg, level, strata_n_min), 'b': W.WithinEvaluator(tb, cfg, level, strata_n_min)}
                r['within_lep'] = W.run_bootstrap(evs, ta, n_boot, seed, [('a', 'b')])[1]['a_minus_b']
        out[sc.name] = r
    return jsonable(out)

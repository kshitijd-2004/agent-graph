"""Metric correctness (sklearn + hand-computed), execution-level early warning, bootstrap determinism."""
import json
import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from forecasting.core.schema import EvalMeta, ForecastDataset, ObservedEvent, ObservedExecution, PredictionInstance
from forecasting.evaluation import metrics as M
from forecasting.evaluation.bootstrap import bootstrap, cluster_counts, paired_bootstrap
from forecasting.evaluation.execution import execution_level, per_execution, weighted_quantile
from forecasting.evaluation.predictions import load_predictions, save_predictions
from forecasting.evaluation.report import compare, evaluate, validation_threshold
from forecasting.evaluation.runtime import runtime_record, time_scoring
from forecasting.evaluation.table import build_table
from forecasting.evaluation.thresholds import choose_threshold_fast
from forecasting.training.hpo import choose_threshold


def _rand(n=400, seed=0, ties=True):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    s = rng.random(n) + 0.6 * y
    if ties:
        s = np.round(s, 1)
    w = rng.random(n) * 3
    return y, s, w


# ------------------------------------------------------------------------- ranking metrics
@pytest.mark.parametrize('seed', range(5))
@pytest.mark.parametrize('ties', [True, False])
def test_auroc_auprc_match_sklearn(seed, ties):
    y, s, w = _rand(seed=seed, ties=ties)
    assert math.isclose(M.auroc(y, s), roc_auc_score(y, s), rel_tol=1e-12)
    assert math.isclose(M.auroc(y, s, w), roc_auc_score(y, s, sample_weight=w), rel_tol=1e-12)
    assert math.isclose(M.auprc(y, s), average_precision_score(y, s), rel_tol=1e-12)
    assert math.isclose(M.auprc(y, s, w), average_precision_score(y, s, sample_weight=w), rel_tol=1e-12)
    r = M.Ranker(y, s)
    assert math.isclose(r.auroc(w), M.auroc(y, s, w), rel_tol=1e-12)
    assert math.isclose(r.auprc(w), M.auprc(y, s, w), rel_tol=1e-12)


def test_hand_computed_examples():
    y = [1, 0, 1, 0]
    s = [0.9, 0.8, 0.8, 0.1]
    # pairs (pos, neg): (.9,.8)=1 (.9,.1)=1 (.8,.8)=.5 (.8,.1)=1 -> 3.5/4
    assert M.auroc(y, s) == 0.875
    # thresholds: .9 -> P=1 R=.5 ; .8 -> P=2/3 R=1 ; AP = .5*1 + .5*2/3
    assert math.isclose(M.auprc(y, s), 0.5 + 0.5 * 2 / 3)
    assert M.prevalence(y) == 0.5 and M.prevalence(y, [3, 1, 1, 1]) == 4 / 6
    assert math.isnan(M.auroc([1, 1], [0.1, 0.2])) and math.isnan(M.auprc([0, 0], [0.1, 0.2]))
    t = M.threshold_metrics(y, s, 0.8)
    assert t['precision'] == 2 / 3 and t['recall'] == 1.0 and t['f1'] == 0.8
    assert t['alert_rate'] == 0.75 and t['false_alert_rate'] == 0.5


def test_calibration_metrics():
    y = np.array([0, 1, 1, 0, 1])
    s = np.array([0.05, 0.15, 0.95, 0.85, 1.0])
    # bins (10): {0: [0.05 / y0]}, {1: [0.15 / y1]}, {8: [0.85 / y0]}, {9: [0.95, 1.0 / y1, y1]}
    exp = (1 * 0.05 + 1 * 0.85 + 1 * 0.85 + 2 * abs(1 - 0.975)) / 5
    assert math.isclose(M.ece(y, s, n_bins=10), exp)
    assert math.isclose(M.brier(y, s), brier_score_loss(y, s))
    yy, ss, ww = _rand(seed=3, ties=False)
    ss = ss / ss.max()
    assert math.isclose(M.brier(yy, ss, ww), brier_score_loss(yy, ss, sample_weight=ww))
    with pytest.raises(ValueError):
        M.ece([0, 1], [0.5, 1.5])


def test_alert_curves_and_budgets():
    y, s, w = _rand(seed=2)
    c = M.alert_recall_curve(y, s, w, max_points=None)
    assert all(a <= b + 1e-12 for a, b in zip(c['alert_rate'], c['alert_rate'][1:]))
    assert all(a <= b + 1e-12 for a, b in zip(c['recall'], c['recall'][1:]))
    assert math.isclose(c['recall'][-1], 1.0) and math.isclose(c['alert_rate'][-1], 1.0)
    thin = M.alert_recall_curve(y, s, w, max_points=5)
    assert len(thin['recall']) <= 5 and thin['recall'][-1] == c['recall'][-1]
    b = M.recall_at_alert_rate(y, s, [0.0, 0.1, 1.0], w)
    assert b['0'] == 0.0 and b['1'] == 1.0
    t = 0.7
    tm = M.threshold_metrics(y, s, t, w)
    assert b['0.1'] <= 1.0
    rb = M.recall_at_alert_rate(y, s, [tm['alert_rate']], w)
    assert rb[f'{tm["alert_rate"]:g}'] >= tm['recall'] - 1e-12


def test_by_horizon():
    y = np.array([1, 1, 1, 0, 0])
    s = np.array([0.9, 0.2, 0.6, 0.5, 0.1])
    h = np.array([1, 3, 40, np.nan, np.nan])
    rows = M.by_horizon(y, s, h, threshold=0.55)
    first = rows[0]
    assert first['n_pos'] == 1 and first['auroc'] == 1.0 and first['recall_at_threshold'] == 1.0
    second = rows[1]
    assert second['n_pos'] == 1 and second['auroc'] == 0.5 and second['recall_at_threshold'] == 0.0
    assert sum(r['n_pos'] for r in rows) == 3


# ------------------------------------------------------------------------- dataset helpers
def _ex(uid, n):
    ev = tuple(ObservedEvent(idx=i, event_id=str(i), event_type='reasoning', t_rel=float(2 * i), role='a') for i in range(n))
    return ObservedExecution(uid, ev)


def toy_dataset():
    """4 executions in 3 clusters: A alarmed (onset 5), B alarmed (onset 3), C negative, D negative (benign)."""
    spec = {'A': (1, 5, 'c1', 'perturbed'), 'B': (1, 3, 'c2', 'perturbed'), 'C': (0, 6, 'c2', 'perturbed'),
            'D': (0, 4, 'c3', 'benign')}
    execs, insts, meta = [], [], {}
    for uid, (y, n, cl, cond) in spec.items():
        execs.append(_ex(uid, 10))
        meta[uid] = EvalMeta(uid, 'tid-' + uid, 'fx-' + uid, 'fam', 'topo', cond, 'LEP' if cond == 'perturbed' else None,
                             None, 0, cluster=cl, company='co')
        for t in range(n):
            insts.append(PredictionInstance(uid, t, y, t % 2 == 1, 'alarm' if y else ('neg_complete' if cond == 'perturbed'
                                                                                    else 'benign_neg_complete'),
                                            events_to_onset=(n - t) if y else None,
                                            checkpoints_to_onset=(1 + (n - t) // 2) if y else None,
                                            seconds_to_onset=2.0 * (n - t) if y else None, weight=1.0 / n))
    return ForecastDataset(execs, insts, meta, 'toy')


def toy_scores():
    return {'A': np.array([.1, .2, .8, .9, .7]), 'B': np.array([.1, .1, .1]),
            'C': np.array([.1, .6, .9, .2, .1, .1]), 'D': np.array([.1, .2, .3, .1])}


# ------------------------------------------------------------------------- execution level
def test_execution_level_early_warning_counts_once():
    ds = toy_dataset()
    tab = build_table(ds, toy_scores())
    pe = per_execution(tab, 0.5)
    i = {u: k for k, u in enumerate(tab.ex_uid)}
    assert pe['alerted'][i['A']] and not pe['alerted'][i['B']] and pe['alerted'][i['C']] and not pe['alerted'][i['D']]
    assert pe['first_alert'][i['A']] == 2 and pe['lead_events'][i['A']] == 3
    assert pe['lead_checkpoints'][i['A']] == 1 + 3 // 2 and pe['lead_seconds'][i['A']] == 6.0
    ex = execution_level(tab, 0.5)
    assert ex['early_warning_recall'] == 0.5          # A warned (three alerts, counted once), B not
    assert ex['false_alert_rate'] == 0.5              # C alerted, D not
    assert ex['lead_events_median'] == 3.0
    # execution AUROC on max scores: A .9, B .1, C .9, D .3 -> pairs (A,C)=.5 (A,D)=1 (B,C)=0 (B,D)=0
    assert ex['exec_auroc_max_score'] == 0.375
    # multiplicities: A counted twice -> recall 2/3
    w = np.ones(4)
    w[i['A']] = 2
    assert math.isclose(execution_level(tab, 0.5, ex_w=w)['early_warning_recall'], 2 / 3)
    assert weighted_quantile(np.array([1., 2., 3.]), np.array([1., 1., 1.]), 0.5) == 2.0


def test_table_subset_rebalances_and_rejects_mixed_labels():
    tab = build_table(toy_dataset(), toy_scores())
    sub = tab.subset(tab.handoff)
    for k in range(sub.n_exec):
        assert math.isclose(sub.w_bal[sub.inst_ex == k].sum(), 1.0)
    assert set(sub.cutoff % 2) == {1}
    bad = ForecastDataset([_ex('Z', 3)], [PredictionInstance('Z', 0, 1, False, 'alarm'),
                                          PredictionInstance('Z', 1, 0, False, 'neg_complete')], {}, 'bad')
    with pytest.raises(ValueError):
        per_execution(build_table(bad, {'Z': [0.1, 0.2]}), 0.5)


# ------------------------------------------------------------------------- bootstrap
def test_bootstrap_determinism_and_cluster_resampling():
    tab = build_table(toy_dataset(), toy_scores())
    assert tab.groups == ['c1', 'c2', 'c3']
    rk = M.Ranker(tab.y, tab.score)
    a = bootstrap(tab, lambda mi, me: rk.auroc(mi), n_boot=300, seed=11)
    b = bootstrap(tab, lambda mi, me: rk.auroc(mi), n_boot=300, seed=11)
    c = bootstrap(tab, lambda mi, me: rk.auroc(mi), n_boot=300, seed=12)
    assert a == b                                     # same seed -> identical draws and interval
    assert c['n_boot'] == 300 and not (cluster_counts(3, 300, 11) == cluster_counts(3, 300, 12)).all()
    assert math.isclose(a['estimate'], M.auroc(tab.y, tab.score))
    seen = []

    def stat(mi, me):
        for g in range(len(tab.groups)):          # instances of one cluster share a multiplicity
            assert len(set(mi[tab.inst_group == g])) <= 1
        seen.append(mi.sum())
        return 0.0
    bootstrap(tab, stat, n_boot=20, seed=1)
    assert len(set(seen)) > 1
    cc = cluster_counts(3, 50, 5)
    assert (cc.sum(1) == 3).all() and (cluster_counts(3, 50, 5) == cc).all()


def test_paired_bootstrap():
    tab = build_table(toy_dataset(), toy_scores())
    rk = M.Ranker(tab.y, tab.score)
    rk2 = M.Ranker(tab.y, 1 - tab.score)
    same = paired_bootstrap(tab, lambda mi, me: rk.auroc(mi), lambda mi, me: rk.auroc(mi), n_boot=100, seed=3)
    assert same['difference'] == 0 and same['ci'] == [0.0, 0.0]
    diff = paired_bootstrap(tab, lambda mi, me: rk.auroc(mi), lambda mi, me: rk2.auroc(mi), n_boot=100, seed=3)
    assert math.isclose(diff['difference'], 2 * M.auroc(tab.y, tab.score) - 1)


# ------------------------------------------------------------------------- report, thresholds, I/O
def test_evaluate_report_structure():
    ds = toy_dataset()
    rep = evaluate(ds, toy_scores(), threshold=0.5, n_boot=50, seed=1, strata_n_min=1)
    json.dumps(rep)                                    # JSON-serializable (NaN -> None)
    assert rep['headline'] == 'primary' and set(rep['thresholds']) == {'primary', 'operational'}
    op = rep['operational']['event_level']             # benign + perturbed, complete-evidence negatives
    assert op['n_instances'] == 18 and rep['operational']['handoff_level']['n_instances'] < 18
    for wt in ('prefix', 'exec_balanced'):
        assert set(op[wt]) >= {'ranking', 'thresholded', 'calibration', 'curve', 'horizon', 'budgets', 'ci'}
        assert op[wt]['ranking']['prevalence'] is not None
    tab = build_table(ds, toy_scores())
    assert math.isclose(op['exec_balanced']['ranking']['auroc'], M.auroc(tab.y, tab.score, tab.w_bal))
    assert op['execution']['point']['early_warning_recall'] == 0.5
    pr = rep['primary']['event_level']                 # perturbed executions only (A, B, C)
    assert pr['n_executions'] == 3 and pr['n_alarmed_executions'] == 2 and pr['n_negative_executions'] == 1
    wp = tab.subset(tab.meta_values('condition') == 'perturbed')
    assert math.isclose(pr['exec_balanced']['ranking']['auroc'], M.auroc(wp.y, wp.score, wp.w_bal))
    assert 'ci' in rep['primary']['handoff_level']['prefix']
    assert set(rep['operational']['strata']['condition']['values']) == {'benign', 'perturbed'}
    assert 'condition' not in rep['primary']['strata']
    assert rep['primary']['strata']['wiring'] == {'available': False, 'reason': 'no EvalMeta value for this field'} \
        or rep['primary']['strata']['wiring']['available']
    assert set(rep['operational']['by_negative_population']) == {'neg_complete', 'benign_neg_complete'}
    assert set(rep['primary']['by_negative_population']) == {'neg_complete'}
    for sc in ('primary', 'operational'):
        assert rep[sc]['incomplete_evidence_sensitivity']['robust_incomplete']['available'] is False
        assert 'handoff_landmarks' in rep[sc]['position_sensitivity']
    cmp = compare(ds, toy_scores(), toy_scores(), threshold_a=.5, threshold_b=.5, n_boot=20)
    assert cmp['prefix']['auroc']['difference'] == 0


@pytest.mark.parametrize('seed', range(6))
@pytest.mark.parametrize('ties', [True, False])
def test_fast_threshold_equals_hpo(seed, ties):
    y, s, _ = _rand(n=300, seed=seed, ties=ties)
    uids = [f'e{i // 7}' for i in range(len(y))]
    for k in range(0, len(y), 7):                      # labels constant within an execution
        y[k:k + 7] = y[k]
    assert choose_threshold_fast(y, s, uids) == choose_threshold(y, s, uids, fast=False)
    for r in (0.0, 0.05, 0.3, 1.0):
        assert choose_threshold_fast(y, s, uids, 'alert_rate', r) == choose_threshold(y, s, uids, 'alert_rate', r, fast=False)
    z = np.zeros_like(y)
    assert choose_threshold_fast(z, s, uids) == choose_threshold(z, s, uids, fast=False)
    assert choose_threshold_fast(z + 1, s, uids, 'alert_rate', 0.1) == choose_threshold(z + 1, s, uids, 'alert_rate', 0.1)


def test_validation_threshold_uses_hpo_rule():
    ds = toy_dataset()
    tab = build_table(ds, toy_scores())
    assert validation_threshold(ds, toy_scores()) == choose_threshold(tab.y, tab.score, tab.uid.tolist())


def test_predictions_roundtrip(tmp_path):
    ds = toy_dataset()
    p = tmp_path / 'p.npz'
    save_predictions(p, toy_scores(), ds.cutoffs_by_uid(), meta={'method': 'toy'})
    back, meta = load_predictions(p)
    assert meta == {'method': 'toy'} and len(back) == 18 and back[('A', 3)] == 0.9
    t1 = build_table(ds, toy_scores())
    t2 = build_table(ds, back)
    assert (t1.score == t2.score).all()


class _Dummy:
    def score_execution(self, ex, cutoffs):
        return np.full(len(cutoffs), 0.5)


def test_time_scoring_records_fields():
    ds = toy_dataset()
    scores, rec = time_scoring(_Dummy(), ds)
    assert set(scores) == {'A', 'B', 'C', 'D'}
    assert rec['n_instances'] == 18 and rec['n_events_processed'] == 5 + 3 + 6 + 4
    assert rec['per_event_latency_ms'] >= 0
    rr = runtime_record({'wall_seconds': 12.0}, rec)
    assert rr['train_seconds'] == 12.0 and 'peak_gpu_mem_bytes' in rr

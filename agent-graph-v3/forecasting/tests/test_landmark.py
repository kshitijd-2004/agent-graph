"""Landmark / matched-opportunity / position-stratified sensitivities (evaluation/landmark.py) on
hand-constructed instances: a position-only score has high pooled AUROC (prefix truncation at onset)
but ~0.5 once alarms and negatives are compared at the same prefix position."""
import json
import math

import numpy as np
import pytest

from forecasting.core.schema import EvalMeta, ForecastDataset, ObservedEvent, ObservedExecution, PredictionInstance
from forecasting.evaluation import metrics as M
from forecasting.evaluation.landmark import LandmarkConfig, compare_position_sensitivity, position_sensitivity
from forecasting.evaluation.report import compare_scopes, evaluate, reference_report
from forecasting.evaluation.table import build_table


def _exec(uid, n, handoffs):
    hs = set(handoffs)
    ev = tuple(ObservedEvent(idx=i, event_id=str(i), event_type='agent_handoff' if i in hs else 'reasoning',
                             t_rel=float(i), role='a') for i in range(n))
    return ObservedExecution(uid, ev)


def make_ds(n_per_class=40, seed=0, random_gaps=False, onset_k=3, n_handoffs=7, alarm_cond='perturbed',
            n_benign=0, cluster_size=4):
    """Alarms: instances t < pos(onset_k-th handoff); negatives: t < last handoff + 5.  Handoff positions are
    fixed (5, 10, 15, ...) or drawn i.i.d. independently of the label."""
    rng = np.random.default_rng(seed)
    execs, insts, meta = [], [], {}
    spec = [('a', 1, alarm_cond)] * n_per_class + [('n', 0, 'perturbed')] * n_per_class + [('b', 0, 'benign')] * n_benign
    for j, (tag, y, cond) in enumerate(spec):
        uid = f'{tag}{j:04d}'
        gaps = rng.integers(3, 9, n_handoffs) if random_gaps else np.full(n_handoffs, 5)
        hpos = np.cumsum(gaps).tolist()
        n = hpos[-1] + 10
        execs.append(_exec(uid, n, hpos))
        end = hpos[onset_k - 1] if y else hpos[-1] + 5
        meta[uid] = EvalMeta(uid, 't' + uid, 'fx' + uid, 'fam', 'topo', cond, 'LEP_X' if cond == 'perturbed' else None,
                             None, 0, cluster=f'c{j // cluster_size}')
        pop = 'alarm' if y else ('neg_complete' if cond == 'perturbed' else 'benign_neg_complete')
        for t in range(end):
            insts.append(PredictionInstance(uid, t, y, t in hpos, pop, events_to_onset=(end - t) if y else None,
                                            checkpoints_to_onset=1 if y else None, seconds_to_onset=float(end - t) if y else None,
                                            weight=1.0 / end))
    return ForecastDataset(execs, insts, meta, 'landmark-toy')


def position_scores(ds):
    return {u: 1.0 / (1.0 + np.asarray(cs, np.float64)) for u, cs in ds.cutoffs_by_uid().items()}


def noise_scores(ds, seed=1):
    rng = np.random.default_rng(seed)
    return {u: rng.random(len(cs)) for u, cs in sorted(ds.cutoffs_by_uid().items())}


CFG = LandmarkConfig(handoff_k=6, event_positions=(2, 4, 8, 12), min_executions=5)


def test_table_landmark_fields():
    ds = make_ds(n_per_class=2)
    tab = build_table(ds, position_scores(ds))
    for u in ('a0000', 'n0002'):
        m = tab.uid == u
        hi = dict(zip(tab.cutoff[m].tolist(), tab.handoff_index[m].tolist()))
        hs = dict(zip(tab.cutoff[m].tolist(), tab.handoffs_seen[m].tolist()))
        assert hi[5] == 1 and hi[10] == 2 and hi[4] == 0 and hi.get(15, 3) == 3
        assert hs[4] == 0 and hs[5] == 1 and hs[9] == 1 and hs[10] == 2
    assert 15 not in tab.cutoff[tab.uid == 'a0000']                    # alarm bound: t < pos(3rd handoff)
    sub = tab.subset(tab.uid == 'a0000')
    assert (sub.handoff_index == tab.handoff_index[tab.uid == 'a0000']).all()


def test_position_score_high_pooled_but_chance_when_matched():
    ds = make_ds()
    tab = build_table(ds, position_scores(ds))
    pooled_eb = M.auroc(tab.y, tab.score, tab.w_bal)
    pooled_pf = M.auroc(tab.y, tab.score)
    assert pooled_eb > 0.75 and pooled_pf > 0.75                    # truncation artefact
    ps = position_sensitivity(tab, 0.5, CFG, n_boot=50, seed=3)
    hl = ps['handoff_landmarks']
    assert [r['landmark'] for r in hl['per_landmark']] == [1, 2, 3, 4, 5, 6]
    risk = {r['landmark']: (r['n_alarmed_executions'], r['n_negative_executions']) for r in hl['per_landmark']}
    assert risk[1] == risk[2] == (40, 40) and risk[3] == (0, 40)      # alarms leave the risk set at onset
    assert hl['stratified']['auroc_pairs'] == 0.5 and hl['stratified']['n_strata_pairs'] == 2
    assert all(r['auroc'] == 0.5 for r in hl['per_landmark'] if r['landmark'] <= 2)
    assert ps['event_landmarks']['stratified']['auroc_pairs'] == 0.5
    assert hl['matched_opportunity']['stratified']['auroc_pairs'] == 0.5
    assert ps['ci']['handoff_landmarks.auroc_pairs']['ci'] == [0.5, 0.5]
    # position-stratified: exact (width-1) bins remove the signal, log2 bins only partly
    exact = position_sensitivity(tab, 0.5, LandmarkConfig(position_bins=tuple(range(60)), min_executions=5),
                                 n_boot=10, seed=3, with_ci=False)
    assert exact['position_stratified']['event_index']['exec_balanced']['auroc_pairs'] == 0.5
    assert exact['position_stratified']['event_index']['prefix']['auroc_pairs'] == 0.5
    assert ps['position_stratified']['handoffs_seen']['exec_balanced']['auroc_pairs'] == 0.5  # exact h(t) bins
    assert ps['position_stratified']['event_index']['exec_balanced']['auroc_pairs'] > 0.5     # log2 bins: residual
    # probe: -t has the same pooled skill (no fitting), chance under the landmark sensitivities
    pr = ps['position_probe']['neg_event_index']
    assert math.isclose(pr['pooled']['exec_balanced']['auroc'], pooled_eb)
    assert pr['sensitivities']['handoff_landmarks.auroc_pairs'] == 0.5
    json.dumps(ps)


def test_random_handoff_gaps_landmark_auroc_near_chance():
    ds = make_ds(n_per_class=300, seed=5, random_gaps=True)
    tab = build_table(ds, position_scores(ds))
    assert M.auroc(tab.y, tab.score, tab.w_bal) > 0.75
    ps = position_sensitivity(tab, 0.5, CFG, with_ci=False)
    assert abs(ps['handoff_landmarks']['stratified']['auroc_pairs'] - 0.5) < 0.06
    assert abs(ps['handoff_landmarks']['stratified']['auroc_equal'] - 0.5) < 0.06
    assert ps['event_landmarks']['stratified']['auroc_pairs'] == 0.5     # same cutoff for everyone


def test_unequal_opportunities_and_matched_execution_metric():
    ds = make_ds(n_per_class=200, seed=2)
    tab = build_table(ds, noise_scores(ds))
    rep = evaluate(ds, noise_scores(ds), threshold=0.99, n_boot=20, seed=1, landmarks=CFG, strata_n_min=5)
    unmatched = rep['primary']['event_level']['execution']['point']['exec_auroc_max_score']
    # alarms have 15 cutoffs, negatives 40: P(max_alarm > max_negative) = 15 / 55 for i.i.d. noise
    assert abs(unmatched - 15 / 55) < 0.07
    mo = rep['primary']['position_sensitivity']['handoff_landmarks']['matched_opportunity']
    assert abs(mo['stratified']['auroc_pairs'] - 0.5) < 0.06
    for r in mo['per_landmark']:
        if r['meets_min_sample']:
            assert abs(r['exec_auroc_max_all_cutoffs_same_executions'] - 15 / 55) < 0.1
    opp = rep['primary']['position_sensitivity']['opportunities']
    assert opp['alarm']['eligible_instances_per_execution']['median'] == 15
    assert opp['negative']['eligible_instances_per_execution']['median'] == 40
    assert math.isclose(opp['alarm']['mean_cutoff_exec_balanced_weighting'], 7.0)
    assert math.isclose(opp['negative']['mean_cutoff_exec_balanced_weighting'], 19.5)
    assert opp['at_risk_by_handoff_landmark'][2] == {'landmark': 3, 'alarm': 0, 'negative': 200}
    assert tab.n_exec == 400


def test_min_sample_rule_and_config():
    ds = make_ds(n_per_class=6)
    tab = build_table(ds, position_scores(ds))
    ps = position_sensitivity(tab, 0.5, LandmarkConfig(min_executions=10), with_ci=False)
    for r in ps['handoff_landmarks']['per_landmark']:
        assert not r['meets_min_sample'] and 'auroc' not in r
    assert ps['handoff_landmarks']['stratified']['auroc_pairs'] == 0.5        # pairs average ignores n_min
    assert math.isnan(ps['handoff_landmarks']['stratified']['auroc_equal'])   # equal weights need n_min
    c = LandmarkConfig.from_mapping({'handoff_k': '3', 'position_bins': [8, 0, 2], 'unknown': 1}, min_executions=4)
    assert c.handoff_k == 3 and c.position_bins == (0, 2, 8) and c.min_executions == 4
    with pytest.raises(ValueError):
        LandmarkConfig.from_mapping({'position_bins': [1, 2]})
    hl = position_sensitivity(tab.subset(tab.handoff), 0.5, CFG, with_ci=False, level='handoff')
    assert 'skipped' in hl['event_landmarks'] and hl['handoff_landmarks']['stratified']['auroc_pairs'] == 0.5


def test_reference_and_paired_landmark_comparison_deterministic():
    ds = make_ds(n_per_class=30, n_benign=20, seed=4)
    method, ref = noise_scores(ds, 7), position_scores(ds)
    th = {'primary': 0.5, 'operational': 0.5}
    r1 = reference_report(ds, ref, thresholds=th, n_boot=30, seed=2, landmarks=CFG)
    r2 = reference_report(ds, ref, thresholds=th, n_boot=30, seed=2, landmarks=CFG)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    assert r1['primary']['position_sensitivity']['handoff_landmarks']['stratified']['auroc_pairs'] == 0.5
    assert 'position_probe' not in r1['primary']['position_sensitivity']
    assert r1['operational']['event_level']['n_executions'] == 80 and r1['primary']['event_level']['n_executions'] == 60
    cmp = compare_scopes(ds, method, ref, thresholds_a=th, thresholds_b=th, n_boot=30, seed=2, landmarks=CFG)
    assert set(cmp['primary']) == {'event_level', 'handoff_level', 'position_sensitivity', 'within_lep'}
    assert cmp['primary']['within_lep']['lep_x_handoff_landmark.auroc_pairs']['b'] == 0.5   # position-only score
    assert set(cmp['operational']) == {'event_level'}
    d = cmp['primary']['position_sensitivity']['handoff_landmarks.auroc_pairs']
    assert d['b'] == 0.5 and math.isclose(d['difference'], d['a'] - 0.5)
    tab = build_table(ds, method)
    prim = tab.subset(tab.meta_values('condition') == 'perturbed')
    same = compare_position_sensitivity(prim, prim, CFG, n_boot=20, seed=1)
    assert all(v['difference'] == 0 and v['ci'] == [0.0, 0.0] for v in same.values() if v['n_defined'])

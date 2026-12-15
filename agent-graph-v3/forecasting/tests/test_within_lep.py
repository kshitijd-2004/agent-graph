"""Within-LEP aggregation, joint LEP x prefix-position evaluation, the headline summary and the LEP oracle
diagnostic (evaluation/within.py; docs/EVALUATION.md sec. 9-11) on hand-constructed instances.

The constructed population has three LEPs with different alarm rates (so the LEP alone gives pooled skill)
and onset truncation (so prefix position alone gives skill, also within an LEP).  A score that depends only
on LEP and position must get exactly 0.5 in the joint (LEP x position) metrics; a score with execution-
specific signal must keep its skill; the LEP oracle must get exactly 0.5 within LEP and never appear as a
method row or in a paired comparison."""
import json

import numpy as np
import pytest

from forecasting.core.schema import EvalMeta, ForecastDataset, ObservedEvent, ObservedExecution, PredictionInstance
from forecasting.evaluation import metrics as M
from forecasting.evaluation import within as W
from forecasting.evaluation.landmark import LandmarkConfig
from forecasting.evaluation.report import _strata, compare_scopes, evaluate
from forecasting.evaluation.table import build_table

LEPS = (('LEP_A', 30, 20), ('LEP_B', 12, 40), ('LEP_C', 3, 30))      # (LEP, alarmed, negative executions)
RATE = {'LEP_A': 0.6, 'LEP_B': 0.3, 'LEP_C': 0.1}
CFG = LandmarkConfig(handoff_k=4, event_positions=(2, 4, 8), min_executions=5)
N_MIN = 5


def _exec(uid, n, hpos):
    hs = set(hpos)
    return ObservedExecution(uid, tuple(ObservedEvent(idx=i, event_id=str(i), event_type='agent_handoff' if i in hs
                                                      else 'reasoning', t_rel=float(i), role='a') for i in range(n)))


def make_ds(seed=0, random_gaps=False, leps=LEPS, n_benign=0):
    """Alarms end before a random 3rd-5th handoff (onset truncation); negatives at last handoff + 5."""
    rng = np.random.default_rng(seed)
    spec = [(lep, y, 'perturbed') for lep, na, nn in leps for y in [1] * na + [0] * nn]
    spec += [(None, 0, 'benign')] * n_benign
    execs, insts, meta = [], [], {}
    for j, (lep, y, cond) in enumerate(spec):
        uid = f'x{j:04d}'
        gaps = rng.integers(3, 8, 7) if random_gaps else np.full(7, 5)
        hpos = np.cumsum(gaps).tolist()
        execs.append(_exec(uid, hpos[-1] + 10, hpos))
        end = hpos[int(rng.integers(2, 5))] if y else hpos[-1] + 5
        meta[uid] = EvalMeta(uid, 't' + uid, 'fx' + uid, 'fam', 'topo', cond, lep, None, 0, cluster=f'c{j // 3}')
        pop = 'alarm' if y else ('neg_complete' if cond == 'perturbed' else 'benign_neg_complete')
        insts += [PredictionInstance(uid, t, y, t in hpos, pop, events_to_onset=(end - t) if y else None,
                                     checkpoints_to_onset=1 if y else None, seconds_to_onset=1.0 if y else None,
                                     weight=1.0 / end) for t in range(end)]
    return ForecastDataset(execs, insts, meta, 'within-toy')


def _labels(ds):
    y = {}
    for i in ds.instances:
        y[i.uid] = max(y.get(i.uid, 0), i.y)
    return y


def lep_position_scores(ds):
    """Depends ONLY on the LEP and the event index t (decreasing: the truncation artefact)."""
    return {u: RATE.get(ds.meta[u].lep, 0.0) + 0.2 / (1.0 + np.asarray(cs, np.float64))
            for u, cs in ds.cutoffs_by_uid().items()}


def lep_handoff_scores(ds):
    """Depends ONLY on the LEP and the number of handoffs seen h(t)."""
    out = {}
    for u, cs in ds.cutoffs_by_uid().items():
        h = np.cumsum([e.event_type == 'agent_handoff' for e in ds.by_uid[u].events])
        out[u] = RATE.get(ds.meta[u].lep, 0.0) - 0.05 * h[np.asarray(cs)]
    return out


def signal_scores(ds, seed=3):
    """LEP + position + an execution-specific signal (the label) + noise."""
    rng = np.random.default_rng(seed)
    y = _labels(ds)
    base = lep_position_scores(ds)
    return {u: base[u] + 0.3 * y[u] + 0.05 * rng.random(len(base[u])) for u in sorted(base)}


def primary_table(ds, scores):
    tab = build_table(ds, scores)
    return tab.subset((tab.meta_values('condition') == 'perturbed') & np.isin(tab.population, ['alarm', 'neg_complete']))


def _keys(o, prefix=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield prefix + str(k)
            yield from _keys(v, prefix + str(k) + '.')
    elif isinstance(o, list):
        for v in o:
            yield from _keys(v, prefix)


# ------------------------------------------------------------------------- C: aggregation definition
def test_within_lep_pooled_auroc_is_pair_weighted_over_eligible_leps_and_equals_within_pairs_auroc():
    ds = make_ds()
    tab = primary_table(ds, signal_scores(ds))
    blk = W.within_lep_block(tab, CFG, n_min=N_MIN, with_ci=False)
    fam = blk['families']['lep']
    lep = tab.meta_values('lep')
    y_ex = tab.ex_label()
    lep_ex = np.asarray([m.lep for m in tab.ex_meta], object)
    per = {}
    for v, na, nn in LEPS:
        m = lep == v
        assert (int(y_ex[lep_ex == v].sum()), int((lep_ex == v).sum() - y_ex[lep_ex == v].sum())) == (na, nn)
        per[v] = (na, nn, M.auroc(tab.y[m], tab.score[m], tab.w_bal[m]), M.auprc(tab.y[m], tab.score[m], tab.w_bal[m]),
                  na / (na + nn))
    elig = [v for v, na, nn in LEPS if na >= N_MIN and nn >= N_MIN]
    assert elig == ['LEP_A', 'LEP_B']                                   # LEP_C (3 alarmed) is not eligible
    pairs = sum(per[v][0] * per[v][1] for v in elig)
    want = sum(per[v][0] * per[v][1] * per[v][2] for v in elig) / pairs
    got = fam['exec_balanced']
    assert got['auroc_pairs'] == pytest.approx(want, abs=1e-12)
    assert got['auroc_equal'] == pytest.approx(np.mean([per[v][2] for v in elig]), abs=1e-12)
    assert got['auprc_positives'] == pytest.approx(sum(per[v][0] * per[v][3] for v in elig) / sum(per[v][0] for v in elig))
    assert got['chance_auprc_positives'] == pytest.approx(sum(per[v][0] * per[v][4] for v in elig) / sum(per[v][0] for v in elig))
    assert got['pairs'] == pytest.approx(pairs)
    # brute force: P(alarm instance outranks negative instance) over within-LEP execution pairs, instances
    # drawn uniformly within each execution (= exec-balanced weights)
    num = den = 0.0
    for v in elig:
        ia = [np.nonzero((tab.inst_ex == e))[0] for e in np.nonzero((lep_ex == v) & (y_ex == 1))[0]]
        ib = [np.nonzero((tab.inst_ex == e))[0] for e in np.nonzero((lep_ex == v) & (y_ex == 0))[0]]
        for a in ia:
            for b in ib:
                d = tab.score[a][:, None] - tab.score[b][None, :]
                num += ((d > 0) + 0.5 * (d == 0)).mean()
                den += 1
    assert got['auroc_pairs'] == pytest.approx(num / den, abs=1e-12)
    # per-LEP cells and coverage
    cells = {c['cell']['lep']: c for c in fam['cells']}
    assert not cells['LEP_C']['eligible'] and 'auroc' not in cells['LEP_C']
    assert cells['LEP_A']['auroc'] == pytest.approx(per['LEP_A'][2]) and cells['LEP_B']['prevalence'] == pytest.approx(12 / 52)
    cov = fam['coverage']
    assert cov['n_cells'] == 3 and cov['n_cells_eligible'] == 2
    assert cov['alarmed_executions'] == {'total': 45, 'in_eligible_cells': 42, 'share': 42 / 45}
    assert cov['negative_executions']['share'] == pytest.approx(60 / 90)
    assert cov['pairs']['share'] == pytest.approx(pairs / (pairs + 3 * 30))


def test_strata_within_stratum_uses_the_same_eligible_aggregation():
    ds = make_ds()
    tab = primary_table(ds, signal_scores(ds))
    st = _strata(tab, 0.5, ('lep',), N_MIN, 0, 1, with_ci=False)['lep']['within_stratum']
    blk = W.within_lep_block(tab, CFG, n_min=N_MIN, with_ci=False)['families']['lep']
    assert st['exec_balanced'] == blk['exec_balanced'] and st['prefix'] == blk['prefix']
    assert st['coverage'] == blk['coverage'] and st['n_strata_meeting_min'] == 2


# ------------------------------------------------------------------------- D: joint evaluation
def test_lep_and_position_only_score_gets_exactly_half_in_joint_metrics():
    ds = make_ds()
    tab = primary_table(ds, lep_position_scores(ds))
    assert M.auroc(tab.y, tab.score, tab.w_bal) > 0.75                  # pooled: LEP + truncation artefact
    exact = LandmarkConfig(handoff_k=4, event_positions=(2, 4, 8), position_bins=tuple(range(0, 60)), min_executions=5)
    ev = W.WithinEvaluator(tab, exact, 'event', N_MIN)
    st = ev.stats(np.ones(len(tab)), np.ones(tab.n_exec))
    assert st['lep.auroc_pairs'] > 0.6                                  # within LEP the position artefact remains
    for f in ('lep_x_handoff_landmark', 'lep_x_event_landmark', 'lep_x_event_index_bin', 'lep_x_matched_opportunity'):
        assert st[f'{f}.auroc_pairs'] == pytest.approx(0.5, abs=1e-12), f
        assert ev.family_block(f)['coverage']['n_cells_eligible'] > 0, f
    # random handoff gaps: a score of LEP and handoffs seen is constant within (LEP, handoff landmark) and
    # within exact handoffs-seen bins
    ds2 = make_ds(seed=5, random_gaps=True)
    tab2 = primary_table(ds2, lep_handoff_scores(ds2))
    ev2 = W.WithinEvaluator(tab2, LandmarkConfig(handoff_k=4, handoff_bins=tuple(range(0, 9)), min_executions=5), 'event', N_MIN)
    st2 = ev2.stats(np.ones(len(tab2)), np.ones(tab2.n_exec))
    assert M.auroc(tab2.y, tab2.score, tab2.w_bal) > 0.7
    for f in ('lep_x_handoff_landmark', 'lep_x_handoffs_seen_bin'):
        assert st2[f'{f}.auroc_pairs'] == pytest.approx(0.5, abs=1e-12), f


def test_execution_specific_signal_survives_joint_metrics():
    ds = make_ds(seed=1, random_gaps=True)
    tab = primary_table(ds, signal_scores(ds))
    st = W.WithinEvaluator(tab, CFG, 'event', N_MIN).stats(np.ones(len(tab)), np.ones(tab.n_exec))
    for f in W.LEP_FAMILIES:
        assert st[f'{f}.auroc_pairs'] > 0.8, f


def test_n_min_is_respected_and_coverage_reported_when_no_cell_is_eligible():
    ds = make_ds()
    tab = primary_table(ds, signal_scores(ds))
    blk = json.loads(json.dumps(W.within_lep_block(tab, CFG, n_min=50, n_boot=20, seed=1), default=float))
    for f in W.LEP_FAMILIES:
        fb = blk['families'][f]
        assert fb['n_min'] == 50 and fb['coverage']['n_cells_eligible'] == 0
        assert all(not c['eligible'] and 'auroc' not in c for c in fb['cells'])
        assert all(c['n_alarmed_executions'] < 50 or c['n_negative_executions'] < 50 for c in fb['cells'])
        assert np.isnan(fb['exec_balanced']['auroc_pairs'])


# ------------------------------------------------------------------------- oracle, headline, report
def _report(ds, scores, ref=None, oracle=None, n_boot=40):
    return evaluate(ds, scores, threshold=0.5, n_boot=n_boot, seed=7, strata_n_min=N_MIN, landmarks=CFG,
                    reference_scores=ref, reference_name='position_control', lep_oracle=oracle)


def test_lep_oracle_is_half_within_lep_and_never_a_method_row_or_competitor():
    train = make_ds(seed=11)
    rec = W.lep_oracle_rates(W.oracle_pairs(train, 'perturbed', {'alarm', 'neg_complete'}))
    assert rec['train_strata']['LEP_A'] == {'n': 50, 'alarms': 30, 'rate': (30 + 45 / 135) / 51}
    assert 'PRIVILEGED ORACLE DIAGNOSTIC CONTROL' in rec['role'] and rec['privileged_input'] == 'EvalMeta.lep'
    ds = make_ds(seed=12, n_benign=6)
    rep = _report(ds, signal_scores(ds), ref=lep_position_scores(ds), oracle=rec)
    od = rep['primary']['within_lep'][W.ORACLE_KEY]
    assert 'PRIVILEGED ORACLE DIAGNOSTIC CONTROL' in od['role']
    assert od['ci']['pooled.auroc']['estimate'] > 0.6                   # pooled: perturbation identity alone
    for f in W.LEP_FAMILIES:
        r = od['ci'][f'{f}.auroc_pairs']
        assert r['estimate'] == 0.5 and r['ci'] == [0.5, 0.5], f       # exactly 0.5 by construction
    h = rep['headline_summary']
    assert set(h['rows']) == {'method', 'position_control'}             # never a method row
    assert set(h['differences']) == {'method_minus_position_control'}   # never a competitor
    assert h[W.ORACLE_KEY]['values']['within_lep_auroc']['estimate'] == 0.5
    assert any('NOT a method' in line for line in h['table'][:1])
    assert not [k for k in _keys(rep) if 'oracle' in k.lower() and 'minus' in k.lower()]
    assert not [k for k in _keys(rep) if 'minus_oracle' in k or 'minus_lep' in k]


def test_headline_summary_side_by_side_with_shared_draws_and_paired_differences():
    ds = make_ds(seed=2)
    sc, ref = signal_scores(ds), lep_position_scores(ds)
    rep = _report(ds, sc, ref=ref)
    h, p = rep['headline_summary'], rep['primary']
    assert h['scope'] == 'primary' and h['weighting'] == 'exec_balanced'
    assert h['columns'][:3] == ['pooled_auroc', 'pooled_auprc', 'within_lep_auroc']
    assert {'position_matched_auroc', 'joint_lep_x_handoff_landmark_auroc'} <= set(h['columns'])
    for row in h['rows'].values():
        for c in h['columns']:
            assert row[c]['estimate'] is not None and len(row[c]['ci']) == 2
    # identical cluster draws as the scope's event-level block and the sec. 6.2 position sensitivity
    eb = p['event_level']['exec_balanced']
    assert h['rows']['method']['pooled_auroc'] == {'estimate': eb['ci']['auroc']['estimate'], 'ci': eb['ci']['auroc']['ci']}
    assert h['rows']['method']['pooled_auroc']['estimate'] == pytest.approx(eb['ranking']['auroc'], abs=1e-12)
    assert p['within_lep']['ci']['pooled.auprc']['ci'] == eb['ci']['auprc']['ci']
    ps = p['position_sensitivity']
    assert h['rows']['method']['position_matched_auroc']['estimate'] == pytest.approx(
        ps['handoff_landmarks']['stratified']['auroc_pairs'], abs=1e-12)
    assert h['rows']['method']['position_matched_auroc']['ci'] == pytest.approx(ps['ci']['handoff_landmarks.auroc_pairs']['ci'])
    # paired differences method - control
    d = h['differences']['method_minus_position_control']
    for c in h['columns']:
        assert d[c]['difference'] == pytest.approx(h['rows']['method'][c]['estimate'] - h['rows']['position_control'][c]['estimate'])
    assert d['joint_lep_x_handoff_landmark_auroc']['ci'][0] > 0           # signal beyond LEP and position
    assert h['rows']['position_control']['joint_lep_x_event_landmark_auroc']['estimate'] == 0.5
    same = _report(ds, sc, ref=sc)['headline_summary']['differences']['method_minus_position_control']
    assert all(same[c]['difference'] == 0 and same[c]['ci'] == [0, 0] for c in h['columns'])
    # per-LEP AUROC with CIs, coverage, determinism
    assert {'lep.cell[LEP_A].auroc', 'lep.cell[LEP_B].auroc'} <= set(p['within_lep']['ci'])
    assert 'lep.cell[LEP_C].auroc' not in p['within_lep']['ci']
    assert h['coverage']['lep']['n_cells_eligible'] == 2
    assert json.dumps(rep, sort_keys=True) == json.dumps(_report(ds, sc, ref=ref), sort_keys=True)
    # without a reference: method row only, no differences
    solo = _report(ds, sc)['headline_summary']
    assert set(solo['rows']) == {'method'} and 'differences' not in solo


def test_compare_scopes_reports_within_lep_paired_differences():
    ds = make_ds(seed=4)
    a, b = signal_scores(ds), lep_position_scores(ds)
    out = compare_scopes(ds, a, b, thresholds_a={'primary': 0.5, 'operational': 0.5},
                         thresholds_b={'primary': 0.5, 'operational': 0.5}, n_boot=20, seed=1, landmarks=CFG,
                         strata_n_min=N_MIN)
    w = out['primary']['within_lep']
    assert w['lep.auroc_pairs']['difference'] > 0.2 and w['lep_x_handoff_landmark.auroc_pairs']['b'] == 0.5
    off = compare_scopes(ds, a, b, thresholds_a={'primary': 0.5, 'operational': 0.5},
                         thresholds_b={'primary': 0.5, 'operational': 0.5}, n_boot=5, seed=1, landmarks=CFG,
                         within_lep=False)
    assert 'within_lep' not in off['primary']

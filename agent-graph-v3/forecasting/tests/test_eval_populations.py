"""Evaluation populations: primary (perturbed) vs operational scopes, per-scope validation thresholds,
selection population in HPO, training-condition filter, strata minimum-sample rule, prediction coverage,
and the end-to-end train -> evaluate CLIs (synthetic data only)."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import yaml

from forecasting.core.schema import EvalMeta, ForecastDataset, ObservedEvent, ObservedExecution, PredictionInstance
from forecasting.data.builder import build_cache, load_cache, split_datasets
from forecasting.evaluation.predictions import restrict_to_predictions, save_predictions
from forecasting.evaluation.report import _strata, evaluate, scope_thresholds
from forecasting.evaluation.table import build_table
from forecasting.evaluation.thresholds import choose_threshold_fast
from forecasting.labels.synthetic_ledgers import synthetic_ledgers, write_index, write_ledgers
from forecasting.models import base as B
from forecasting.scripts import evaluate as EVS
from forecasting.scripts import make_splits as MS
from forecasting.scripts import train as T
from forecasting.synthetic import synthetic_corpus
from forecasting.training.hpo import restrict_condition, selection_metric


@dataclass(frozen=True)
class MetaW(EvalMeta):            # EvalMeta with the (forthcoming) wiring field
    wiring: Optional[str] = None


def _ex(uid, n):
    return ObservedExecution(uid, tuple(ObservedEvent(idx=i, event_id=str(i), event_type='reasoning', t_rel=float(i),
                                                      role='a') for i in range(n)))


def hand_ds(n=12, seed=0, wiring=False, populations=None):
    """Perturbed alarms / negatives and benign negatives / alarms with random lengths and clusters."""
    rng = np.random.default_rng(seed)
    kinds = populations or (['alarm'] * n + ['neg_complete'] * n + ['benign_neg_complete'] * n + ['benign_alarm'] * (n // 2))
    execs, insts, meta = [], [], {}
    for j, pop in enumerate(kinds):
        uid = f'u{j:03d}'
        y = int(pop in ('alarm', 'benign_alarm'))
        cond = 'benign' if pop.startswith('benign') else 'perturbed'
        L = int(rng.integers(4, 12))
        execs.append(_ex(uid, L + 2))
        kw = dict(wiring=('chain' if j % 2 else 'fan_out')) if wiring else {}
        cls = MetaW if wiring else EvalMeta
        meta[uid] = cls(uid, 't' + uid, 'f' + uid, 'fam' if j % 3 else 'fam2', 'topo', cond,
                        'LEP_A' if cond == 'perturbed' else None, None, 0, cluster=f'c{j % 7}', **kw)
        insts += [PredictionInstance(uid, t, y, t % 3 == 2, pop, events_to_onset=(L - t) if y else None,
                                     checkpoints_to_onset=1 if y else None, seconds_to_onset=1.0 if y else None,
                                     weight=1 / L) for t in range(L)]
    return ForecastDataset(execs, insts, meta, 'hand')


def hashed_scores(ds, salt='s'):
    out = {}
    for u, cs in ds.cutoffs_by_uid().items():
        h = int(hashlib.sha256((u + salt).encode()).hexdigest()[:8], 16) % 1000 / 1000
        out[u] = np.clip(h + 0.02 * np.arange(len(cs)), 0, 1)
    return out


# ------------------------------------------------------------------------- scopes and thresholds
def test_scope_thresholds_use_matching_validation_population():
    val = hand_ds(seed=1)
    sc = hashed_scores(val)
    thr = scope_thresholds(val, sc, 'm2')
    tab = build_table(val, sc)
    pert = tab.subset((tab.meta_values('condition') == 'perturbed') & np.isin(tab.population, ['alarm', 'neg_complete']))
    assert thr['primary']['threshold'] == choose_threshold_fast(pert.y, pert.score, pert.uid.tolist())
    assert thr['operational']['threshold'] == choose_threshold_fast(tab.y, tab.score, tab.uid.tolist())
    assert thr['primary']['n_executions'] == 24 and thr['operational']['n_executions'] == 42
    assert thr['primary']['condition'] == 'perturbed' and thr['operational']['condition'] == 'all'
    rep = evaluate(val, sc, thresholds=thr, n_boot=20, seed=1, strata_n_min=3)
    assert rep['thresholds'] == {k: v['threshold'] for k, v in thr.items()}
    assert rep['primary']['threshold'] == thr['primary']['threshold']
    assert rep['primary']['event_level']['n_executions'] == 24 and rep['operational']['event_level']['n_executions'] == 42
    with pytest.raises(ValueError):
        evaluate(val, sc, thresholds={'primary': 0.5}, n_boot=5)


def test_incomplete_evidence_sensitivities_for_both_scopes():
    pops = (['alarm'] * 8 + ['neg_complete'] * 8 + ['neg_incomplete_robust'] * 5 + ['neg_incomplete_decision_relevant'] * 4
            + ['benign_neg_complete'] * 6 + ['benign_neg_incomplete_robust'] * 3 + ['benign_alarm'] * 3)
    ds = hand_ds(populations=pops, seed=3)
    rep = evaluate(ds, hashed_scores(ds), threshold=0.5, n_boot=10, seed=1, strata_n_min=2)
    p, o = rep['primary'], rep['operational']
    assert p['event_level']['n_executions'] == 16 and o['event_level']['n_executions'] == 25
    rp, ro = p['incomplete_evidence_sensitivity'], o['incomplete_evidence_sensitivity']
    assert rp['robust_incomplete']['n_incomplete_negative_executions'] == 5
    assert ro['robust_incomplete']['n_incomplete_negative_executions'] == 8
    assert rp['robust_incomplete']['event_level']['n_executions'] == 21 and 'ci' in rp['robust_incomplete']['event_level']['prefix']
    assert rp['decision_relevant']['event_level']['n_executions'] == 20
    assert ro['decision_relevant']['n_incomplete_negative_executions'] == 4
    assert set(p['by_negative_population']) == {'neg_complete', 'neg_incomplete_robust', 'neg_incomplete_decision_relevant'}


def test_strata_min_sample_rule_ci_and_wiring():
    ds = hand_ds(n=30, seed=2, wiring=True)
    tab = build_table(ds, hashed_scores(ds))
    st = _strata(tab, 0.5, ('task_family', 'wiring', 'campaign'), n_min=12, n_boot=30, seed=1)
    assert st['campaign'] == {'available': False, 'reason': 'no EvalMeta value for this field'}
    for v, r in st['wiring']['values'].items():
        assert r['reported'] == (r['n_alarmed_executions'] >= 12 and r['n_negative_executions'] >= 12)
        if r['reported']:
            assert set(r['ci']) >= {'exec_balanced.auroc', 'execution.early_warning_recall'}
            lo, hi = r['ci']['exec_balanced.auroc']['ci']
            assert lo <= r['exec_balanced']['auroc'] <= hi
        else:
            assert 'exec_balanced' not in r and 'ci' not in r
    fam = st['task_family']['values']
    assert not fam['fam2']['reported'] or fam['fam2']['n_alarmed_executions'] >= 12
    plain = build_table(hand_ds(n=6), hashed_scores(hand_ds(n=6)))
    assert _strata(plain, 0.5, ('wiring',), 1, 5, 1)['wiring']['available'] is False   # EvalMeta without wiring


def test_prediction_coverage():
    pops = ['alarm'] * 3 + ['neg_complete'] * 3 + ['neg_incomplete_robust'] * 2
    ds = hand_ds(populations=pops)
    full = {(i.uid, i.cutoff): 0.5 for i in ds.instances}
    sub, rec = restrict_to_predictions(ds, [full], {'alarm', 'neg_complete'})
    assert sub is ds and rec['n_executions_without_predictions'] == 0
    no_inc = {k: v for k, v in full.items() if k[0] not in ('u006', 'u007')}
    sub, rec = restrict_to_predictions(ds, [full, no_inc], {'alarm', 'neg_complete'})
    assert len(sub.by_uid) == 6 and rec['without_predictions_by_population'] == {'neg_incomplete_robust': 2}
    with pytest.raises(ValueError):
        restrict_to_predictions(ds, [{k: v for k, v in full.items() if k[0] != 'u000'}], {'alarm', 'neg_complete'})
    with pytest.raises(ValueError):
        restrict_to_predictions(ds, [{k: v for k, v in full.items() if k != ('u000', 0)}], ())


# ------------------------------------------------------------------------- selection population in HPO
class _Stub(B.Forecaster):
    name = 'selection_stub_for_tests'
    seen_val = []

    def fit(self, train, val):
        _Stub.seen_val.append(sorted(val.by_uid))
        assert not val.meta and not train.meta                # models never see EvalMeta
        return {}

    def score_execution(self, ex, cutoffs):
        h = int(hashlib.sha256((str(len(ex.events)) + str(self.config.get('a'))).encode()).hexdigest()[:8], 16)
        return np.full(len(cutoffs), (h % 997) / 997) + 0.01 * np.asarray(cutoffs)

    def _save_state(self, path):
        pass

    def _load_state(self, path):
        pass


def test_restrict_condition():
    ds = hand_ds()
    sub, eff = restrict_condition(ds, 'perturbed')
    assert eff == 'perturbed' and {ds.meta[u].condition for u in sub.by_uid} == {'perturbed'}
    w = {}
    for i in sub.instances:
        w[i.uid] = w.get(i.uid, 0) + i.weight
    assert all(abs(v - 1) < 1e-12 for v in w.values())
    assert restrict_condition(ds, 'all')[0] is ds
    assert restrict_condition(ds.model_view(), 'perturbed')[1] == 'all'       # no EvalMeta: unrestricted, recorded
    with pytest.raises(ValueError):
        restrict_condition(ds, 'benign_only')


def test_selection_ignores_benign_validation_instances(tmp_path):
    train, val = hand_ds(seed=4), hand_ds(seed=5)
    pert = restrict_condition(val, 'perturbed')[0]
    m = _Stub({'a': 1})

    def metric(d):
        ys, ss, us = [], [], []
        for u, cs in d.cutoffs_by_uid().items():
            lab = {i.cutoff: i.y for i in d.instances if i.uid == u}
            ys += [lab[c] for c in cs]
            ss += list(m.score_execution(d.by_uid[u], cs))
            us += [u] * len(cs)
        return selection_metric(ys, ss, us)
    _Stub.seen_val.clear()
    r = T.fit_one(_Stub, {'a': 1}, tmp_path / 'p', train, val, None, False, 'perturbed', 'selection')
    assert r['val_selection_metric'] == metric(pert) != metric(val)
    assert r['selection_population_effective'] == 'perturbed' and r['n_val_selection_executions'] == 24
    assert _Stub.seen_val[-1] == sorted(pert.by_uid)                     # early stopping data: perturbed only
    r2 = T.fit_one(_Stub, {'a': 1}, tmp_path / 'a', train, val, None, False, 'all', 'selection')
    assert r2['val_selection_metric'] == metric(val) and _Stub.seen_val[-1] == sorted(val.by_uid)
    T.fit_one(_Stub, {'a': 1}, tmp_path / 'pa', train, val, None, False, 'perturbed', 'all')
    assert _Stub.seen_val[-1] == sorted(val.by_uid)                      # fit sees all, selection perturbed


def test_selection_population_same_budget_and_consistency(tmp_path):
    B.REGISTRY[_Stub.name] = _Stub
    try:
        cfg = tmp_path / 'stub.yaml'
        cfg.write_text(yaml.safe_dump({'method': _Stub.name, 'model': {},
                                       'hpo': {'n_trials': 4, 'seed': 3, 'space': {'default': {'a': 0}, 'a': [1, 2, 3, 4, 5]}}}))
        train, val, test = hand_ds(seed=6), hand_ds(seed=7), hand_ds(seed=8)
        runs = {}
        for pop in ('perturbed', 'all'):
            runs[pop] = T.run_trials(cfg, train, val, tmp_path / pop, selection_population=pop)
        assert len(runs['perturbed']) == len(runs['all']) == 4               # identical budget
        assert [r['config'] for r in runs['perturbed']] == [r['config'] for r in runs['all']]
        man = T.select(cfg, train, val, test, tmp_path / 'perturbed', extra_manifest={'train_condition': 'all'})
        assert man['selection']['selection_population_effective'] == 'perturbed'
        best = max(range(4), key=lambda k: (runs['perturbed'][k]['val_selection_metric'], -k))
        assert man['selected_trial'] == best
        from forecasting.evaluation.predictions import load_predictions
        vp, vmeta = load_predictions(tmp_path / 'perturbed' / 'selected' / 'val_pred.npz')
        assert len(vp) == len(val.instances)                                 # predictions for ALL val executions
        assert vmeta['selection_population'] == 'perturbed' and vmeta['train_condition'] == 'all'
        with pytest.raises(SystemExit):                                     # trials selected on another population
            T.select(cfg, train, val, test, tmp_path / 'all', selection_population='perturbed')
    finally:
        B.REGISTRY.pop(_Stub.name, None)


# ------------------------------------------------------------------------- synthetic end to end
@pytest.fixture(scope='module')
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp('evpop')
    corpus = synthetic_corpus(n_fixtures_per_family=3, seed=11, n_benign=3)    # val and test hold both conditions
    led = synthetic_ledgers(corpus, seed=2)
    idx = write_index(corpus, d / 'traces', d / 'index.jsonl')
    paths = write_ledgers(led, d / 'ledgers')
    cfg = {'corpus': {'name': 'synthetic', 'index': idx, 'duplicate_trace_ids': 'last_wins'},
           'labels': {'m2': {'calls_ledger': paths['calls_ledger'], 'witness_ledger': paths['witness_ledger'],
                             'benign_export': paths['benign_export'], 'freeze_record': None},
                      'm3': {'per_execution': paths['m3_per_execution']}},
           'policy': {'benign_policy': 'union_over_templates', 'population': 'primary', 'level': 'event'},
           'uid_salt': 'test-salt', 'cache': {'dir': str(d / 'cache'), 'shard_size': 100},
           'splits': {'out_dir': str(d / 'splits'), 'grouping': 'cluster_ticker', 'fractions': [0.5, 0.25, 0.25],
                      'salt': 's', 'seeds': [0], 'settings': [{'setting': 'in_distribution'}]},
           'evaluation': {'n_boot': 20, 'seed': 1, 'bootstrap_unit': 'cluster', 'strata_min_executions': 2,
                          'landmarks': {'handoff_k': 4, 'min_executions': 2},
                          # synthetic traces carry no m2r evidence onsets: the endpoint's alarm rows use the default
                          # boundary here (the evidence_free boundary itself is tested in test_endpoint.py)
                          'endpoint': {'boundary': 'checkpoint_issue', 'k_max': 4}}}
    (d / 'cfg.yaml').write_text(yaml.safe_dump(cfg))
    build_cache(cfg, log=lambda *a: None)
    MS.generate(cfg, cfg['splits']['out_dir'])
    return {'dir': d, 'cfg': cfg, 'cfgp': str(d / 'cfg.yaml'),
            'man': str(Path(cfg['splits']['out_dir']) / 'in_distribution__seed0.json')}


def test_split_datasets_train_condition(env):
    recs = load_cache(env['cfg']['cache']['dir'])
    man = json.loads(Path(env['man']).read_text())
    a = split_datasets(recs, man, 'm2')
    p = split_datasets(recs, man, 'm2', train_condition='perturbed')
    conds = lambda d: {m.condition for m in d.meta.values()}
    assert conds(a['train'][0]) == {'benign', 'perturbed'} and conds(p['train'][0]) == {'perturbed'}
    assert len(p['val'][0].instances) == len(a['val'][0].instances)            # val / test never filtered
    assert len(p['test'][0].instances) == len(a['test'][0].instances)
    with pytest.raises(ValueError):
        split_datasets(recs, man, 'm2', train_condition='benign')


def test_train_and_evaluate_cli_end_to_end(env, tmp_path):
    rd = tmp_path / 'pc'
    rc = T.main(['--config', str(T.PKG / 'configs' / 'position_control.yaml'), '--run-dir', str(rd),
                 '--split-manifest', env['man'], '--data-config', env['cfgp'], '--train-condition', 'perturbed'])
    assert rc == 0
    tm = json.loads((rd / 'selected' / 'manifest.json').read_text())
    assert tm['selection_population'] == 'perturbed' and tm['train_condition'] == 'perturbed'
    assert tm['fit_val_population'] == 'selection' and tm['test_prediction_population'] == 'all_determinate'
    assert set(tm['dataset_census']) == {'train', 'val', 'test'}
    # a second method (random scores) on the same instances: comparison and reference roles
    recs = load_cache(env['cfg']['cache']['dir'])
    ds = split_datasets(recs, json.loads(Path(env['man']).read_text()), 'm2', eval_population='all_determinate',
                        benign_policy='union_over_templates')
    rng = np.random.default_rng(0)
    for s in ('val', 'test'):
        cut = ds[s][0].cutoffs_by_uid()
        save_predictions(tmp_path / f'rnd_{s}.npz', {u: rng.random(len(c)) for u, c in sorted(cut.items())}, cut,
                         {'method': 'random'})
    args = ['--config', env['cfgp'], '--split-manifest', env['man'], '--val-pred', str(rd / 'selected' / 'val_pred.npz'),
            '--test-pred', str(rd / 'selected' / 'test_pred.npz'), '--runtime', str(rd / 'selected' / 'runtime.json'),
            '--compare-val-pred', str(tmp_path / 'rnd_val.npz'), '--compare-test-pred', str(tmp_path / 'rnd_test.npz'),
            '--reference-val-pred', str(tmp_path / 'rnd_val.npz'), '--reference-test-pred', str(tmp_path / 'rnd_test.npz'),
            '--reference-name', 'random_reference', '--landmark-k', '3', '--event-landmarks', '2,4,8',
            '--position-bins', '0,2,4,8,16', '--handoff-bins', '0,1,2,4']
    o1, o2 = tmp_path / 'r1.json', tmp_path / 'r2.json'
    EVS.main(args + ['--out', str(o1)])
    EVS.main(args + ['--out', str(o2)])
    assert o1.read_bytes() == o2.read_bytes()                                      # deterministic output
    rep = json.loads(o1.read_text())
    assert rep['headline'] == 'primary' and rep['test_population'] == 'all_determinate'
    assert rep['protocol'] == {'selection_population': 'perturbed', 'fit_val_population': 'selection',
                               'train_condition': 'perturbed'}
    assert rep['prediction_coverage']['n_executions_without_predictions'] == 0
    assert rep['primary']['incomplete_evidence_sensitivity']['robust_incomplete']['available']
    assert rep['threshold_records']['primary']['condition'] == 'perturbed'
    assert rep['threshold_records']['primary']['n_executions'] < rep['threshold_records']['operational']['n_executions']
    assert rep['landmark_config']['handoff_k'] == 3 and rep['landmark_config']['event_positions'] == [2, 4, 8]
    for sc in ('primary', 'operational'):
        blk = rep[sc]
        assert set(blk) >= {'event_level', 'handoff_level', 'incomplete_evidence_sensitivity', 'strata',
                            'position_sensitivity', 'by_negative_population'}
        assert [r['landmark'] for r in blk['position_sensitivity']['handoff_landmarks']['per_landmark']] <= [1, 2, 3]
        assert blk['position_sensitivity']['position_stratified']['event_index']['edges'] == [0, 2, 4, 8, 16]
    test_pert = {u for u, m in ds['test'][0].meta.items() if m.condition == 'perturbed'}
    prim_pops = {i.uid for i in ds['test'][0].instances if i.uid in test_pert and i.population in ('alarm', 'neg_complete')}
    assert rep['primary']['event_level']['n_executions'] == len(prim_pops)
    assert 'lep' in rep['primary']['strata'] and 'condition' in rep['operational']['strata']
    pc = rep['paired_comparison']['method_minus_comparison']
    assert set(pc['primary']) == {'event_level', 'handoff_level', 'position_sensitivity', 'within_lep'}
    ref = rep['reference']
    assert ref['name'] == 'random_reference' and 'position_sensitivity' in ref['primary']
    assert ref['method_minus_reference']['primary']['event_level']['prefix']['auroc'] == \
        pc['primary']['event_level']['prefix']['auroc']
    # D3: which validation population set what
    vpop = rep['validation_populations']
    assert vpop['hpo_selection'] == 'perturbed' and vpop['early_stopping_and_platt_calibration'] == 'perturbed'
    assert vpop['thresholds']['primary']['condition'] == 'perturbed' and vpop['thresholds']['operational']['condition'] == 'all'
    assert set(vpop['thresholds']['operational']['by_condition']) == {'benign', 'perturbed'}
    assert rep['primary']['threshold_record']['condition'] == 'perturbed'
    # within-LEP / joint block, headline summary and the LEP oracle diagnostic (training labels only)
    from forecasting.evaluation import within as W
    h = rep['headline_summary']
    assert set(h['rows']) == {'position_control', 'random_reference'}          # method (from meta) + control
    assert set(h['differences']) == {'position_control_minus_random_reference'}
    assert rep['lep_oracle_availability']['evaluated'] and W.ORACLE_KEY in h
    wl = rep['primary']['within_lep']
    assert set(wl['families']) == set(W.ALL_FAMILIES) and W.ORACLE_KEY in wl
    assert rep['reference']['method_minus_reference']['primary']['within_lep'].startswith('see primary.within_lep')
    o3 = tmp_path / 'r3.json'
    EVS.main(args + ['--out', str(o3), '--no-lep-oracle', '--within-families', 'lep_x_handoff_landmark'])
    r3 = json.loads(o3.read_text())
    assert W.ORACLE_KEY not in r3['headline_summary'] and not r3['lep_oracle_availability']['evaluated']
    assert set(r3['primary']['within_lep']['families']) == {'lep', 'lep_x_handoff_landmark', 'handoff_landmark'}


def test_m3_has_primary_scope_only():
    pops = ['m3_degraded'] * 8 + ['m3_not_degraded'] * 8
    ds = hand_ds(populations=pops, seed=9)
    sc = hashed_scores(ds)
    thr = scope_thresholds(ds, sc, 'm3')
    assert set(thr) == {'primary'} and thr['primary']['population_set'] == 'm3'
    rep = evaluate(ds, sc, thresholds=thr, task='m3', n_boot=10, seed=1, strata_n_min=2)
    assert rep['operational']['available'] is False and rep['primary']['event_level']['n_executions'] == 16
    assert 'incomplete_evidence_sensitivity' not in rep['primary'] and 'position_sensitivity' in rep['primary']


def test_within_stratum_auroc_removes_between_stratum_signal():
    """A score that only identifies the stratum (e.g. the LEP) has high pooled AUROC but within-stratum
    AUROC 0.5; a score that ranks within strata keeps its skill."""
    import numpy as np
    from forecasting.evaluation import metrics as Mx
    from forecasting.evaluation.report import _within_stratum

    class _Tab:  # the attributes _within_stratum reads from an InstanceTable
        def __init__(self, y, score):
            self.y, self.score = y, score
            self.inst_ex = np.arange(len(y))
            self.w_bal = np.ones(len(y))

        def __len__(self):
            return len(self.y)

    rng = np.random.default_rng(0)
    n = 400
    lep = np.asarray(['A'] * (n // 2) + ['B'] * (n // 2), dtype=object)
    y = np.concatenate([rng.random(n // 2) < 0.6, rng.random(n // 2) < 0.1]).astype(float)
    lep_only = np.where(lep == 'A', 0.9, 0.1)
    within = y * 0.5 + rng.random(n) * 0.4 + np.where(lep == 'A', 0.3, 0.0)
    assert Mx.auroc(y, lep_only, np.ones(n)) > 0.7                       # pooled: the shortcut looks skilful
    r = _within_stratum(_Tab(y, lep_only), lep, n_min=5, n_boot=0, seed=0, with_ci=False)
    assert abs(r['exec_balanced']['auroc_pairs'] - 0.5) < 1e-9 and r['exec_balanced']['auroc_equal'] == 0.5
    r = _within_stratum(_Tab(y, within), lep, n_min=5, n_boot=0, seed=0, with_ci=False)
    assert r['exec_balanced']['auroc_pairs'] > 0.9


# ------------------------------------------------------------------------- D3: validation populations
def test_operational_threshold_is_chosen_separately_on_the_combined_validation_population():
    """Primary threshold: perturbed validation executions; operational threshold: benign + perturbed validation
    executions; both alarms vs complete-evidence negatives.  Benign validation scores move only the
    operational threshold; incomplete-evidence negatives move neither."""
    pops = (['alarm'] * 12 + ['neg_complete'] * 12 + ['neg_incomplete_robust'] * 6 + ['benign_neg_complete'] * 12
            + ['benign_alarm'] * 6)
    val = hand_ds(populations=pops, seed=21)
    pop_of = {i.uid: i.population for i in val.instances}
    sc = {u: 0.8 * v for u, v in hashed_scores(val).items()}              # every score < 0.82
    lift = lambda which: {u: (np.full(len(v), 0.999) if pop_of[u] == which else v) for u, v in sc.items()}
    for rule, tgt in (('max_f1', None), ('alert_rate', 0.1)):
        thr = scope_thresholds(val, sc, 'm2', rule, tgt)
        tab = build_table(val, sc)
        prim = tab.subset((tab.meta_values('condition') == 'perturbed') & np.isin(tab.population, ['alarm', 'neg_complete']))
        comb = tab.subset(np.isin(tab.population, ['alarm', 'neg_complete', 'benign_alarm', 'benign_neg_complete']))
        assert thr['primary']['threshold'] == choose_threshold_fast(prim.y, prim.score, prim.uid.tolist(), rule, tgt)
        assert thr['operational']['threshold'] == choose_threshold_fast(comb.y, comb.score, comb.uid.tolist(), rule, tgt)
        ben = scope_thresholds(val, lift('benign_neg_complete'), 'm2', rule, tgt)
        assert ben['primary']['threshold'] == thr['primary']['threshold']
        inc = scope_thresholds(val, lift('neg_incomplete_robust'), 'm2', rule, tgt)
        assert {k: v['threshold'] for k, v in inc.items()} == {k: v['threshold'] for k, v in thr.items()}
    assert ben['operational']['threshold'] > 0.999 > thr['operational']['threshold']   # alert-rate rule
    assert thr['primary']['populations'] == ['alarm', 'neg_complete'] and set(thr['primary']['by_condition']) == {'perturbed'}
    assert thr['operational']['populations'] == ['alarm', 'benign_alarm', 'benign_neg_complete', 'neg_complete']
    assert thr['operational']['by_condition'] == {'benign': {'n_executions': 18, 'n_alarmed_executions': 6},
                                                  'perturbed': {'n_executions': 24, 'n_alarmed_executions': 12}}
    rep = evaluate(val, sc, thresholds=thr, n_boot=5, seed=1, strata_n_min=3)
    assert rep['primary']['threshold_record']['condition'] == 'perturbed'
    assert rep['operational']['threshold_record']['condition'] == 'all'
    assert rep['threshold_populations']['operational'].startswith("validation executions with condition 'all'")
    assert evaluate(val, sc, threshold=0.5, n_boot=5, seed=1)['primary']['threshold_record']['validation_population'] \
        == 'not recorded'


def _corpus_ds(traces, seed):
    """Observed synthetic executions with EvalMeta, perturbed and benign, random labels."""
    import random
    from forecasting.core.observe import eval_meta, observe_trace
    rng = random.Random(seed)
    exs, insts, meta = [], [], {}
    for k, tr in enumerate(traces):
        uid = f's{seed}_{k:04d}'
        ex, m = observe_trace(tr, uid), eval_meta(tr, uid)
        pert = m.condition == 'perturbed'
        y = int(rng.random() < (0.6 if pert else 0.25))
        pop = ('alarm' if y else 'neg_complete') if pert else ('benign_alarm' if y else 'benign_neg_complete')
        ts = list(range(0, len(ex.events) - 1))
        exs.append(ex)
        meta[uid] = m
        insts += [PredictionInstance(uid, t, y, False, pop, weight=1 / len(ts)) for t in ts]
    return ForecastDataset(exs, insts, meta, f'corpus{seed}')


def test_selection_early_stopping_and_platt_default_to_perturbed_validation(tmp_path):
    """D3 (iii): HPO selection, early stopping and Platt scaling use perturbed-only validation by default."""
    import inspect
    from forecasting.models.structural import StructuralReachabilityForecaster as S
    from forecasting.training import hpo
    assert hpo.DEFAULT_SELECTION_POPULATION == 'perturbed' and hpo.DEFAULT_FIT_VAL == 'selection'
    for fn in (T.fit_one, T.run_trials, T.select, T.selection_views):
        ps = inspect.signature(fn).parameters
        assert ps['selection_population'].default == 'perturbed' and ps['fit_val'].default == 'selection', fn
    ev = (yaml.safe_load((T.PKG / 'configs' / 'data.yaml').read_text()) or {}).get('evaluation') or {}
    assert ev.get('selection_population', 'perturbed') == 'perturbed'
    assert ev.get('fit_val_population', 'selection') == 'selection'
    c = synthetic_corpus(n_fixtures_per_family=1, seed=31, n_benign=3, topologies=('branch_and_verify', 'review_loop'))
    train, val = _corpus_ds(c[0::2], 1), _corpus_ds(c[1::2], 2)
    assert {m.condition for m in val.meta.values()} == {'benign', 'perturbed'}
    _, flat, _ = T.load_method_config(T.PKG / 'configs' / 'structural.yaml')
    cfg = {k: v for k, v in flat.items() if k != 'hpo'}
    r = T.fit_one(S, cfg, tmp_path / 'trial', train, val, None, False)    # every protocol argument at its default
    pert = restrict_condition(val, 'perturbed')[0]
    want = S(cfg, None).fit(train.model_view(), pert.model_view())['platt']
    other = S(cfg, None).fit(train.model_view(), val.model_view())['platt']
    got = r['fit_report']['platt']
    assert got['fitted'] and got['a'] == pytest.approx(want['a'], abs=1e-12) and got['b'] == pytest.approx(want['b'], abs=1e-12)
    assert abs(other['a'] - want['a']) + abs(other['b'] - want['b']) > 1e-6  # benign validation would change it
    assert r['selection_population_effective'] == 'perturbed' and r['n_val_selection_executions'] == len(pert.by_uid)

"""Unified training CLI core (scripts/train.py): trial-level resumable HPO, selection on validation,
predictions, ablations at the selected trial, interruption -> resumable."""
import json

import numpy as np
import pytest
import yaml

from forecasting.core.content import HashingContentEncoder
from forecasting.evaluation.predictions import load_predictions
from forecasting.scripts import train as T
from forecasting.synthetic import synthetic_corpus
from forecasting.tests.test_neural_trainer import make_ds


@pytest.fixture(scope='module')
def data():
    c = synthetic_corpus(n_fixtures_per_family=1, seed=31, topologies=('branch_and_verify',))
    return make_ds(c[0::3]), make_ds(c[1::3], seed=1), make_ds(c[2::3], seed=2)


def _small_prophunter(tmp_path):
    y = yaml.safe_load((T.PKG / 'configs' / 'prophunter.yaml').read_text())
    y['model'].update({'hidden_dim': 16, 'n_neighbors': 4, 'cat_dim': 4, 'content_proj_dim': 8, 'rel_dim': 4,
                       'context_dim': 4})
    y['trainer'].update({'epochs': 1, 'device': 'cpu'})
    y['hpo']['max_epochs'] = 1
    y['hpo']['space'] = {'default': {'lr': 0.001}, 'lr': {'log_uniform': [1e-4, 1e-2]}}
    p = tmp_path / 'prophunter.yaml'
    p.write_text(yaml.safe_dump(y))
    (tmp_path / 'prophunter_ablations').mkdir(exist_ok=True)
    (tmp_path / 'prophunter_ablations' / 'no_content.yaml').write_text(yaml.safe_dump(
        {'method': 'prophunter', 'base': '../prophunter.yaml', 'ablation': 'no_content',
         'overrides': {'content_mode': 'zero'}}))
    return p


def test_position_control_single_trial(data, tmp_path):
    tr, va, te = data
    cfg = T.PKG / 'configs' / 'position_control.yaml'
    T.run_trials(cfg, tr, va, tmp_path / 'pc')
    man = T.select(cfg, tr, va, te, tmp_path / 'pc', refit_seeds=[1, 2])
    assert man['n_trials_planned'] == 1 and man['selected_trial'] == 0
    assert set(man['refit_seeds']) == {1, 2}
    assert (tmp_path / 'pc' / 'seeds' / 'seed2' / 'test_pred.npz').exists()
    s, meta = load_predictions(tmp_path / 'pc' / 'selected' / 'test_pred.npz')
    assert len(s) == len(te.instances)


def test_neural_hpo_interrupt_resume_select_ablation(data, tmp_path):
    tr, va, te = data
    cfg = _small_prophunter(tmp_path)
    enc = HashingContentEncoder(16)
    rd = tmp_path / 'ph'
    T.run_trials(cfg, tr, va, rd, enc, n_trials=3, only=0)            # array-task mode
    assert (rd / 'trials' / '000' / 'result.json').exists()
    T._Stop.requested = True                                         # time guard before trial 1
    try:
        with pytest.raises(T.Interrupted):
            T.run_trials(cfg, tr, va, rd, enc, n_trials=3, resume=True)
    finally:
        T._Stop.requested = False
    with pytest.raises(SystemExit):
        T.select(cfg, tr, va, te, rd, enc)                            # trials missing
    T.run_trials(cfg, tr, va, rd, enc, n_trials=3, resume=True)       # finishes 1 and 2, reuses 0
    man = T.select(cfg, tr, va, te, rd, enc, ablations=['all'])
    assert man['n_trials_finished'] == 3 and 'no_content' in man['ablations']
    res = [json.loads((rd / 'trials' / f'{k:03d}' / 'result.json').read_text()) for k in range(3)]
    best = int(np.argmax([r['val_selection_metric'] for r in res]))
    assert man['selected_trial'] == best
    assert man['content_encoder_id'] == enc.encoder_id
    assert (rd / 'ablations' / 'no_content' / 'test_pred.npz').exists()
    assert len(load_predictions(rd / 'selected' / 'val_pred.npz')[0]) == len(va.instances)


def test_trial_configs_identical_budget_within_each_class():
    """Requirement 6 (2026-12-03): equal budget within each method class -- every neural method
    NEURAL_N_TRIALS (8), every classical CPU method CLASSICAL_N_TRIALS (20); read from the configs."""
    from forecasting.training.hpo import CLASSICAL_N_TRIALS, NEURAL_N_TRIALS
    T.import_all_methods()
    n = {}
    for m in ('xgboost', 'telemetry_xgb', 'independent_cascade', 'rgcn', 'dygformer', 'prophunter'):
        method, flat, _ = T.load_method_config(T.PKG / 'configs' / f'{m}.yaml')
        neural = T.is_neural(T.B.REGISTRY[method])
        n[m] = (neural, len(T.trial_configs(flat, None, neural)))
    assert {v for v in n.values() if v[0]} == {(True, NEURAL_N_TRIALS)}, n
    assert {v for v in n.values() if not v[0]} == {(False, CLASSICAL_N_TRIALS)}, n


def test_ablation_registry_collects_files():
    _, _, abl = T.load_method_config(T.PKG / 'configs' / 'prophunter.yaml')
    for a in ('no_memory', 'no_temporal_neighbourhood', 'no_relation_types', 'no_content', 'no_telemetry',
              'no_dependency_edges'):
        assert a in abl


def test_content_aware_configs_require_a_content_config():
    """A content-aware neural run without --content-config must not silently train content-free."""
    from pathlib import Path as _P
    from forecasting.scripts.train import _requires_content
    cfgs = _P(__file__).resolve().parents[1] / 'configs'
    for m in ('rgcn', 'dygformer', 'prophunter'):
        assert _requires_content(str(cfgs / f'{m}.yaml'))
    for m in ('structural', 'telemetry_xgb', 'xgboost', 'independent_cascade', 'position_control'):
        assert not _requires_content(str(cfgs / f'{m}.yaml'))


@pytest.mark.parametrize('cfg_name,n', [('xgboost', 20), ('prophunter', 8)])
def test_trial_index_beyond_the_configured_plan_is_refused(tmp_path, cfg_name, n):
    """A Slurm array task past hpo.n_trials must fail visibly, not finish as an empty successful task."""
    cfg = T.PKG / 'configs' / f'{cfg_name}.yaml'
    with pytest.raises(SystemExit, match='outside the plan'):
        T.run_trials(cfg, None, None, tmp_path / cfg_name, only=n)
    assert not (tmp_path / cfg_name / 'trials').exists()


def test_run_directory_is_bound_to_its_split_manifest_cache_and_policy(tmp_path):
    """A run directory trained on one split manifest / cache / label policy refuses any other (audit
    2026-12-13, splits F1: --resume / --select would otherwise reuse trials fitted on another split)."""
    extra = {'split_manifest_sha256': 'a' * 64, 'cache_manifest': {'n': 1}, 'task': 'm2',
             'label_policy': {'onset_boundary': 'checkpoint_issue'}, 'train_condition': 'all',
             'selection_population': 'perturbed', 'fit_val_population': 'selection', 'eval_population': 'all_determinate'}
    T.check_binding(tmp_path / 'run', T.data_binding(extra))
    T.check_binding(tmp_path / 'run', T.data_binding(extra))              # same binding: fine (resume)
    for k, v in (('split_manifest_sha256', 'b' * 64), ('cache_manifest', {'n': 2}),
                 ('label_policy', {'onset_boundary': 'stage_start'}), ('task', 'm3')):
        with pytest.raises(SystemExit, match=k.split('_')[0]):
            T.check_binding(tmp_path / 'run', T.data_binding(dict(extra, **{k: v})))


def test_evaluation_refuses_predictions_of_another_setting():
    """Predictions carry their task / manifest / label policy; evaluation refuses a mismatch (audit
    2026-12-13, fairness F10); the benign policy may differ (evaluation-time relabelling)."""
    from forecasting.scripts.evaluate import check_prediction_provenance, row_name
    pol = {'onset_boundary': 'checkpoint_issue', 'instance_end': 'final_issue', 'onset_missing': 'exclude',
           'level': 'event', 'population': 'primary', 'benign_selection_seed': 3}
    meta = {'task': 'm2', 'split_manifest_sha256': 'a' * 64, 'label_policy': dict(pol, benign_selection_seed=0)}
    assert check_prediction_provenance({'val': meta, 'test': {}}, 'm2', pol, 'a' * 64) == {
        'val': 'verified', 'test': 'unverified (no provenance in the predictions)'}
    with pytest.raises(SystemExit, match='onset_boundary'):
        check_prediction_provenance({'test': meta}, 'm2', dict(pol, onset_boundary='stage_start'), 'a' * 64)
    with pytest.raises(SystemExit, match='manifest'):
        check_prediction_provenance({'test': meta}, 'm2', pol, 'b' * 64)
    with pytest.raises(SystemExit, match='task'):
        check_prediction_provenance({'test': meta}, 'm3', pol, 'a' * 64)
    assert row_name({'method': 'xgboost', 'config_name': 'xgboost_content', 'ablation': 'no_x'}) == 'xgboost_content/no_x'
    assert row_name({'method': 'xgboost', 'config_name': 'xgboost', 'seed': 2}) == 'xgboost/seed2'


def test_split_local_labels_only_with_their_manifest(tmp_path):
    """Split-local calibrated labels refuse any split manifest but their own (audit 2026-12-13, splits F2)."""
    import hashlib
    lab = tmp_path / 'labels'
    lab.mkdir()
    (lab / 'calls_ledger.jsonl.gz').write_bytes(b'')
    m0, m1 = tmp_path / 'seed0.json', tmp_path / 'seed1.json'
    m0.write_text('{"seed": 0}')
    m1.write_text('{"seed": 1}')
    (lab / 'manifest.json').write_text(json.dumps({
        'kind': 'agentprop-split-local-m2-calibration (SENSITIVITY, not authoritative)',
        'split_manifest': str(m0), 'split_manifest_sha256': hashlib.sha256(m0.read_bytes()).hexdigest()}))
    cm = {'inputs': {'labels.m2.calls_ledger': {'path': str(lab / 'calls_ledger.jsonl.gz')}}}
    T.check_split_local_labels(cm, str(m0))
    with pytest.raises(SystemExit, match='split-local'):
        T.check_split_local_labels(cm, str(m1))
    T.check_split_local_labels({'inputs': {}}, str(m1))                     # frozen labels: no check


def test_from_selected_runs_exactly_the_selected_configuration(tmp_path):
    """D15: refit sensitivities run at the configuration selected in the primary run, never re-tuned."""
    import json
    from forecasting.scripts import train as T
    b = tmp_path / 'prophunter'
    (b / 'selected').mkdir(parents=True)
    plan = {'method': 'prophunter', 'n_trials': 3, 'configs': [{'lr': 1e-3, 'hpo_trial': 0}, {'lr': 2e-3, 'hpo_trial': 1},
                                                                {'lr': 5e-4, 'hpo_trial': 2, 'run_dir': 'x'}]}
    (b / 'trials_plan.json').write_text(json.dumps(plan))
    (b / 'selected' / 'manifest.json').write_text(json.dumps({'selected_trial': 2, 'split_manifest_sha256': 'abc'}))
    c = T.selected_config(str(tmp_path / '{method}'), 'prophunter')
    assert c['lr'] == 5e-4 and 'run_dir' not in c and c['from_selected']['selected_trial'] == 2


def test_defaults_and_refit3_modes_give_three_seeds():
    import subprocess
    from forecasting.scripts import pilot as PL
    spec = lambda *a: subprocess.run(['bash', '-c', 'source forecasting/slurm/lib.sh; fc_refit_specs ' + ' '.join(a)],  # noqa: E731
                                     cwd=PL.REPO, capture_output=True, text=True, timeout=60).stdout.split()
    for mode in ('defaults', 'refit3'):
        assert spec('prophunter', 'forecasting/configs/prophunter.yaml', mode, "''") == ['select', 'seed:1', 'seed:2']
        assert spec('structural', 'forecasting/configs/structural.yaml', mode, "''") == ['select']   # deterministic

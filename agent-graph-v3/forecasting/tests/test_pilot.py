"""GPU timing pilot (scripts/pilot.py): measurement functions, orchestration, resumability, time guard,
budgets and the GPU-h / CPU-h / SU projection, on CPU with a tiny synthetic corpus and the dummy encoder
(no model download).  CUDA-only measurements must be None here."""
import json
import math
import signal
import time

import numpy as np
import pytest
import yaml

from forecasting.labels.synthetic_ledgers import synthetic_ledgers, write_index, write_ledgers
from forecasting.scripts import pilot as PL
from forecasting.synthetic import synthetic_corpus
from forecasting.tests.test_dygformer import SMALL as DYG_SMALL
from forecasting.tests.test_prophunter import SMALL as PH_SMALL
from forecasting.tests.test_rgcn import SMALL as RGCN_SMALL

FAST = {
    'rgcn': dict(RGCN_SMALL), 'dygformer': dict(DYG_SMALL), 'prophunter': dict(PH_SMALL),
    'xgboost': {'max_rounds': 10, 'early_stopping_rounds': 5},
    'xgboost_content': {'max_rounds': 10, 'early_stopping_rounds': 5, 'pca_dim': 4},
    'telemetry_xgb': {'max_rounds': 10, 'early_stopping_rounds': 5},
    'position_control': {'max_rounds': 10},
    'independent_cascade': {'max_iter': 15}, 'independent_cascade_content': {'max_iter': 15, 'content_dim': 4},
    'structural': {},
}
#: cheap points that are still inside each HPO space and allowed (D5: never mean + mlp)
CHEAP_WIDEST = {'rgcn': {'hidden_dim': 64, 'num_layers': 3, 'num_bases': 4},
                'dygformer': {'node_feat_dim': 64, 'channel_embedding_dim': 32, 'num_layers': 2,
                              'max_input_sequence_length': 16, 'patch_size': 2},
                'prophunter': {'hidden_dim': 64, 'n_layers': 2, 'n_neighbors': 5, 'message_function': 'mlp',
                               'aggregator': 'last'}}
CUDA_FIELDS = ('cuda_peak_allocated_bytes', 'cuda_peak_reserved_bytes')


@pytest.fixture(autouse=True)
def _restore_signals():
    old = {s: signal.getsignal(s) for s in (signal.SIGUSR1, signal.SIGTERM)}
    yield
    for s, h in old.items():
        signal.signal(s, h)
    from forecasting.scripts import train as T
    T._Stop.requested = False


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp('pilot')
    corpus = synthetic_corpus(n_fixtures_per_family=4, seed=21, n_benign=2)
    idx = write_index(corpus, d / 'traces', d / 'index.jsonl')
    paths = write_ledgers(synthetic_ledgers(corpus, seed=3), d / 'ledgers')
    cfg = {'corpus': {'name': 'synthetic', 'index': idx, 'duplicate_trace_ids': 'last_wins'},
           'labels': {'m2': {'calls_ledger': paths['calls_ledger'], 'witness_ledger': paths['witness_ledger'],
                             'benign_export': paths['benign_export'], 'freeze_record': None},
                      'm3': {'per_execution': paths['m3_per_execution']}},
           'policy': {'benign_policy': 'union_over_templates', 'onset_boundary': 'checkpoint_event',
                      'onset_missing': 'exclude', 'population': 'primary', 'level': 'event'},
           'uid_salt': 'pilot-test', 'cache': {'dir': str(d / 'unused_cache'), 'shard_size': 25},
           'splits': {'out_dir': str(d / 'unused_splits'), 'grouping': 'cluster_ticker', 'fractions': [0.5, 0.25, 0.25],
                      'salt': 's', 'seeds': [0],
                      'settings': [{'setting': 'in_distribution'}, {'setting': 'heldout_family', 'held_out': '*'}]},
           'evaluation': {'n_boot': 10, 'seed': 1, 'bootstrap_unit': 'cluster'}}
    (d / 'data.yaml').write_text(yaml.safe_dump(cfg))
    (d / 'embed.yaml').write_text(yaml.safe_dump({
        'encoder': 'dummy', 'store_root': str(d / 'unused_store'), 'texts_dir': str(d / 'unused_texts'),
        'trace_index': idx, 'num_shards': 3, 'device': 'cpu', 'flush_rows': 40, 'batch_size': 8,
        'content_flags': [{'handoff_sender_view': 'sender_and_delivered'}, {'handoff_sender_view': 'delivered_only'}]}))
    (d / 'content.yaml').write_text(yaml.safe_dump({'content': {'kind': 'cached', 'encoder': 'dummy',
                                                               'store': str(d / 'unused_store'), 'on_miss': 'raise'}}))
    fast = dict(FAST)
    for m in PL.NEURAL:
        fast[m] = dict(fast[m], device='cpu', batch_executions=4)
    (d / 'overrides.yaml').write_text(yaml.safe_dump(fast))
    return {'dir': d, 'corpus': corpus}


def _argv(env, out, *extra):
    d = env['dir']
    return ['--out', str(out), '--data-config', str(d / 'data.yaml'), '--embed-config', str(d / 'embed.yaml'),
            '--content-config', str(d / 'content.yaml'), '--model-overrides', str(d / 'overrides.yaml'),
            '--per-cell', '2', '--n-longest', '2', '--allow-cpu', '--allow-outside-slurm',
            '--default-epochs', '2', '--widest-epochs', '1', '--budget-default', '600', '--budget-widest', '600',
            '--budget-batching', '600', '--budget-checkpoint', '600', '--batch-sizes', '2,4',
            '--small-train', '64', '--small-val', '8', '--embed-long-n', '8',
            '--min-classical-seconds', '1', '--stop-before-end', '5', *extra]


# ------------------------------------------------------------------ measurement functions (CPU)
def test_resource_monitor_on_cpu_reports_none_for_cuda():
    with PL.ResourceMonitor(poll_seconds=0.05) as mon:
        x = np.ones((2000, 2000))
        y = float((x @ x).sum())
        time.sleep(0.12)
    r = mon.result()
    assert y > 0 and r['wall_seconds'] >= 0.12 and r['cpu_seconds'] > 0
    assert r['rss_peak_bytes'] >= r['rss_start_bytes'] > 0          # Linux /proc
    assert all(r[k] is None for k in CUDA_FIELDS) and r['gpu_util_mean_pct'] is None
    with PL.ResourceMonitor() as outer:                             # nestable
        with PL.ResourceMonitor() as inner:
            pass
    assert inner.result()['wall_seconds'] <= outer.result()['wall_seconds']


def test_embed_long_benchmark_with_dummy_and_token_limit():
    from forecasting.features.encoders import build_text_encoder
    enc = build_text_encoder('dummy')
    texts = [f'text {i} ' + 'x' * (i * 7) for i in range(50)]
    r = PL.embed_long_benchmark(enc, texts, token_limit=0, max_batch_tokens=None, n_long=5)
    assert r['status'] == 'done' and r['longest_sample']['n_texts'] == 5
    assert r['longest_sample']['max_len_tokens'] == max(len(t) for t in texts)
    assert r['longest_sample']['tokens_per_s'] > 0 and r['longest_sample']['cuda_peak_allocated_bytes'] is None
    assert 'at_token_limit' not in r                                   # dummy: no token limit

    class Capped:                                                      # a tokenizer-like encoder with a limit
        last_stats = {}

        def count_tokens(self, xs):
            return [min(len(x.split()), 64) for x in xs]

        def encode_texts(self, xs):
            n = sum(self.count_tokens(xs))
            self.last_stats = {'n_tokens': float(n), 'n_padded_tokens': float(n)}
            return np.zeros((len(xs), 4), np.float32)
    words = ['w ' * k for k in range(1, 30)]
    r = PL.embed_long_benchmark(Capped(), words, token_limit=64, max_batch_tokens=256, n_long=4)
    g = r['at_token_limit']
    assert g['n_texts'] == 8 and g['max_len_tokens'] == 64            # 2 x (256 // 64) texts at the limit
    assert r['length_distribution']['max'] == 29 and r['length_distribution']['token_limit'] == 64


def test_pool_arithmetic_and_delta_billing():
    assert PL.pool_k(4, 4.0) == 18 and PL.pool_k(4, 12.0) == 8 and PL.pool_k(1, 200.0) == 1
    assert PL.pool_k(1, 0.5) == 72                                     # cores bind
    w = [1.0] * 20
    assert PL.pool_hours(w, 18, upper=False) == pytest.approx(max(20 / 18, 1.0))
    assert PL.pool_hours(w, 18, upper=True) == pytest.approx(20 / 18 + 1.0)
    assert PL.pool_hours([], 4, True) == 0.0
    # MAX_TRES: 72 CPUs and 110 GiB bill like one GPU (ghx4 weights)
    assert 72 * 13.888888 <= 1000.0 + 1e-3 and 110 * 9.06195 <= 1000.0
    assert PL.DELTA['su_per_hour'] == {'ghx4': 1.0, 'ghx4-interactive': 2.0}


def test_time_plan_fits_one_two_hour_allocation():
    a = PL.parse_args(['--out', 'x'])
    tp = PL.time_plan(a)
    assert tp['fits'] and tp['margin_seconds'] >= 300, tp
    assert tp['usable_seconds'] == 7200 - a.stop_before_end
    caps = tp['caps_seconds']
    assert caps['batching'] == 3 * 4 * a.budget_batching and caps['checkpoint'] == 3 * a.budget_checkpoint


# ------------------------------------------------------------------ configs, D5, plan
def test_widest_points_are_allowed_cells_of_the_real_hpo_spaces(env, tmp_path):
    from forecasting.training.hpo import excluded_by
    a = PL.parse_args(_argv(env, tmp_path / 'o'))
    a.model_overrides = None
    P = PL.Pilot(a)
    for m in PL.NEURAL:
        p = PL.derived_method_config(P, m, 'widest', 1, PL.WIDEST[m])
        y = yaml.safe_load(p.read_text())
        assert y['hpo']['n_trials'] == 1 and y['hpo']['max_epochs'] == 1
        pt = y['hpo']['space']['default']
        assert all(pt[k] == v for k, v in PL.WIDEST[m].items())
        space = yaml.safe_load((PL.PKG / 'configs' / f'{m}.yaml').read_text())['hpo']['space']
        assert not excluded_by(pt, space), m
    assert PL.WIDEST['prophunter']['aggregator'] == 'last'               # D5
    with pytest.raises(SystemExit, match='excluded'):
        PL.derived_method_config(P, 'prophunter', 'bad', 1, {'message_function': 'mlp', 'aggregator': 'mean'})
    with pytest.raises(SystemExit):
        PL.derived_method_config(P, 'prophunter', 'widest', 1, {'hidden_dim': 4096})
    with pytest.raises(SystemExit):
        PL.derived_method_config(P, 'rgcn', 'widest', 1, {'not_a_dimension': 1})
    # trainer overrides (batching sweep) land in the trainer block
    p = PL.derived_method_config(P, 'rgcn', 'b32', 2, trainer={'batch_executions': 32, 'val_every': 10 ** 6})
    y = yaml.safe_load(p.read_text())
    assert y['trainer']['batch_executions'] == 32 and y['hpo']['max_epochs'] == 2


def test_run_plan_matches_train_loader_and_protocol():
    from forecasting.scripts import train as T
    from forecasting.training import hpo as H
    plan = PL.run_plan()
    assert not plan['warnings'], plan['warnings']
    for m, v in plan['methods'].items():
        _, flat, abl = T.load_method_config(T.PKG / 'configs' / f'{m}.yaml')
        assert v['n_trials'] == len(T.trial_configs(flat, None, False)), m
        assert sorted(v['ablations']) == sorted(abl), m
    assert all(plan['methods'][m]['n_trials'] == H.NEURAL_N_TRIALS == 8 for m in PL.NEURAL)
    assert all(plan['methods'][m]['n_trials'] == H.CLASSICAL_N_TRIALS == 20 for m in PL.LEARNED_CLASSICAL)
    assert (0,) + tuple(PL.PROTOCOL['refit_seeds']) == tuple(H.FINAL_TRAINING_SEEDS)
    assert len(plan['essential_ablations']['prophunter']) == 10     # + no_dependency_information (2026-12-14)
    for m, names in PL.PROPOSED_SEEDED_ABLATIONS.items():
        assert set(names) <= set(plan['essential_ablations'][m]), m


# ------------------------------------------------------------------ budget rows (assumed units)
def _assumed(env):
    from forecasting.data.index import load_index, resolve
    rows, _ = resolve(load_index(env['dir'] / 'index.jsonl'))
    st = PL.corpus_stats(rows)
    return st, PL.budget_rows(PL.ASSUMED_UNITS, st)


def test_budget_rows_separate_gpu_cpu_and_su(env):
    st, br = _assumed(env)
    ids = [r['id'] for r in br]
    assert len(ids) == len(set(ids))
    for r in br:
        assert r['resource'] in ('GPU-h', 'CPU-h'), r['id']
        own, other = ('gpu_h', 'cpu_h') if r['resource'] == 'GPU-h' else ('cpu_h', 'gpu_h')
        assert r[other] == [0.0, 0.0] and r[own] == [r['low'], r['high']], r['id']   # never both
        assert 0 <= r['low'] <= r['high'] and 0 <= r['su'][0] <= r['su'][1], r['id']
        if r['resource'] == 'GPU-h':                                   # 1 SU per GPU-hour (ghx4), 2 interactive
            assert r['su'][1] == pytest.approx(r['high'] * PL.DELTA['su_per_hour'][r['partition']]), r['id']
        else:                                                          # packed: far below one SU per core-hour
            assert r['su'][1] <= r['high'] + 1e-9, r['id']
    cpu_only = {'benign_export', 'cache', 'splits', 'confound_audit', 'embed_collect', 'primary_classical_hpo',
                'primary_classical_refits', 'eval_primary'}
    assert all(next(r for r in br if r['id'] == i)['resource'] == 'CPU-h' for i in cpu_only)
    assert {r['resource'] for r in br if r['id'].startswith(('primary_hpo:', 'primary_seeds:', 'embed'))
            and r['id'] != 'embed_collect'} == {'GPU-h'}
    tot = PL.totals(br)
    for g in ('ESSENTIAL', 'ALL'):
        sel = [r for r in br if g == 'ALL' or r['class'] == g]
        assert tot[g]['GPU-h'][0] == pytest.approx(sum(r['gpu_h'][0] for r in sel))
        assert tot[g]['CPU-h'][1] == pytest.approx(sum(r['cpu_h'][1] for r in sel))
        assert tot[g]['SU'][1] == pytest.approx(sum(r['su'][1] for r in sel))
        assert tot[g]['share of balance'][1] == pytest.approx(tot[g]['SU'][1] / PL.DELTA['balance_su'])
    ess = {r['id'] for r in br if r['class'] == 'ESSENTIAL'}
    assert {'embed', 'pilot', 'primary_hpo:prophunter', 'primary_seeds:rgcn', 'primary_ablations:prophunter',
            'primary_classical_hpo', 'primary_classical_refits', 'eval_primary'} <= ess
    assert not any(i.startswith(('opt_', 'sens_')) for i in ess)
    assert all(r['class'] == 'OPTIONAL' for r in br if r['recommended'])
    assert {r['id'].split(':')[0] for r in br if r['recommended']} >= {'opt_heldout_lep_strict', 'opt_m3',
                                                                       'opt_seeded_ablations'}


def test_essential_run_counts_and_report_count(env):
    st, br = _assumed(env)
    row = {r['id']: r for r in br}
    plan = PL.run_plan()
    assert row['primary_hpo:prophunter']['count'] == f'{plan["methods"]["prophunter"]["n_trials"]} runs'
    assert row['primary_seeds:dygformer']['count'] == '4 runs'
    assert row['primary_ablations:prophunter']['count'] == '10 runs'
    assert row['primary_ablations:rgcn']['count'] == '2 runs' and row['primary_ablations:dygformer']['count'] == '3 runs'
    assert row['primary_classical_hpo']['count'] == f'{6 * 20 + 1} fits'
    assert row['primary_classical_refits']['count'] == f'{5 * 4 + 16} fits'
    # 10 selected configs + 12 neural seeds + 20 classical seeds + 14 neural ablations + 16 XGBoost groups
    assert row['eval_primary']['count'] == '73 reports'
    # arithmetic of one neural row: trial 0 at the default, 7 draws at the mean of default / widest (high)
    u = PL.ASSUMED_UNITS
    m = 'rgcn'
    e, f, ov = u['epoch_hours'][m], u['widest_factor'][m], u['run_overhead_hours'][m]
    lo = 8 * (e[0] * u['epochs_per_run'][0] + ov[0])
    hi = (e[1] * u['epochs_per_run'][1] + ov[1]) + 7 * (e[1] * (1 + f[1]) / 2 * u['epochs_per_run'][1] + ov[1])
    assert row['primary_hpo:rgcn']['low'] == pytest.approx(lo) and row['primary_hpo:rgcn']['high'] == pytest.approx(hi)
    # classical pool: CPU-h = sum of wall x 4 cores; SU = list-scheduling bound with k = 8..18
    fits = dict({k: 20 for k in PL.LEARNED_CLASSICAL}, position_control=1)
    w_hi = [u['fit_hours'][k][1] for k, n in fits.items() for _ in range(n)]
    assert row['primary_classical_hpo']['high'] == pytest.approx(4 * sum(w_hi))
    assert row['primary_classical_hpo']['su'][1] == pytest.approx(PL.pool_hours(w_hi, PL.pool_k(4, 12.0), True))


# ------------------------------------------------------------------ end to end (synthetic, CPU)
def test_pilot_end_to_end_resumable_with_time_guard(env, tmp_path, monkeypatch):
    monkeypatch.setattr(PL, 'WIDEST', CHEAP_WIDEST)
    monkeypatch.setenv('SLURM_JOB_ID', '777')                    # build_dataset: > 20 traces
    out = tmp_path / 'pilot'
    # 1) an allocation that ends before the cache stage -> preflight + sample done, then exit 99
    monkeypatch.setenv('SLURM_JOB_END_TIME', str(int(time.time()) + 60))
    rc = PL.main(_argv(env, out, '--stop-before-end', '300'))
    assert rc == PL.EXIT_INTERRUPTED
    assert (out / 'preflight.json').exists() and json.loads((out / 'preflight.json').read_text())['status'] == 'done'
    assert (out / 'measurements' / 'sample.json').exists() and not (out / 'measurements' / 'cache.json').exists()
    monkeypatch.delenv('SLURM_JOB_END_TIME')
    # 2) the same command again completes every stage
    rc = PL.main(_argv(env, out))
    assert rc == 0
    M = out / 'measurements'
    for s in ('sample', 'cache', 'splits', 'embed', 'evaluate'):
        assert json.loads((M / f'{s}.json').read_text())['status'] == 'done', s
    for s in ('cache', 'splits', 'evaluate'):
        res = json.loads((M / f'{s}.json').read_text())['resources']
        assert res['wall_seconds'] > 0 and res['cpu_seconds'] >= 0 and res['rss_peak_bytes'] > 0, s
    emb = json.loads((M / 'embed.json').read_text())
    assert emb['n_unique'] == emb['embedded_rows'] > 0 and emb['tokens_per_s'] > 0
    assert emb['long_texts']['status'] == 'done' and emb['long_texts']['longest_sample']['tokens_per_s'] > 0
    for m in PL.NEURAL:
        r = json.loads((M / f'neural_default:{m}.json').read_text())
        assert r['status'] == 'done' and len(r['probe']['epochs']) == 2, m
        ep = r['probe']['epochs']
        assert all(e['train_seconds'] > 0 and e['val_seconds'] > 0 and np.isfinite(e['val_loss'])
                   and e['ckpt_seconds'] >= e['ckpt_last_seconds'] > 0 for e in ep)
        assert r['probe']['n_optimizer_steps'] >= 2 and r['inference']['per_event_latency_ms'] > 0
        x = r['metrics']
        assert x['steady_state'] and x['train_events_per_s'] > 0 and x['train_executions_per_s'] > 0
        assert x['val_events_per_s'] > 0 and x['inference_events_per_s'] > 0 and x['startup_seconds'] > 0
        assert x['ckpt_last_save_seconds'] > 0 and x['ckpt_last_bytes'] > 0 and x['model_bytes'] > 0
        assert x['train_peak_allocated_bytes'] is None and x['run_peak_reserved_bytes'] is None   # no CUDA
        assert x['rss_peak_bytes'] > 0
        w = json.loads((M / f'neural_widest:{m}.json').read_text())
        assert w['status'] == 'done' and len(w['probe']['epochs']) == 1 and w['hpo_point'] == CHEAP_WIDEST[m]
        ck = json.loads((M / f'checkpoint:{m}.json').read_text())
        assert ck['status'] == 'done', (m, ck.get('interrupted_exit_code'), ck.get('resumed_exit_code'))
        assert ck['interrupted_exit_code'] == PL.EXIT_INTERRUPTED and ck['resumed_exit_code'] == 0
        assert 0 < ck['signal_to_checkpoint_seconds'] < 60 and ck['interrupt_checkpoint_bytes'] > 0
        assert ck['resume_first_step_seconds'] > 0 and ck['loads']['ckpt_last.pt']['load_seconds'] > 0
        tab = PL.batching_table(PL.Pilot(PL.parse_args(_argv(env, out))), m)
        assert [t['batch_executions'] for t in tab] == [2, 4] and all(t['status'] == 'done' for t in tab)
        ref = next(t for t in tab if t['is_default'])
        assert ref['batch_executions'] == 4 and ref['throughput_vs_default'] == pytest.approx(1.0)
        assert all(t['train_events_per_s'] > 0 and t['scaling_efficiency'] > 0 for t in tab)
    for m in PL.CLASSICAL:
        r = json.loads((M / f'classical:{m}.json').read_text())
        assert r['status'] == 'done' and r['fit_seconds'] > 0, m
        f0 = r['probe']['fits'][0]
        assert f0['cpu_seconds'] > 0 and f0['seconds'] > 0, m
    cc = yaml.safe_load((out / 'configs' / 'content.yaml').read_text())['content']
    assert cc['store'] == str(out / 'emb_store') and cc['encoder'] == 'dummy'
    small = json.loads((out / 'splits' / 'pilot_small.json').read_text())
    assert set(small['assignment'].values()) <= {'train', 'val'} and small['pilot_small']['n_train'] > 0
    # the pilot never trains on, selects with or scores a production TEST execution
    prod = json.loads((out / 'splits' / 'in_distribution__seed0.json').read_text())['assignment']
    pe = json.loads((out / 'splits' / 'pilot_eval.json').read_text())['assignment']
    assert pe and all(prod[u] != 'test' for u in pe)
    assert {u for u, s in pe.items() if s in ('val', 'test')} <= {u for u, s in prod.items() if s == 'val'}
    assert {'train', 'val', 'test'} == set(pe.values())
    for run in (out / 'runs').glob('*/selected'):
        for f in ('val_pred.npz', 'test_pred.npz'):
            if (run / f).exists():
                with np.load(run / f, allow_pickle=False) as z:
                    assert all(prod[u] == 'val' for u in set(z['uid'].tolist())), (run, f)
    # 3) projection: measured units, three resource columns, every row finite
    proj = json.loads((out / 'projection.json').read_text())
    pv = proj['provenance']
    assert all(isinstance(pv[f'epoch_hours:{m}'], dict) for m in PL.NEURAL)
    assert all(isinstance(pv[f'run_overhead_hours:{m}'], dict) for m in PL.NEURAL)
    assert all(isinstance(pv[f'fit_hours:{m}'], dict) and pv[f'fit_hours:{m}']['rss_gb_full'] > 0 for m in PL.CLASSICAL)
    assert isinstance(pv['eval_report_hours'], dict) and pv['splits_hours'].startswith('measured')
    assert proj['units']['fit_rss_gb'][0] > 0 and proj['remaining_assumptions']
    assert {r['class'] for r in proj['rows']} == {'ESSENTIAL', 'OPTIONAL'}
    assert all(math.isfinite(r['low']) and r['high'] >= r['low'] >= 0 and r['su'][1] >= r['su'][0] >= 0
               for r in proj['rows'])
    assert set(proj['totals']['ESSENTIAL']) == {'GPU-h', 'CPU-h', 'SU', 'share of balance'}
    assert set(proj['time_guard_check']) == set(PL.NEURAL)
    md = (out / 'projection.md').read_text()
    assert md.startswith('# Full-corpus cost projection') and '| ESSENTIAL |' in md and 'Assumptions that remain' in md
    assert '## Measurements (sample scale)' in md and '| prophunter | 4 (default) | done |' in md
    assert proj['size_factors']['heldout_family'][1].startswith('exact: 3 ')       # from the manifests
    assert proj['size_factors']['heldout_lep_strict'][1].startswith('4 values')    # analytic (not generated)
    # 4) idempotent: a run of the measuring stages skips everything (no stage file rewritten)
    mt = {p.name: p.stat().st_mtime_ns for p in M.glob('*.json')}
    assert PL.main(_argv(env, out, '--stages', 'sample,cache,splits,embed,neural_default,classical,evaluate,'
                                               'neural_widest,checkpoint,batching')) == 0
    assert {p.name: p.stat().st_mtime_ns for p in M.glob('*.json')} == mt


def test_neural_stage_budget_gives_partial_throughput(env, tmp_path, monkeypatch):
    monkeypatch.setenv('SLURM_JOB_ID', '778')
    out = tmp_path / 'pilot_budget'
    base = _argv(env, out, '--methods', 'prophunter')
    assert PL.main(base + ['--stages', 'sample,cache,splits,embed']) == 0
    # a budget far below a 1,000-epoch run without early stopping: stopped through the checkpoint path,
    # recorded as partial with the measured step throughput
    ov = json.dumps({'prophunter': dict(PH_SMALL, device='cpu', patience=10 ** 6)})
    rc = PL.main(base + ['--stages', 'neural_default', '--default-epochs', '1000', '--budget-default', '1.5',
                         '--model-overrides', ov])
    assert rc == 0
    r = json.loads((out / 'measurements' / 'neural_default:prophunter.json').read_text())
    assert r['status'] == 'partial' and r['exit_code'] == 99 and r['budget_fired']
    assert r['probe']['n_optimizer_steps'] >= 1 and r['metrics']['train_events_per_s'] > 0
    assert (out / 'runs' / 'prophunter__default' / 'trials' / '000' / 'ckpt' / 'ckpt_last.pt').exists()


def test_refuses_outside_slurm_without_flag_but_preflight_and_project_are_login_safe(env, tmp_path, monkeypatch):
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    argv = [a for a in _argv(env, tmp_path / 'x') if a != '--allow-outside-slurm']
    assert PL.main(argv) == PL.EXIT_USAGE
    assert not (tmp_path / 'x').exists()
    assert PL.main(argv + ['--stages', 'preflight']) == 0
    pf = json.loads((tmp_path / 'x' / 'preflight.json').read_text())
    assert pf['status'] == 'done' and pf['benign_export_available'] and pf['time_plan']['fits'] in (True, False)
    assert PL.main(argv + ['--stages', 'project', '--assumed']) == 0
    proj = json.loads((tmp_path / 'x' / 'projection_assumed.json').read_text())
    assert proj['provenance'] == {'all': 'assumed'} and proj['totals']['ESSENTIAL']['SU'][1] > 0

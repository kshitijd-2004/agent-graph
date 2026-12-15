"""Dataset builder, cache, policies at load time, split datasets, CLI scripts (synthetic) + real smoke."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from forecasting.core.checkpoints import first_final_pos, instance_end
from forecasting.data import config as C
from forecasting.data.builder import (build_cache, cache_manifest, load_cache, make_dataset, split_datasets)
from forecasting.data.index import make_uid, resolve
from forecasting.evaluation.predictions import save_predictions
from forecasting.labels.synthetic_ledgers import synthetic_ledgers, write_index, write_ledgers
from forecasting.scripts import build_dataset as BD
from forecasting.scripts import evaluate as EVS
from forecasting.scripts import make_splits as MS
from forecasting.splits.assign import uids_of
from forecasting.synthetic import synthetic_corpus

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp('ds')
    corpus = synthetic_corpus(n_fixtures_per_family=3, seed=11, n_benign=4)
    led = synthetic_ledgers(corpus, seed=2)
    idx = write_index(corpus, d / 'traces', d / 'index.jsonl')
    # a duplicated logical trace id: the LAST index line must win (frozen loaders' rule)
    lines = Path(idx).read_text().splitlines()
    dup = json.loads(lines[0])
    shadow = dict(dup, path=str(d / 'traces' / 'shadowed.json'))
    Path(idx).write_text('\n'.join([json.dumps(shadow)] + lines) + '\n')
    paths = write_ledgers(led, d / 'ledgers')
    cfg = {'corpus': {'name': 'synthetic', 'index': idx, 'duplicate_trace_ids': 'last_wins'},
           'labels': {'m2': {'calls_ledger': paths['calls_ledger'], 'witness_ledger': paths['witness_ledger'],
                             'benign_export': paths['benign_export'], 'freeze_record': None},
                      'm3': {'per_execution': paths['m3_per_execution']}},
           'policy': {'benign_policy': 'template_matched', 'onset_boundary': 'checkpoint_issue',
                      'onset_missing': 'exclude', 'population': 'primary', 'level': 'event'},
           'uid_salt': 'test-salt', 'cache': {'dir': str(d / 'cache'), 'shard_size': 40},
           'splits': {'out_dir': str(d / 'splits'), 'grouping': 'cluster_ticker', 'fractions': [0.5, 0.25, 0.25],
                      'salt': 's', 'seeds': [0, 1],
                      'settings': [{'setting': 'in_distribution'}, {'setting': 'heldout_lep', 'held_out': '*'},
                                   {'setting': 'heldout_topology', 'held_out': 'review_loop', 'variant': 'coverage'}]},
           'evaluation': {'n_boot': 20, 'seed': 1, 'bootstrap_unit': 'cluster'}}
    (d / 'cfg.yaml').write_text(yaml.safe_dump(cfg))
    man = build_cache(cfg, log=lambda *a: None)
    return {'dir': d, 'cfg': cfg, 'corpus': corpus, 'led': led, 'manifest': man, 'dup': dup}


def test_cache_contents(env):
    man, corpus = env['manifest'], env['corpus']
    assert man['counts']['executions'] == len(corpus) and man['n_shards'] == math.ceil(len(corpus) / 40)
    assert man['benign_export_available'] and man['shadowed_index_lines'][0]['path'].endswith('shadowed.json')
    assert all(v['sha256'] for k, v in man['inputs'].items() if v)
    # target templates (template_matched weights): found next to the benign export, hashed in the manifest
    tt = man['target_templates']
    assert man['target_templates_available'] and tt['available'] and tt['source'] == 'default_sibling_of_benign_export'
    assert tt['sha256'] == man['inputs']['labels.m2.target_templates']['sha256'] and tt['path'].endswith('target_templates.jsonl.gz')
    tmpl = {r['trace_id']: r['template_key'] for r in env['led']['target_templates']}
    assert man['counts']['m2_target_template:yes'] == len(tmpl)
    recs = load_cache(env['cfg']['cache']['dir'])
    assert len({r.ex.uid for r in recs}) == len(recs)
    for r in recs:
        assert r.ex.uid == make_uid(r.meta.trace_id, 'test-salt') and r.ex.uid != r.meta.trace_id
        assert 'LEP' not in r.ex.uid and r.meta.cluster and r.meta.company
        assert r.meta.trace_id not in ''.join(e.content for e in r.ex.events)   # no LEP-bearing ids observed
        assert r.target_templates_available
        if r.meta.condition == 'perturbed':
            assert r.m2_target is not None and r.m3 is not None and not r.m2_benign
            assert r.m2_target_template == tmpl.get(r.meta.trace_id)
        else:
            assert r.m2_target is None and r.m2_benign and r.m2_target_template is None
    assert load_cache(env['cfg']['cache']['dir'], [recs[3].ex.uid])[0].meta == recs[3].meta


def test_policies_apply_at_load_time(env):
    recs = load_cache(env['cfg']['cache']['dir'])
    out = {}
    for bp in ('union_over_templates', 'designated_units_only', 'exclude'):
        ds, labels = make_dataset(recs, 'm2', benign_policy=bp)
        out[bp] = ds
        ben = [u for u, m in ds.meta.items() if m.condition == 'benign']
        if bp == 'exclude':
            assert not ben
        for i in ds.instances:
            assert i.population in ('alarm', 'neg_complete', 'benign_alarm', 'benign_neg_complete')
        tot = {}
        for i in ds.instances:
            tot[i.uid] = tot.get(i.uid, 0) + i.weight
        assert all(math.isclose(v, 1.0) for v in tot.values())
    assert len(out['designated_units_only'].instances) <= len(out['union_over_templates'].instances)
    ev, lab = make_dataset(recs, 'm2', onset_boundary='checkpoint_event')
    cu, _ = make_dataset(recs, 'm2', onset_boundary='checkpoint_cutoff')
    assert len(cu.instances) > len(ev.instances)
    ho, _ = make_dataset(recs, 'm2', level='handoff')
    assert {(i.uid, i.cutoff, i.y) for i in ho.instances} <= {(i.uid, i.cutoff, i.y) for i in ev.instances}
    rob, _ = make_dataset(recs, 'm2', population='robust_incomplete')
    assert len(rob.instances) >= len(ev.instances)
    with pytest.raises(ValueError):
        make_dataset(recs, 'm2', population='decision_relevant', purpose='train')
    dr, _ = make_dataset(recs, 'm2', population='decision_relevant', purpose='eval')
    assert any(i.population.endswith('decision_relevant') for i in dr.instances)
    # benign export unavailable -> benign excluded whatever the policy says
    na, labs = make_dataset(recs, 'm2', benign_export_available=False)
    assert all(m.condition == 'perturbed' for m in na.meta.values())
    assert any(getattr(l, 'reason', None) == 'benign_export_unavailable' for l in labs.values())
    # model view carries no evaluation metadata
    assert ev.model_view().meta == {}


def test_m3_dataset_is_separate(env):
    recs = load_cache(env['cfg']['cache']['dir'])
    ds, labels = make_dataset(recs, 'm3')
    assert all(m.condition == 'perturbed' for m in ds.meta.values())
    assert {i.population for i in ds.instances} <= {'m3_degraded', 'm3_not_degraded'}
    by = {r.ex.uid: r for r in recs}
    for uid, cs in ds.cutoffs_by_uid().items():
        assert cs == list(range(instance_end(by[uid].ex.events)))
    m2, _ = make_dataset(recs, 'm2')
    assert not {i.population for i in m2.instances} & {'m3_degraded', 'm3_not_degraded'}


def test_duplicate_trace_ids_last_wins(env):
    rows = [json.loads(x) for x in Path(env['cfg']['corpus']['index']).read_text().splitlines()]
    res, shadowed = resolve(rows)
    assert res[env['dup']['trace_id']]['path'] == env['dup']['path'] and len(shadowed) == 1


def test_split_manifests_and_split_datasets(env):
    files = MS.generate(env['cfg'], env['cfg']['splits']['out_dir'])
    names = {Path(f).name for f in files}
    assert 'in_distribution__seed0.json' in names and 'heldout_topology__review_loop__coverage__seed1.json' in names
    assert sum(n.startswith('heldout_lep__LEP_') for n in names) == 8
    again = MS.generate(env['cfg'], env['dir'] / 'splits2')
    for f, g in zip(sorted(files), sorted(again)):
        assert Path(f).read_bytes() == Path(g).read_bytes()          # regenerated manifests are identical
    man = json.loads(Path(env['cfg']['splits']['out_dir'], 'in_distribution__seed0.json').read_text())
    recs = load_cache(env['cfg']['cache']['dir'])
    assert set(man['assignment']) == {r.ex.uid for r in recs}         # index-derived uids == cache uids
    ds = split_datasets(recs, man, 'm2', eval_population='all_determinate')
    seen = {}
    for s, (d, labels) in ds.items():
        for uid in d.by_uid:
            assert seen.setdefault(uid, s) == s
        assert set(d.by_uid) <= set(uids_of(man, s))
    fx = {s: {d.meta[u].cluster for u in d.by_uid} for s, (d, _) in ds.items()}
    assert not fx['train'] & fx['test'] and not fx['val'] & fx['test'] and not fx['train'] & fx['val']


def test_cli_build_and_evaluate(env, tmp_path, monkeypatch):
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    cfgp = str(env['dir'] / 'cfg.yaml')
    with pytest.raises(SystemExit):                                   # login-node guard
        BD.main(['--config', cfgp, '--out-dir', str(tmp_path / 'c0')])
    BD.main(['--config', cfgp, '--limit', '12', '--out-dir', str(tmp_path / 'c1')])
    assert cache_manifest(tmp_path / 'c1')['counts']['executions'] == 12
    # evaluate: dummy predictions on the full synthetic cache
    MS.generate(env['cfg'], tmp_path / 'splits')
    manp = tmp_path / 'splits' / 'in_distribution__seed0.json'
    man = json.loads(manp.read_text())
    recs = load_cache(env['cfg']['cache']['dir'])
    ds = split_datasets(recs, man, 'm2')
    rng = np.random.default_rng(0)
    for s in ('val', 'test'):
        d, _ = ds[s]
        cut = d.cutoffs_by_uid()
        save_predictions(tmp_path / f'{s}.npz', {u: rng.random(len(c)) for u, c in cut.items()}, cut, {'method': 'random'})
    out = tmp_path / 'rep.json'
    EVS.main(['--config', cfgp, '--split-manifest', str(manp), '--val-pred', str(tmp_path / 'val.npz'),
              '--test-pred', str(tmp_path / 'test.npz'), '--out', str(out),
              '--compare-val-pred', str(tmp_path / 'val.npz'), '--compare-test-pred', str(tmp_path / 'test.npz')])
    rep = json.loads(out.read_text())
    assert rep['threshold_source'] == 'validation' and rep['split']['setting'] == 'in_distribution'
    # predictions cover the training population (primary); the evaluation's all_determinate test set is
    # restricted to predicted executions, i.e. scopes primary / operational = the predicted test instances
    assert rep['headline'] == 'primary' and rep['prediction_coverage']['n_executions_without_predictions'] >= 0
    assert rep['operational']['event_level']['n_instances'] == len(ds['test'][0].instances)
    assert rep['paired_comparison']['method_minus_comparison']['primary']['event_level']['prefix']['auroc']['difference'] == 0
    assert set(rep['primary']['by_onset_type']) <= {'handoff', 'final'} and rep['operational']['by_onset_type']


def test_config_profiles_and_paths():
    cfg = C.load_config(None, 'trcv2_provisional', ['policy.onset_boundary=checkpoint_cutoff'])
    assert cfg['corpus']['index'].startswith('/work/nvme/biha/kdhande_trcv2_20261202')
    assert cfg['policy']['onset_boundary'] == 'checkpoint_cutoff'
    base = C.load_config()
    assert base['labels']['m2']['calls_ledger'].startswith(str(REPO))
    assert base['policy']['benign_policy'] == 'template_matched'                    # approved D6 (2026-12-03)
    assert C.load_config(None, 'sensitivity_hash_template')['policy']['benign_policy'] == 'single_template_hash'
    assert C.load_config(None, 'trcv2_provisional', ['labels.m2.target_templates=x/t.jsonl.gz'])['labels']['m2'][
        'target_templates'] == str(REPO / 'x' / 't.jsonl.gz')                       # resolved like every path key
    with pytest.raises(KeyError):
        C.load_config(None, 'no_such_profile')


# ------------------------------------------------------------------------- real data (smoke)
@pytest.mark.skipif(not Path('/projects/biha/agentprop_consolidated_20261121/traces').is_dir(),
                    reason='real corpus unavailable')
def test_real_build_smoke(tmp_path):
    """Builds a cache from <= 10 real traces (3 calls-ledger rows + their benign references);
    every ledger is streamed with at most 200 rows."""
    cfg = C.load_config()
    rows = [json.loads(x) for x in open(C.get(cfg, 'corpus.index'))]
    resolved, _ = resolve(rows)
    ids = BD.sample_from_ledger(cfg, 3, resolved)
    assert 0 < len(ids) <= 10
    man = build_cache(cfg, tmp_path / 'cache', trace_ids=ids, ledger_limit=200, log=lambda *a: None)
    assert man['counts']['executions'] == len(ids) and not man['benign_export_available']
    assert not man['target_templates_available']
    recs = load_cache(tmp_path / 'cache')
    for r in recs:
        assert r.meta.cluster and 'LEP' not in r.ex.uid
        if r.meta.condition == 'perturbed':
            assert r.m2_target is not None
    ds, labels = make_dataset(recs, 'm2')
    assert all(l.reason == 'benign_export_unavailable' for u, l in labels.items()
               if l.condition == 'benign')
    for i in ds.instances:
        assert i.cutoff < instance_end(ds.by_uid[i.uid].events)
    clusters = {r.meta.cluster for r in recs}
    assert len(clusters) == len({r.meta.fixture_id for r in recs}) or len(clusters) >= 1

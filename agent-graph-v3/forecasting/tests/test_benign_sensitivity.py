"""Benign-selection sensitivity: variants, labels, datasets (evaluation hook) and diagnostics on
synthetic ledgers (labels/synthetic_ledgers.py)."""
import collections
import json
import math

import pytest

from forecasting.core.observe import observe_trace
from forecasting.data.builder import build_cache, label_policy, load_cache, make_dataset
from forecasting.labels import benign_sensitivity as BS
from forecasting.labels import ledgers as L
from forecasting.labels.m2 import benign_label
from forecasting.labels.synthetic_ledgers import synthetic_ledgers, write_index, write_ledgers
from forecasting.synthetic import synthetic_corpus


@pytest.fixture(scope='module')
def corpus():
    return synthetic_corpus(n_fixtures_per_family=2, seed=13, n_benign=4)


@pytest.fixture(scope='module')
def led(corpus):
    return synthetic_ledgers(corpus, seed=4)


@pytest.fixture(scope='module')
def benign(led):
    by = collections.defaultdict(list)
    for r in led['benign']:
        by[r['trace_id']].append(L.benign_row(r))
    return dict(by)


@pytest.fixture(scope='module')
def events(corpus):
    return {tr['trace_id']: observe_trace(tr, 'u' + str(i)).events for i, tr in enumerate(corpus)}


def test_variants_and_names():
    V = BS.variants(seeds=range(3))
    names = [v.name for v in V]
    # approved D6: template_matched seed 0 is the primary variant; the fixed hash is a sensitivity
    assert names[0] == 'template_matched@seed0' and BS.PRIMARY == V[0] == BS.BenignVariant('template_matched', 0)
    assert BS.HASH_SENSITIVITY == BS.BenignVariant('single_template_hash', 0) and BS.HASH_SENSITIVITY.name in names
    assert names.count('union_over_templates') == 1 and names.count('designated_units_only') == 1
    assert {f'template_matched@seed{s}' for s in range(3)} <= set(names)
    assert {f'single_template_hash@seed{s}' for s in range(3)} <= set(names)
    assert all(BS.parse_variant(n) == v for n, v in zip(names, V))
    with pytest.raises(ValueError):
        BS.BenignVariant('union_over_templates', 2)
    with pytest.raises(ValueError):
        BS.BenignVariant('majority')


def test_variant_labels_primary_equals_default_label(benign, events, cache):
    W = BS.execution_weights_from_records(cache)                 # w_x per benign trace id (one scope)
    assert set(W) == set(benign)
    V = BS.variants(seeds=range(4))
    labs = BS.variant_labels(benign, events, V, execution_weights=W)
    for tid, rows in benign.items():
        assert labs['template_matched@seed0'][tid] == benign_label(rows, events[tid], 'template_matched',
                                                                   template_weights=W[tid])
        assert labs['single_template_hash@seed0'][tid] == benign_label(rows, events[tid], 'single_template_hash')
        assert labs['union_over_templates'][tid] == benign_label(rows, events[tid], 'union_over_templates')
        for v in V:                       # selected_rows mirrors benign_label's aggregation
            sel = BS.selected_rows(rows, v, W[tid] if v.policy == 'template_matched' else None)
            assert labs[v.name][tid].n_rows == len(sel) or labs[v.name][tid].status == 'excluded'
            if v.single_row and sel:
                assert labs[v.name][tid].template == sel[0].template
    for p in ('template_matched', 'single_template_hash'):
        flips = BS.label_agreement(labs[f'{p}@seed0'], labs[f'{p}@seed1'])
        assert sum(flips.values()) == len(benign)
        assert any(a.split('->')[0] != a.split('->')[1] for a in flips)   # some labels change with the seed
    with pytest.raises(ValueError):
        BS.variant_labels(benign, events, [BS.PRIMARY])                   # w_x required for template_matched


def test_diagnostics_on_synthetic_ledgers(benign, events, led, cache):
    tt = led['target_templates']
    V = BS.variants(seeds=range(40))
    d = BS.diagnostics(benign, V, target_templates=tt, events=events, execution_weights=BS.execution_weights_from_records(cache))
    json.dumps(d)                                                          # JSON-serializable
    N = d['n_executions']
    assert N == len(benign) and d['n_rows'] == sum(len(r) for r in benign.values())
    assert sum(d['eligible_templates_per_execution']['overall'].values()) == N
    exp = d['uniform_selection_expectation']
    assert math.isclose(exp['alarm_rate'] + exp['unknown_rate'] + exp['negative_rate'], 1.0)
    for s, c in exp['template_counts_by_stratum'].items():               # one unit of mass per execution
        n_s = sum(1 for rows in benign.values() if BS.stratum_of_template(rows[0].template) == s)
        assert math.isclose(sum(c.values()), n_s)
    assert set(d['target_template_counts_by_stratum']) <= set(exp['template_counts_by_stratum'])
    union = d['variants']['union_over_templates']
    for name, rec in d['variants'].items():
        cs = rec['call_status_counts']
        assert sum(cs.values()) == N
        if rec['policy'] in ('single_template_hash', 'template_matched'):
            assert cs['excluded'] == 0 and cs['alarm'] <= union['call_status_counts']['alarm']
            assert all(v is None or 0 <= v <= 1 for v in rec['tv_selected_vs_targets'].values())
            assert sum(sum(c.values()) for c in rec['selected_template_counts_by_stratum'].values()) == N
            assert sum(rec['label_status_counts'].values()) == N
    # the hash is an unbiased draw: the seed-averaged alarm / unknown rates approach the exact
    # uniform-selection expectation (40 replicates; tolerance >> Monte-Carlo error)
    ss = d['seed_summary']['single_template_hash']
    assert ss['alarm_rate']['n_seeds'] == 40
    assert abs(ss['alarm_rate']['mean'] - exp['alarm_rate']) < 0.03
    assert abs(ss['unknown_rate']['mean'] - exp['unknown_rate']) < 0.03
    assert ss['alarm_rate']['sd'] > 0
    # template matching (per cluster) moves the selected mix toward the targets' mix
    tv = lambda p: sum(v for v in (d['variants'][f'{p}@seed{s}']['tv_selected_vs_targets'].get(k) for s in range(40)
                                   for k in d['target_template_counts_by_stratum']) if v is not None)
    assert tv('template_matched') < tv('single_template_hash')
    # alarm rate by number of eligible templates is reported per policy
    assert set(union['by_n_eligible']) == set(d['eligible_templates_per_execution']['overall'])


@pytest.fixture(scope='module')
def cache(tmp_path_factory, corpus, led):
    d = tmp_path_factory.mktemp('bsens')
    idx = write_index(corpus, d / 'traces', d / 'index.jsonl')
    paths = write_ledgers(led, d / 'ledgers')
    cfg = {'corpus': {'name': 'synthetic', 'index': idx, 'duplicate_trace_ids': 'last_wins'},
           'labels': {'m2': {'calls_ledger': paths['calls_ledger'], 'witness_ledger': paths['witness_ledger'],
                             'benign_export': paths['benign_export'], 'freeze_record': None},
                      'm3': {'per_execution': paths['m3_per_execution']}},
           'uid_salt': 'bs-salt', 'cache': {'dir': str(d / 'cache'), 'shard_size': 100}}
    build_cache(cfg, log=lambda *a: None)
    return load_cache(cfg['cache']['dir'])


def test_builder_threads_seed_and_default_policy(cache, led):
    from forecasting.data import config as C
    cfg = C.load_config()
    assert cfg['policy']['benign_policy'] == 'template_matched' and cfg['policy']['benign_selection_seed'] == 0
    pol = label_policy(cfg)
    assert pol['benign_policy'] == 'template_matched' and pol['benign_selection_seed'] == 0
    assert label_policy(None)['benign_policy'] == 'template_matched' and label_policy(None)['benign_selection_seed'] == 0
    assert C.load_config(None, 'sensitivity_hash_template')['policy']['benign_policy'] == 'single_template_hash'
    key = lambda ds: [(i.uid, i.cutoff, i.y) for i in ds.instances]
    d0, l0 = make_dataset(cache, 'm2')                                    # default = template_matched seed 0
    d1, l1 = make_dataset(cache, 'm2', benign_policy='template_matched', benign_selection_seed=0)
    assert l0 == l1 and key(d0) == key(d1)
    ben = [l for l in l0.values() if l.condition == 'benign']
    assert ben and all(l.status != 'excluded' or l.reason not in ('target_templates_unavailable',
                                                                  'benign_export_unavailable') for l in ben)
    assert any(l.determinate for l in ben) and all(l.template for l in ben if l.n_rows)
    for P in ('template_matched', 'single_template_hash'):
        a, la = make_dataset(cache, 'm2', benign_policy=P)
        b, lb = make_dataset(cache, 'm2', benign_policy=P, benign_selection_seed=0)
        assert la == lb and key(a) == key(b)
        c, lc = make_dataset(cache, 'm2', benign_policy=P, benign_selection_seed=1)
        assert lc != la
    # the former GLOBAL weights are refused (D6: weights are cluster-local and computed from the record set)
    for k in ('benign_template_weights', 'template_weights'):
        with pytest.raises(ValueError):
            make_dataset(cache, 'm2', **{k: {'x': 1}})


def test_variant_datasets_are_the_evaluation_hook(cache, led):
    V = BS.variants(seeds=range(3))
    dsv = BS.variant_datasets(cache, V)
    assert set(dsv) == {v.name for v in V}
    cond = {r.ex.uid: r.meta.condition for r in cache}
    pert = {n: sorted((i.uid, i.cutoff, i.y, i.weight) for i in ds.instances if cond[i.uid] == 'perturbed')
            for n, (ds, _) in dsv.items()}
    first = pert[V[0].name]
    assert first and all(p == first for p in pert.values())                # perturbed part identical
    ben = {n: sorted((i.uid, i.cutoff, i.y) for i in ds.instances if cond[i.uid] == 'benign') for n, (ds, _) in dsv.items()}
    assert len({tuple(b) for b in ben.values()}) > 1                         # benign part varies
    need = BS.scoring_cutoffs(ds for ds, _ in dsv.values())
    lazy = BS.iter_variant_datasets(cache, V)                                     # one dataset at a time
    assert not isinstance(lazy, dict) and BS.scoring_cutoffs(ds for _, (ds, _) in lazy) == need
    for ds, _ in dsv.values():
        for i in ds.instances:
            assert i.cutoff in need[i.uid]
        tot = collections.Counter()
        for i in ds.instances:
            tot[i.uid] += i.weight
        assert all(math.isclose(v, 1.0) for v in tot.values())             # execution-balanced weights
    # split variant datasets through the same builder path
    uids = sorted(cond)
    man = {'assignment': {u: ('train', 'val', 'test')[k % 3] for k, u in enumerate(uids)}}
    sv = BS.split_variant_datasets(cache, man, V[:2])
    assert set(sv[V[0].name]) == {'train', 'val', 'test'}
    with pytest.raises(ValueError):                                          # no global weights any more
        BS.variant_datasets(cache, V[:1], template_weights={'x': 1})
    # the primary variant's datasets are the default datasets
    d0, l0 = make_dataset(cache, 'm2')
    assert dsv[BS.PRIMARY.name][1] == l0

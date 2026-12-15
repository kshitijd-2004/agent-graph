"""Primary benign template selection (approved D6, 2026-12-03): ``template_matched`` with cluster- and
partition-local weights (docs/LABELS.md sec. 4.2).

w_x(tau) = number of perturbed records with frame template tau in x's related-document cluster AND in
the record set being labelled (``split_datasets``: x's manifest partition).  Tested here:
  * label independence: no call / category / flag / localization / completeness / designation /
    unknown reason of ANY row (benign or target) changes a selected template;
  * no cross-split dependency: a partition's labels are a function of that partition's records only
    (deleting, re-templating or moving every other record changes nothing), and the test is sensitive
    (re-templating a same-cluster target INSIDE the partition does change labels; whole-cache scope
    would leak);
  * within-cluster: targets of other clusters of the same partition do not matter;
  * defaults: template_matched seed 0 is the default; single_template_hash seed 0 is the previous rule;
  * matching works per cluster on hand-built records; availability / old-cache behaviour.
"""
import collections
import dataclasses
import hashlib
import pickle
import random

import pytest

from forecasting.core.observe import observe_trace
from forecasting.core.schema import EvalMeta, ObservedExecution
from forecasting.data.builder import (ExecutionRecord, build_cache, cluster_template_counts, label_policy, load_cache,
                                      make_dataset, split_datasets)
from forecasting.labels import benign_sensitivity as BS
from forecasting.labels.ledgers import Localization, M2Row
from forecasting.labels.m2 import benign_label
from forecasting.labels.synthetic_ledgers import synthetic_ledgers, write_index, write_ledgers
from forecasting.synthetic import make_trace, synthetic_corpus

SPLITS = ('train', 'val', 'test')
CALL_FIELDS = ('call', 'category', 'incomplete', 'decision_relevant', 'localizations', 'designated',
               'unknown_reason', 'flags')


def _u(*parts) -> float:
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest(), 16) / float(1 << 256)


# ------------------------------------------------------------------------------ fixtures
def _build(d, corpus, led, name):
    idx = write_index(corpus, d / f'traces_{name}', d / f'index_{name}.jsonl')
    paths = write_ledgers(led, d / f'ledgers_{name}')
    cfg = {'corpus': {'name': 'synthetic', 'index': idx, 'duplicate_trace_ids': 'last_wins'},
           'labels': {'m2': {'calls_ledger': paths['calls_ledger'], 'witness_ledger': paths['witness_ledger'],
                             'benign_export': paths['benign_export'], 'freeze_record': None},
                      'm3': {'per_execution': paths['m3_per_execution']}},
           'uid_salt': 'bm-salt', 'cache': {'dir': str(d / f'cache_{name}'), 'shard_size': 200}}
    man = build_cache(cfg, log=lambda *a: None)
    return man, load_cache(cfg['cache']['dir'])


@pytest.fixture(scope='module')
def corpus():
    return synthetic_corpus(n_fixtures_per_family=3, seed=21, n_benign=4)


@pytest.fixture(scope='module')
def led(corpus):
    return synthetic_ledgers(corpus, seed=5)


@pytest.fixture(scope='module')
def built(tmp_path_factory, corpus, led):
    return _build(tmp_path_factory.mktemp('bmatch'), corpus, led, 'tt')


@pytest.fixture(scope='module')
def recs(built):
    man, recs = built
    assert man['target_templates_available']
    return recs


def _benign(recs):
    return [r for r in recs if r.meta.condition == 'benign']


def _templates(r):
    return sorted({x.template for x in r.m2_benign})


def _cluster_manifest(recs, salt='cm', drop=0.1):
    """Cluster-disjoint (hash per cluster) with ~10% of executions dropped (strict-variant style)."""
    asg = {}
    for r in recs:
        if _u(salt, 'drop', r.ex.uid) < drop:
            continue
        asg[r.ex.uid] = SPLITS[int(_u(salt, r.meta.cluster) * 3)]
    return {'assignment': asg}


def _execution_manifest(recs, salt='em', drop=0.1):
    """Per-execution assignment: clusters SPAN partitions (as in coverage variants), ~10% dropped."""
    asg = {}
    for r in recs:
        if _u(salt, 'drop', r.ex.uid) < drop:
            continue
        asg[r.ex.uid] = SPLITS[int(_u(salt, r.ex.uid) * 3)]
    return {'assignment': asg}


MANIFESTS = {'cluster_disjoint': _cluster_manifest, 'clusters_span_partitions': _execution_manifest}


def _split_view(recs, man, **pol):
    ds = split_datasets(recs, man, 'm2', eval_population='all_determinate', **pol)
    return {s: (labels, sorted((i.uid, i.cutoff, i.y, i.population) for i in d.instances))
            for s, (d, labels) in ds.items()}


def _selected(labels, recs):
    ben = {r.ex.uid for r in _benign(recs)}
    return {u: l.template for u, l in labels.items() if u in ben}


def _with_template(recs, uids, template_of):
    """Copies of ``recs``; perturbed records in ``uids`` get m2_target_template = template_of(rec)."""
    out = []
    for r in recs:
        if r.meta.condition == 'perturbed' and r.ex.uid in uids:
            r = dataclasses.replace(r, m2_target_template=template_of(r))
        out.append(r)
    return out


def _cluster_templates(recs):
    """cluster -> sorted templates of its benign executions (to re-template targets adversarially)."""
    c = collections.defaultdict(set)
    for r in _benign(recs):
        c[r.meta.cluster].update(_templates(r))
    return {k: sorted(v) for k, v in c.items()}


# ------------------------------------------------------------------------------ the synthetic fixture is informative
def test_fixture_has_multi_template_executions_with_same_cluster_targets(recs):
    counts = cluster_template_counts(recs)
    informative = [r for r in _benign(recs) if len(_templates(r)) > 1
                   and sum(counts.get(r.meta.cluster, {}).get(t, 0) for t in _templates(r)) > 0]
    assert len(informative) >= 20
    assert len({r.meta.cluster for r in recs}) >= 6
    # counts read only structure: every perturbed record with a template counts, whatever its call
    n = sum(1 for r in recs if r.meta.condition == 'perturbed' and r.m2_target_template)
    assert sum(sum(v.values()) for v in counts.values()) == n


# ------------------------------------------------------------------------------ label independence
def _shuffled(rows, rng):
    vals = [{f: getattr(r, f) for f in CALL_FIELDS} for r in rows]
    rng.shuffle(vals)
    return [dataclasses.replace(r, **v) for r, v in zip(rows, vals)]


def _random_fields(rng, kind):
    c = rng.choice(['positive', 'negative', 'unknown'])
    cat = {'positive': 'calibrated_alarm', 'unknown': 'unknown',
           'negative': rng.choice(['no_alarm_complete_evidence', 'no_alarm_incomplete_evidence'])}[c]
    return dict(call=c, category=cat, incomplete=rng.random() < .5, decision_relevant=rng.random() < .5,
                designated=kind != 'target' and rng.random() < .5,
                localizations=(Localization('assertions', rng.choice(['final', 'handoff:x#1', None])),)
                if c == 'positive' else (),
                unknown_reason=rng.choice([None, 'x', 'insufficient_stage1_support']),
                flags={'scale_ambiguity': rng.random() < .5, 'score': rng.random()})


def _perturb_all_label_fields(recs, rng, mode):
    """Every call-related field of EVERY row (benign rows and targets) permuted across the corpus
    ('shuffle'), replaced by arbitrary values ('replace'), or the target calls removed ('no_calls');
    M3 records scrambled too."""
    ben_rows = [x for r in _benign(recs) for x in r.m2_benign]
    tgt_rows = [r.m2_target for r in recs if r.meta.condition == 'perturbed' and r.m2_target is not None]
    if mode == 'shuffle':
        new_ben, new_tgt = _shuffled(ben_rows, rng), _shuffled(tgt_rows, rng)
        new_tgt = [dataclasses.replace(t, designated=False) for t in new_tgt]
    else:
        new_ben = [dataclasses.replace(x, **_random_fields(rng, x.kind)) for x in ben_rows]
        new_tgt = [dataclasses.replace(t, **_random_fields(rng, 'target')) for t in tgt_rows]
    bi, ti = iter(new_ben), iter(new_tgt)
    out = []
    for r in recs:
        if r.meta.condition == 'benign':
            r = dataclasses.replace(r, m2_benign=tuple(next(bi) for _ in r.m2_benign))
        elif r.m2_target is not None:
            t = next(ti)
            r = dataclasses.replace(r, m2_target=None if mode == 'no_calls' else t,
                                    m3={'observed_class': 'degraded', 'degraded': rng.random() < .5, 'gradeable': True})
        out.append(r)
    return out


@pytest.mark.parametrize('mode', ['shuffle', 'replace', 'no_calls'])
def test_selected_template_is_label_independent(recs, mode):
    rng = random.Random({'shuffle': 1, 'replace': 2, 'no_calls': 3}[mode])
    alt = _perturb_all_label_fields(recs, rng, mode)
    man = _execution_manifest(recs)
    n_status_changed = 0
    for policy in ('template_matched', 'single_template_hash'):
        for seed in (0, 1, 3):
            _, la = make_dataset(recs, 'm2', benign_policy=policy, benign_selection_seed=seed)
            _, lb = make_dataset(alt, 'm2', benign_policy=policy, benign_selection_seed=seed)
            sa, sb = _selected(la, recs), _selected(lb, alt)
            assert sa == sb and all(sa.values())
            n_status_changed += sum(la[u].status != lb[u].status for u in sa)
            va, vb = _split_view(recs, man, benign_policy=policy, benign_selection_seed=seed), \
                _split_view(alt, man, benign_policy=policy, benign_selection_seed=seed)
            for s in SPLITS:
                assert _selected(va[s][0], recs) == _selected(vb[s][0], alt)
    assert n_status_changed > 0                       # the perturbation did change labels, not selections


def test_weights_never_read_target_calls(recs):
    class Poison:
        def __getattr__(self, name):
            raise AssertionError(f'template weights read a target label field: {name}')
    poisoned = [dataclasses.replace(r, m2_target=Poison(), m3=Poison()) if r.meta.condition == 'perturbed' else r
                for r in recs]
    assert cluster_template_counts(poisoned) == cluster_template_counts(recs)
    assert BS.execution_weights_from_records(poisoned) == BS.execution_weights_from_records(recs)


# ------------------------------------------------------------------------------ no cross-split dependency
@pytest.mark.parametrize('kind', sorted(MANIFESTS))
def test_partition_labels_depend_only_on_the_partition(recs, kind):
    man = MANIFESTS[kind](recs)
    asg = man['assignment']
    base = _split_view(recs, man)                                   # default policy = template_matched seed 0
    ctpl = _cluster_templates(recs)
    rng = random.Random(7)
    for P in SPLITS:
        inside = {u for u, s in asg.items() if s == P}
        outside = {r.ex.uid for r in recs} - inside                  # other partitions AND dropped executions
        # (a) every record outside P deleted
        only = _split_view([r for r in recs if r.ex.uid in inside], man)
        assert only[P] == base[P]
        # (b) every target outside P re-templated: adversarially (last template of its cluster) and randomly
        for pick in (lambda r: ctpl.get(r.meta.cluster, ['none'])[-1],
                     lambda r: rng.choice(ctpl.get(r.meta.cluster, ['none']) + ['other|tpl'])):
            alt = _with_template(recs, outside, pick)
            assert _split_view(alt, man)[P] == base[P]
        # (c) records outside P moved between the other partitions or dropped
        others = [s for s in SPLITS if s != P]
        moved = dict(asg)
        for u in outside:
            x = rng.random()
            if x < 0.2:
                moved.pop(u, None)
            else:
                moved[u] = others[int(x * 10) % 2]
        assert _split_view(recs, {'assignment': moved})[P] == base[P]
    # train_condition='perturbed' only removes benign records from train: val / test labels unchanged
    pc = _split_view(recs, man, train_condition='perturbed')
    assert pc['val'] == base['val'] and pc['test'] == base['test']


@pytest.mark.parametrize('kind', sorted(MANIFESTS))
def test_partition_labels_are_sensitive_to_same_cluster_targets_in_the_partition(recs, kind):
    """Re-templating the same-cluster targets INSIDE P moves the selection (the test above is not vacuous)."""
    man = MANIFESTS[kind](recs)
    asg = man['assignment']
    n_checked = 0
    for x in _benign(recs):
        P = asg.get(x.ex.uid)
        E = _templates(x)
        mates = {r.ex.uid for r in recs if r.meta.condition == 'perturbed' and r.meta.cluster == x.meta.cluster
                 and asg.get(r.ex.uid) == P}
        if P is None or len(E) < 2 or not mates:
            continue
        for tau in E:                                            # all same-cluster targets in P -> tau
            alt = _with_template(recs, mates, lambda r, t=tau: t)
            assert _split_view(alt, man)[P][0][x.ex.uid].template == tau
        n_checked += 1
        if n_checked >= 5:
            break
    assert n_checked >= 3


def test_whole_cache_scope_would_leak_across_partitions(recs):
    """Negative control: with clusters spanning partitions, the SAME re-templating of targets outside P
    that leaves P's split labels unchanged does change labels computed with whole-cache scope."""
    man = _execution_manifest(recs)
    asg = man['assignment']
    ctpl = _cluster_templates(recs)
    changed = 0
    for P in SPLITS:
        outside = {r.ex.uid for r in recs} - {u for u, s in asg.items() if s == P}
        for pick in (lambda r: ctpl.get(r.meta.cluster, ['none'])[0], lambda r: ctpl.get(r.meta.cluster, ['none'])[-1]):
            alt = _with_template(recs, outside, pick)
            _, whole_a = make_dataset(recs, 'm2')
            _, whole_b = make_dataset(alt, 'm2')
            inP = [u for u in _selected(whole_a, recs) if asg.get(u) == P]
            changed += sum(whole_a[u].template != whole_b[u].template for u in inP)
    assert changed > 0


def test_other_clusters_of_the_same_partition_do_not_matter(recs):
    man = _cluster_manifest(recs)
    asg = man['assignment']
    base = _split_view(recs, man)
    for P in SPLITS:
        clusters = sorted({r.meta.cluster for r in recs if asg.get(r.ex.uid) == P})
        for c in clusters[:3]:
            mates_elsewhere = {r.ex.uid for r in recs if r.meta.condition == 'perturbed' and asg.get(r.ex.uid) == P
                               and r.meta.cluster != c}
            ctpl = _cluster_templates([r for r in recs if r.meta.cluster == c])
            for tau in ctpl.get(c, []):                      # flood other clusters with c's own templates
                alt = _with_template(recs, mates_elsewhere, lambda r, t=tau: t)
                lab = _split_view(alt, man)[P][0]
                for r in recs:
                    if r.meta.condition == 'benign' and r.meta.cluster == c and asg.get(r.ex.uid) == P:
                        assert lab[r.ex.uid] == base[P][0][r.ex.uid]


# ------------------------------------------------------------------------------ defaults and the hash sensitivity
def _old_rule(rows):
    return min(rows, key=lambda r: hashlib.sha256(f'single-template|{r.trace_id}|{r.template}|{r.rotation}'
                                                   .encode()).hexdigest())


def test_default_is_template_matched_seed0_and_hash_seed0_is_the_previous_rule(recs):
    assert label_policy()['benign_policy'] == 'template_matched' and label_policy()['benign_selection_seed'] == 0
    _, ld = make_dataset(recs, 'm2')
    _, lm = make_dataset(recs, 'm2', benign_policy='template_matched', benign_selection_seed=0)
    assert ld == lm
    W = cluster_template_counts(recs)
    _, lh = make_dataset(recs, 'm2', benign_policy='single_template_hash')
    n_diff = 0
    for r in _benign(recs):
        assert lm[r.ex.uid] == benign_label(r.m2_benign, r.ex.events, 'template_matched',
                                            template_weights=W.get(r.meta.cluster, {}))
        assert lh[r.ex.uid] == benign_label(r.m2_benign, r.ex.events, 'single_template_hash')
        assert lh[r.ex.uid].template == _old_rule(r.m2_benign).template
        n_diff += lh[r.ex.uid].template != lm[r.ex.uid].template
    assert n_diff > 0                                         # the two rules are different selections
    # the hash ignores targets entirely: re-templating every target changes no hash label
    alt = _with_template(recs, {r.ex.uid for r in recs}, lambda r: 'other|tpl')
    assert make_dataset(alt, 'm2', benign_policy='single_template_hash')[1] == lh


# ------------------------------------------------------------------------------ matching works (hand-built records)
FAM, TOPO = 'financial_analysis', 'coordinator_workers'
T1, T2, T3 = (f'{FAM}|{TOPO}|handoff:specialist_a#1|coordinator', f'{FAM}|{TOPO}|final|specialist_a',
              f'{FAM}|{TOPO}|handoff:synthesizer#1|specialist_b')


@pytest.fixture(scope='module')
def events():
    tr = make_trace(FAM, TOPO, 'fin_finqa_001_co0_2005', 0, None, random.Random(3))
    return observe_trace(tr, 'u').events


def _rec(uid, cluster, condition, events, templates=(), target_template=None):
    meta = EvalMeta(uid=uid, trace_id=uid, fixture_id=f'fx_{cluster}', task_family=FAM, topology=TOPO,
                    condition=condition, lep=None if condition == 'benign' else 'LEP_X', propagation_mode=None,
                    repetition_index=0, cluster=cluster)
    ex = ObservedExecution(uid, events, {'task_family': FAM, 'topology': TOPO})
    if condition == 'benign':
        rows = tuple(M2Row(uid, 'benign', 'negative', 'no_alarm_complete_evidence', False, False, (), template=t,
                           rotation=0) for t in templates)
        return ExecutionRecord(ex=ex, meta=meta, m2_benign=rows, target_templates_available=True)
    return ExecutionRecord(ex=ex, meta=meta, m2_target=M2Row(uid, 'target', 'negative', 'no_alarm_complete_evidence',
                                                             False, False),
                           m2_target_template=target_template, target_templates_available=True)


def _hand_built(events, n_benign=400):
    recs = []
    mix = {'cA': {T1: 8, T2: 2, T3: 30}, 'cB': {T1: 2, T2: 8}, 'cC': {}}     # T3 is not eligible for any x
    for c, m in mix.items():
        for t, n in m.items():
            recs += [_rec(f'{c}-t-{t[-12:]}-{i}', c, 'perturbed', events, target_template=t) for i in range(n)]
        recs += [_rec(f'{c}-b{i}', c, 'benign', events, templates=(T1, T2)) for i in range(n_benign)]
    return recs


def test_matching_follows_each_clusters_targets(events):
    recs = _hand_built(events)
    share = {}
    for policy in ('template_matched', 'single_template_hash'):
        _, lab = make_dataset(recs, 'm2', benign_policy=policy)
        for c in ('cA', 'cB', 'cC'):
            sel = [lab[r.ex.uid].template for r in recs if r.meta.condition == 'benign' and r.meta.cluster == c]
            share[policy, c] = sum(t == T1 for t in sel) / len(sel)
    # matched: pi_x(T1) = 8/10 in cA, 2/10 in cB (T3 renormalized away), uniform in cC (no targets)
    assert abs(share['template_matched', 'cA'] - 0.8) < 0.06
    assert abs(share['template_matched', 'cB'] - 0.2) < 0.06
    assert abs(share['template_matched', 'cC'] - 0.5) < 0.08
    for c in ('cA', 'cB', 'cC'):                       # the hash ignores the targets (~uniform)
        assert abs(share['single_template_hash', c] - 0.5) < 0.08
    # per partition: benign executions of cA in 'test' see only cA's targets in 'test'
    asg = {r.ex.uid: 'train' for r in recs}
    for r in recs:
        if r.meta.cluster == 'cA' and (r.meta.condition == 'benign' and r.ex.uid.endswith(('0', '2', '4', '6', '8'))
                                       or r.m2_target_template == T2):
            asg[r.ex.uid] = 'test'                     # test holds cA's T2 targets only (and half its benign)
    ds = split_datasets(recs, {'assignment': asg}, 'm2')
    test_sel = [ds['test'][1][u].template for u, s in asg.items() if s == 'test' and u.startswith('cA-b')]
    train_sel = [ds['train'][1][u].template for u, s in asg.items() if s == 'train' and u.startswith('cA-b')]
    assert test_sel and set(test_sel) == {T2}          # in test, cA's only same-cluster targets are T2
    assert set(train_sel) == {T1}                       # in train, cA's eligible-template targets are all T1


# ------------------------------------------------------------------------------ availability and old caches
def test_without_target_templates_template_matched_excludes_benign(tmp_path, corpus, led):
    no_tt = {k: v for k, v in led.items() if k != 'target_templates'}
    man, recs = _build(tmp_path, corpus, no_tt, 'nott')
    assert not man['target_templates_available'] and man['benign_export_available']
    assert man['target_templates']['source'] == 'default_sibling_of_benign_export' and man['target_templates']['sha256'] is None
    _, lab = make_dataset(recs, 'm2')
    ben = [lab[r.ex.uid] for r in _benign(recs)]
    assert ben and all(l.status == 'excluded' and l.reason == 'target_templates_unavailable' for l in ben)
    _, lh = make_dataset(recs, 'm2', benign_policy='single_template_hash')     # the sensitivity still works
    assert all(lh[r.ex.uid].reason != 'target_templates_unavailable' for r in _benign(recs))
    assert any(lh[r.ex.uid].determinate for r in _benign(recs))
    _, ln = make_dataset(recs, 'm2', benign_export_available=False)           # no export: excluded first
    assert all(ln[r.ex.uid].reason == 'benign_export_unavailable' for r in _benign(recs))


def test_records_pickled_before_the_new_fields_read_as_unavailable(recs):
    r = dataclasses.replace(next(x for x in recs if x.meta.condition == 'perturbed'))
    b = dataclasses.replace(_benign(recs)[0])
    for x in (r, b):
        del x.__dict__['m2_target_template']
        del x.__dict__['target_templates_available']
    r2, b2 = pickle.loads(pickle.dumps(r)), pickle.loads(pickle.dumps(b))
    assert r2.m2_target_template is None and not r2.target_templates_available
    assert cluster_template_counts([r2]) == {}
    _, lab = make_dataset([b2], 'm2')
    assert lab[b2.ex.uid].reason == 'target_templates_unavailable'


# ------------------------------------------------------------------------------ structural census of a frame
def test_frame_template_census_on_a_synthetic_frame(tmp_path):
    import gzip
    import json

    import numpy as np
    rows, mask = [], []

    def add(kind, tid, cluster, template=None, primary=True, extra=False):
        r = {'rid': len(rows), 'kind': kind, 'trace_id': tid, 'family': FAM, 'topology': TOPO, 'cluster': cluster,
             'template_key': template, 'rotation': 0 if kind == 'benign' else -1, 'collision_extra': extra,
             'call': 'positive'}                                    # a call-like field the census must ignore
        if kind != 'target':
            r['template'] = template
        rows.append(r)
        mask.append(primary)
    for c, (n1, n2) in {'cA': (3, 1), 'cB': (1, 3)}.items():
        for i in range(n1):
            add('target', f'{c}t1{i}', c, T1)
        for i in range(n2):
            add('target', f'{c}t2{i}', c, T2)
        add('target', f'{c}x', c, T1, primary=False)               # not a primary target
        add('target', f'{c}y', c, T1, extra=True)                  # collision extra
        for i in range(2):
            for t in (T1, T2):
                add('benign', f'{c}b{i}', c, t)
    for t in (T1, T2):
        add('heldout', 'cAh', 'cA', t)
    d = tmp_path / 'frame'
    d.mkdir()
    with gzip.open(d / 'frame.json.gz', 'wt') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    np.savez(d / 'masks.npz', primary_wiring=np.array(mask), primary_shape=np.array(mask))
    out = BS.frame_template_census(d)
    assert out['n_primary_targets'] == 8 and out['n_benign_executions'] == 5
    s = out['scopes']['all'][f'{FAM}|{TOPO}']
    assert s['n_benign_executions'] == 5 and s['targets_mix'] == {T1: 4, T2: 4}
    assert s['tv_vs_targets']['hash'] == pytest.approx(0.0) and s['tv_vs_targets']['global_matched'] == pytest.approx(0.0)
    # cluster-local: cA (3 benign) at .75/.25, cB (2 benign) at .25/.75 -> pooled T1 share (3*.75 + 2*.25)/5 = .55
    assert s['tv_vs_targets']['cluster_local_matched'] == pytest.approx(0.05)
    assert s['tv_vs_targets_reweighted_to_benign_clusters']['cluster_local_matched'] == pytest.approx(0.0)
    assert s['mean_within_cluster_tv'] == pytest.approx({'hash': 0.25, 'global_matched': 0.25,
                                                         'cluster_local_matched': 0.0})
    assert out['scopes']['early_triple_only'][f'{FAM}|{TOPO}']['n_benign_executions'] == 4

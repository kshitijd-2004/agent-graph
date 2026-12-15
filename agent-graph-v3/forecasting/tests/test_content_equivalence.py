"""Semantic-information equivalence of the content-aware methods (docs/ENCODERS.md sec. 5).

Every content-aware method -- XGBoost (content group), Independent Cascade (content-aware),
R-GCN, DyGFormer, PropHunter -- must receive the SAME per-event semantic information:

* the same ContentEmbeddings object (one encoder id / store), resolved from ONE content config;
* the same per-event text (``ObservedEvent.content`` exactly as observed, nothing re-read);
* the same prefix-bounded event set at a cutoff t: events 0..t, nothing later;
* content-free configurations read no content at all.

A spy wraps the shared content object and records every ``event_matrix`` request.  Intrinsic
differences (pooled PCA features for the tabular methods, source-event PCA for IC, per-event
vectors through a learned projection for the neural methods) are documented, not equalized.
"""
import dataclasses
from pathlib import Path

import numpy as np
import pytest
import yaml

from forecasting.core.content import HashingContentEncoder
from forecasting.core.schema import ForecastDataset
from forecasting.features import encoders as E
from forecasting.scripts import train as T
from forecasting.synthetic import synthetic_corpus
from forecasting.tests.test_dygformer import SMALL as DYG_SMALL
from forecasting.tests.test_neural_trainer import make_ds
from forecasting.tests.test_prophunter import SMALL as PH_SMALL
from forecasting.tests.test_rgcn import SMALL as RGCN_SMALL

CFG = T.PKG / 'configs'

#: content-aware configuration file -> small overrides for a fast CPU fit
CONTENT_AWARE = {
    'xgboost_content': {'max_rounds': 20, 'early_stopping_rounds': 5, 'pca_dim': 4},
    'independent_cascade_content': {'content_dim': 4, 'max_iter': 30},
    'rgcn': dict(RGCN_SMALL, epochs=1),
    'dygformer': dict(DYG_SMALL, epochs=1),
    'prophunter': dict(PH_SMALL, epochs=1),
}
#: content-free configurations (must never call event_matrix)
CONTENT_FREE = {
    'xgboost': {'max_rounds': 10, 'early_stopping_rounds': 5},
    'independent_cascade': {'max_iter': 20},
    'structural': {},
    'telemetry_xgb': {'max_rounds': 10, 'early_stopping_rounds': 5},
    'telemetry_xgb_notime': {'max_rounds': 10, 'early_stopping_rounds': 5},
    'position_control': {'max_rounds': 10},
}
NEURAL = ('rgcn', 'dygformer', 'prophunter')


class SpyContent:
    """ContentEmbeddings wrapper recording every request; optional finite poisoning of rows."""

    def __init__(self, inner):
        self.inner = inner
        self.dim = inner.dim
        self.encoder_id = inner.encoder_id
        self.calls = []              # (uid, tuple of requested contents)
        self.poison_after = None     # rows with idx > poison_after get large random values

    def reset(self):
        self.calls = []

    def event_matrix(self, ex):
        self.calls.append((ex.uid, tuple(e.content for e in ex.events)))
        M = np.array(self.inner.event_matrix(ex), np.float32, copy=True)
        if self.poison_after is not None and len(M) > self.poison_after + 1:
            rng = np.random.default_rng(len(M))
            M[self.poison_after + 1:] = 1e3 * rng.standard_normal(M[self.poison_after + 1:].shape)
        return M

    def requested_positions(self, ex):
        """Union of event positions of ``ex`` requested so far (calls on any prefix/view of ex)."""
        full = [e.content for e in ex.events]
        pos = set()
        for uid, contents in self.calls:
            if uid != ex.uid:
                continue
            assert list(contents) == full[:len(contents)], 'a method requested texts that are not the observed contents'
            pos.update(range(len(contents)))
        return pos


def _config(name, small):
    method, flat, _ = T.load_method_config(CFG / f'{name}.yaml')
    c = {k: v for k, v in flat.items() if k != 'hpo'}
    c.update(small)
    return method, c


def _reuid(ds, tag):
    """Distinct uids per split (make_ds numbers executions from x0000 in every split)."""
    exs = [dataclasses.replace(ex, uid=f'{tag}{ex.uid}') for ex in ds.executions]
    inst = [dataclasses.replace(i, uid=f'{tag}{i.uid}') for i in ds.instances]
    return ForecastDataset(exs, inst)


@pytest.fixture(scope='module')
def data():
    c = synthetic_corpus(n_fixtures_per_family=1, seed=43, topologies=('branch_and_verify', 'coordinator_workers'))
    return (_reuid(make_ds(c[0::3]), 'tr'), _reuid(make_ds(c[1::3], seed=1), 'va'),
            _reuid(make_ds(c[2::3], seed=2), 'te'))


@pytest.fixture(scope='module')
def fitted(data):
    tr, va, _ = data
    T.import_all_methods()
    spy = SpyContent(HashingContentEncoder(16))
    out, fit_requests = {}, {}
    for name, small in {**CONTENT_AWARE, **CONTENT_FREE}.items():
        method, cfg = _config(name, small)
        spy.reset()
        m = T.B.REGISTRY[method](cfg, spy)
        m.fit(tr.model_view(), va.model_view())
        out[name] = m
        fit_requests[name] = list(spy.calls)
    spy.reset()
    return out, spy, fit_requests


def test_method_configs_resolve_to_the_shared_content_config():
    """No method config names an encoder or store: the ONE --content-config decides for all."""
    for name in list(CONTENT_AWARE) + list(CONTENT_FREE):
        text = (CFG / f'{name}.yaml').read_text()
        y = yaml.safe_load(text)
        flat = {**(y.get('model') or {}), **(y.get('trainer') or {})}
        assert not {'encoder', 'store', 'content_config', 'encoder_id'} & set(flat), name
    # content-aware flags
    assert yaml.safe_load((CFG / 'xgboost_content.yaml').read_text())['uses_content'] is True
    assert 'content' in yaml.safe_load((CFG / 'xgboost_content.yaml').read_text())['model']['groups']
    assert yaml.safe_load((CFG / 'independent_cascade_content.yaml').read_text())['model']['content'] is True
    for n in NEURAL:
        assert yaml.safe_load((CFG / f'{n}.yaml').read_text())['trainer']['content_mode'] == 'embed'
    # content-free twins
    assert 'content' not in yaml.safe_load((CFG / 'xgboost.yaml').read_text())['model']['groups']
    assert yaml.safe_load((CFG / 'independent_cascade.yaml').read_text())['model']['content'] is False


@pytest.mark.parametrize('content_cfg, embed_cfg', [
    ('qwen3_cached.yaml', 'qwen3_embedding_0.6b.yaml'),
    ('gte_modernbert_cached.yaml', 'gte_modernbert_base.yaml'),
])
def test_content_config_serves_the_store_written_by_the_embedding_job(content_cfg, embed_cfg):
    c = yaml.safe_load((CFG / 'content' / content_cfg).read_text())['content']
    j = yaml.safe_load((CFG / 'embed' / embed_cfg).read_text())
    assert c['kind'] == 'cached' and c.get('on_miss', 'raise') == 'raise'
    sc = E.get_spec(c['encoder'], **dict(c.get('overrides') or {}))
    sj = E.get_spec(j['encoder'], **dict(j.get('overrides') or {}))
    assert sc.encoder_id() == sj.encoder_id()
    assert Path(c['store']) == Path(j['store_root'])
    # both handoff views are collected, so the sender-view sensitivity is served by the same store
    assert {f['handoff_sender_view'] for f in j['content_flags']} == {'delivered_only', 'sender_and_delivered'}


def test_default_content_config_is_the_default_encoder():
    c = yaml.safe_load((CFG / 'content' / 'qwen3_cached.yaml').read_text())['content']
    s = E.get_spec(c['encoder'], **dict(c.get('overrides') or {}))
    assert s.encoder_id() == E.REGISTRY[E.DEFAULT_ENCODER].encoder_id()
    assert (s.max_tokens, s.truncation, s.head_frac, s.pooling, s.normalize, s.out_dim, s.prefix) == \
        (8192, 'head_tail', 0.5, 'last', True, 1024, '')


@pytest.mark.parametrize('content_cfg', ['qwen3_cached.yaml', 'gte_modernbert_cached.yaml'])
def test_shared_token_limit_is_explicit_in_both_config_files(content_cfg):
    """D4: the 8,192-token limit is set explicitly (``overrides.max_tokens``) in the content config AND
    in the embed config that writes its store, and both resolve to it (no reliance on registry defaults)."""
    embed_cfg = {'qwen3_cached.yaml': 'qwen3_embedding_0.6b.yaml', 'gte_modernbert_cached.yaml': 'gte_modernbert_base.yaml'}
    c = yaml.safe_load((CFG / 'content' / content_cfg).read_text())['content']
    j = yaml.safe_load((CFG / 'embed' / embed_cfg[content_cfg]).read_text())
    assert c['overrides'] == j['overrides'] == {'max_tokens': 8192} and E.SHARED_MAX_TOKENS == 8192
    for blk in (c, j):
        s = E.get_spec(blk['encoder'], **blk['overrides'])
        assert (s.max_tokens, s.truncation, s.head_frac) == (8192, 'head_tail', 0.5)
        assert '|t8192:head_tail0.50|' in s.encoder_id()


def test_every_content_aware_method_gets_the_one_shared_8192_representation(tmp_path):
    """D4: every content-aware method config (no method config names an encoder: the launchers pass
    ONE --content-config) is built with the same content object resolved from the shared content
    config: same encoder id, same 8,192 head+tail truncation, same store.  The launchers' default is
    that file (slurm/launch.sh CONTENT, scripts/pilot.py --content-config; read only here)."""
    import re
    shared = CFG / 'content' / 'qwen3_cached.yaml'
    launch = (T.PKG / 'slurm' / 'launch.sh').read_text()
    m = re.search(r'^CONTENT=\$\{CONTENT:-([^}]+)\}', launch, re.M)
    assert m and (T.PKG.parent / m.group(1)).resolve() == shared.resolve(), 'launch.sh default CONTENT'
    pilot = (T.PKG / 'scripts' / 'pilot.py').read_text()
    assert re.search(r"'--content-config', default=str\(PKG / 'configs' / 'content' / 'qwen3_cached.yaml'\)", pilot)
    blk = dict(yaml.safe_load(shared.read_text())['content'], store=str(tmp_path), in_memory=False)
    spec = E.get_spec(blk['encoder'], **blk['overrides'])
    E.EmbeddingStore.create(tmp_path, spec)                  # an (empty) store of the resolved encoder id
    content = E.build_content(blk)
    assert content.encoder_id == spec.encoder_id() and '|t8192:head_tail0.50|' in content.encoder_id
    T.import_all_methods()
    for name, small in CONTENT_AWARE.items():
        method, cfg = _config(name, small)
        if name in NEURAL:
            assert T._requires_content(CFG / f'{name}.yaml'), name   # train.py refuses to run it without a content config
        model = T.B.REGISTRY[method](cfg, content)
        assert model.uses_content and model.content is content, name
        f = getattr(model, 'featurizer', None)
        if f is not None:
            assert f.content is content and f.content_dim == spec.out_dim, name


def test_content_aware_methods_use_the_shared_object(fitted):
    models, spy, fit_requests = fitted
    for name in CONTENT_AWARE:
        assert models[name].uses_content, name
        assert models[name].content is spy, name
        assert fit_requests[name], f'{name} never requested content while fitting'
    for name in CONTENT_FREE:
        assert not getattr(models[name], 'uses_content', False), name
        assert not fit_requests[name], f'content-free {name} requested content'


def test_fit_requests_are_training_prefix_bounded(fitted, data):
    """While fitting, classical methods request contents up to each training execution's last
    training cutoff; the neural trainer currently requests whole training executions (rows after
    the cutoff are computed but never used: see the poisoning test).  Recorded as a finding."""
    models, spy, fit_requests = fitted
    tr, va, _ = data
    last = {**{u: max(c) for u, c in tr.cutoffs_by_uid().items()}, **{u: max(c) for u, c in va.cutoffs_by_uid().items()}}
    n_ev = {ex.uid: len(ex.events) for ex in list(tr.executions) + list(va.executions)}
    beyond = {}
    for name in CONTENT_AWARE:
        mx = {}
        for uid, contents in fit_requests[name]:
            mx[uid] = max(mx.get(uid, -1), len(contents) - 1)
        beyond[name] = any(mx[u] > last[u] for u in mx if u in last)
        assert all(mx[u] < n_ev[u] for u in mx)
    assert not beyond['xgboost_content'] and not beyond['independent_cascade_content']
    assert {n for n, b in beyond.items() if b} <= set(NEURAL)


def test_same_prefix_bounded_event_set_at_every_cutoff(fitted, data):
    """Scoring the prefix view at cutoff t: every content-aware method requests exactly the
    observed contents of events 0..t (the same set for all methods)."""
    models, spy, _ = fitted
    _, _, te = data
    for ex in te.executions[:3]:
        for t in (0, 3, len(ex.events) // 2, len(ex.events) - 2):
            sets = {}
            for name in CONTENT_AWARE:
                spy.reset()
                models[name].score_execution(ex.prefix(t), [t])
                sets[name] = spy.requested_positions(ex)
            assert all(s == set(range(t + 1)) for s in sets.values()), (t, {k: len(v) for k, v in sets.items()})


def test_future_content_is_never_used(fitted, data):
    """Scoring the FULL execution at cutoff t with the contents of events > t replaced by large
    random vectors leaves every score unchanged.  Classical methods do not even request them."""
    models, spy, _ = fitted
    _, _, te = data
    requests_beyond = set()
    for ex in te.executions[:3]:
        for t in (2, len(ex.events) // 2):
            for name in CONTENT_AWARE:
                spy.reset()
                spy.poison_after = None
                clean = np.asarray(models[name].score_execution(ex, [t]))
                if max(spy.requested_positions(ex)) > t:
                    requests_beyond.add(name)
                spy.poison_after = t
                try:
                    poisoned = np.asarray(models[name].score_execution(ex, [t]))
                finally:
                    spy.poison_after = None
                np.testing.assert_allclose(poisoned, clean, atol=1e-5, err_msg=f'{name} uses content after t={t}')
    assert requests_beyond <= set(NEURAL), requests_beyond


def test_prefix_content_reaches_every_content_aware_representation(fitted, data):
    """Poisoning the contents of events 0..t changes each method's content representation at t:
    pooled PCA features (XGBoost), source-event PCA (IC), per-event model inputs (neural)."""
    models, spy, _ = fitted
    _, _, te = data
    ex = te.executions[0]
    t = len(ex.events) // 2
    zeroed = SpyContent(HashingContentEncoder(16))
    zeroed.poison_after = -1                         # every row poisoned

    m = models['xgboost_content']
    a = m.extractor.transform(ex, [t], spy)
    b = m.extractor.transform(ex, [t], zeroed)
    sl = m.extractor.group_slices['content']
    assert not np.allclose(a[:, sl], b[:, sl], equal_nan=True)
    others = np.ones(a.shape[1], bool)
    others[sl] = False
    np.testing.assert_array_equal(a[:, others], b[:, others])            # only the content group moves

    ic = models['independent_cascade_content']
    za = ic._zc(ex.prefix(t))
    ic.content = zeroed
    try:
        zb = ic._zc(ex.prefix(t))
    finally:
        ic.content = spy
    assert za.shape == zb.shape and not np.allclose(za, zb)

    for name in NEURAL:
        nm = models[name]
        fa = nm.featurizer.transform(ex.prefix(t))
        nm.featurizer.content = zeroed
        try:
            fb = nm.featurizer.transform(ex.prefix(t))
            sb = nm.score_execution(ex.prefix(t), [t])
        finally:
            nm.featurizer.content = spy
        assert not np.allclose(fa.content, fb.content)
        np.testing.assert_array_equal(fa.scalars, fb.scalars)
        assert not np.allclose(nm.score_execution(ex.prefix(t), [t]), sb, atol=1e-7), name


def test_content_dimensions_differ_only_by_design(fitted):
    """Intrinsic differences (documented in docs/ENCODERS.md sec. 5): the tabular methods see a
    train-fit PCA of the shared vectors, the neural methods a learned projection of the full vector."""
    models, spy, _ = fitted
    xg = models['xgboost_content']
    assert xg.extractor.pca.state()['components'].shape[1] == spy.dim
    ic = models['independent_cascade_content']
    assert ic.pca.state()['components'].shape[1] == spy.dim
    for name in NEURAL:
        f = models[name].featurizer
        assert f.content is spy and f.content_dim == spy.dim and f.content_mode == 'embed'

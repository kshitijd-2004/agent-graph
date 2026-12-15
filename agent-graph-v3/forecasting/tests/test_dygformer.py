"""(F) DyGFormer baseline: official-implementation equivalence, cutoff-bounded retrieval, prefix
contract, privileged-metadata invariance, determinism, persistence, ablation switches, configs."""
import importlib
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from forecasting.core.content import HashingContentEncoder
from forecasting.core.graph import RELATIONS, interaction_stream
from forecasting.core.leakage import check_prefix_invariance, mutate_future
from forecasting.core.observe import eval_meta, observe_trace
from forecasting.core.schema import ForecastDataset, PredictionInstance
from forecasting.models.base import REGISTRY
from forecasting.models.dygformer import (DYGFORMER_DEFAULTS, DYGLIB_REVISION, DyGFormerCore,
                                          DyGFormerForecaster, NeighborCooccurrenceEncoder, SeqInputs,
                                          TemporalHistories, TimeEncoder, TransformerEncoder)
from forecasting.synthetic import privileged_variant, synthetic_corpus
from forecasting.training.hpo import NEURAL_N_TRIALS, sample_configs
from forecasting.training.neural import NEURAL_DEFAULTS

torch.set_num_threads(4)
CFG_DIR = Path(__file__).resolve().parents[1] / 'configs'
DYGLIB = Path(os.environ.get('AGENTPROP_DYGLIB', '/work/nvme/biha/kdhande_forecasting/official/DyGLib'))
SMALL = {'device': 'cpu', 'node_feat_dim': 24, 'edge_feat_dim': 8, 'time_feat_dim': 12,
         'channel_embedding_dim': 12, 'max_input_sequence_length': 8, 'patch_size': 2, 'num_layers': 1,
         'content_proj_dim': 8, 'cat_dim': 4}


def make_ds(traces, seed=0, stride=3):
    rng = random.Random(seed)
    exs, inst = [], []
    for k, tr in enumerate(traces):
        uid = f'x{k:04d}'
        ex = observe_trace(tr, uid)
        y = int(eval_meta(tr, uid).condition == 'perturbed' and rng.random() < .7)
        ts = list(range(0, len(ex.events) - 1, stride))
        exs.append(ex)
        inst += [PredictionInstance(uid, t, y, False, 'alarm' if y else 'neg_complete', weight=1 / len(ts)) for t in ts]
    return ForecastDataset(exs, inst)


@pytest.fixture(scope='module')
def data():
    c = synthetic_corpus(n_fixtures_per_family=1, seed=11, topologies=('branch_and_verify', 'coordinator_workers'))
    return make_ds(c[::3]), make_ds(c[1::3], seed=1), c


@pytest.fixture(scope='module')
def fitted(data):
    tr, va, _ = data
    m = DyGFormerForecaster({**SMALL, 'epochs': 2, 'patience': 5}, HashingContentEncoder(16))
    rep = m.fit(tr.model_view(), va.model_view())
    return m, rep


# ============================================================================ official DyGLib
def _collides(k):
    return k in ('models', 'utils') or k.startswith(('models.', 'utils.'))


@pytest.fixture(scope='module')
def dyglib():
    """Official DyGLib modules imported from the pinned clone (sys.path pointed at the clone for
    the duration of the import only; colliding top-level names are restored afterwards)."""
    if not (DYGLIB / 'models' / 'DyGFormer.py').exists():
        pytest.skip(f'DyGLib clone not found at {DYGLIB}')
    try:
        rev = subprocess.run(['git', '-C', str(DYGLIB), 'rev-parse', 'HEAD'], capture_output=True,
                             text=True, timeout=30).stdout.strip()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f'cannot read DyGLib revision: {exc}')
    if rev != DYGLIB_REVISION:
        pytest.skip(f'DyGLib clone at {rev}, expected pinned {DYGLIB_REVISION}')
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if _collides(k)}
    sys.path.insert(0, str(DYGLIB))
    try:
        mods = {n: importlib.import_module(n) for n in ('models.modules', 'models.DyGFormer', 'utils.utils', 'utils.DataLoader')}
    finally:
        sys.path.remove(str(DYGLIB))
        for k in [k for k in sys.modules if _collides(k)]:
            del sys.modules[k]
        sys.modules.update(saved)
    return mods


def _randomize(module, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)


def test_official_time_encoder(dyglib):
    off = dyglib['models.modules'].TimeEncoder(time_dim=20)
    ours = TimeEncoder(20)
    for k, v in off.state_dict().items():                  # identical deterministic initialization
        torch.testing.assert_close(ours.state_dict()[k], v, rtol=0, atol=0)
    assert ours.w.weight.requires_grad and off.w.weight.requires_grad   # trainable in DyGLib DyGFormer
    _randomize(off, 1)
    ours.load_state_dict(off.state_dict())
    dt = torch.rand(3, 7) * 1000
    torch.testing.assert_close(ours(dt), off(dt), rtol=0, atol=0)
    frozen = TimeEncoder(20, parameter_requires_grad=False)
    assert not frozen.w.weight.requires_grad


def test_official_cooccurrence(dyglib):
    rng = np.random.default_rng(0)
    B, Ls, Ld, d = 6, 10, 7, 9
    src = rng.integers(1, 6, (B, Ls))
    dst = rng.integers(1, 6, (B, Ld))
    for b in range(B):                                     # zero-padded tails of varying length
        src[b, rng.integers(2, Ls + 1):] = 0
        dst[b, rng.integers(1, Ld + 1):] = 0
    off = dyglib['models.DyGFormer'].NeighborCooccurrenceEncoder(neighbor_co_occurrence_feat_dim=d, device='cpu')
    _randomize(off, 2)
    ours = NeighborCooccurrenceEncoder(d)
    ours.load_state_dict(off.state_dict())
    oa, ob = off.count_nodes_appearances(src.copy(), dst.copy())
    ma, mb = ours.count_nodes_appearances(torch.as_tensor(src), torch.as_tensor(dst))
    torch.testing.assert_close(ma, oa, rtol=0, atol=0)
    torch.testing.assert_close(mb, ob, rtol=0, atol=0)
    fa, fb = off(src.copy(), dst.copy())
    ga, gb = ours(torch.as_tensor(src), torch.as_tensor(dst))
    torch.testing.assert_close(ga, fa, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(gb, fb, rtol=1e-6, atol=1e-6)


def test_official_transformer_encoder(dyglib):
    off = dyglib['models.DyGFormer'].TransformerEncoder(attention_dim=24, num_heads=2, dropout=0.1).eval()
    _randomize(off, 3)
    ours = TransformerEncoder(24, 2, 0.1).eval()
    ours.load_state_dict(off.state_dict())
    x = torch.randn(4, 9, 24)
    torch.testing.assert_close(ours(x), off(x), rtol=1e-5, atol=1e-6)


def _official_setup(dyglib, ex, dN=10, dE=6, dT=8, ce=6, P=2, L=8, layers=2):
    """Official DyGFormer on the execution's interaction stream; timestamps = event index."""
    b, batches = interaction_stream(ex)
    flat = [i for bt in batches for i in bt]
    src = np.asarray([i.src for i in flat]) + 1
    dst = np.asarray([i.dst for i in flat]) + 1
    ev = np.asarray([i.event_idx for i in flat], np.float64)
    eids = np.arange(1, len(flat) + 1)
    rng = np.random.default_rng(5)
    node_raw = rng.normal(size=(len(b.node_key) + 1, dN)).astype(np.float32)
    node_raw[0] = 0
    edge_raw = rng.normal(size=(len(flat) + 1, dE)).astype(np.float32)
    edge_raw[0] = 0
    Data = dyglib['utils.DataLoader'].Data
    data = Data(src_node_ids=src, dst_node_ids=dst, node_interact_times=ev, edge_ids=eids, labels=np.zeros(len(src)))
    sampler = dyglib['utils.utils'].get_neighbor_sampler(data, sample_neighbor_strategy='recent')
    off = dyglib['models.DyGFormer'].DyGFormer(node_raw_features=node_raw, edge_raw_features=edge_raw, neighbor_sampler=sampler,
                                               time_feat_dim=dT, channel_embedding_dim=ce, patch_size=P, num_layers=layers,
                                               num_heads=2, dropout=0.1, max_input_sequence_length=L, device='cpu').eval()
    _randomize(off, 4)
    ours = DyGFormerCore(dN, dE, dT, ce, P, layers, 2, 0.1, output_dim=dN).eval()
    ours.load_state_dict(off.state_dict(), strict=True)       # same parameter names and shapes
    hist = TemporalHistories(src - 1, dst - 1, np.asarray([i.rel for i in flat]), ev, ev.astype(np.int64), len(b.node_key))
    return b, off, ours, hist, node_raw, edge_raw


def test_official_patching(dyglib, data):
    _, va, _ = data
    _, off, ours, *_ = _official_setup(dyglib, va.executions[0], P=4, L=16)
    xs = [torch.randn(3, 16, d) for d in (10, 6, 8, 6)]
    for o, x in zip(off.get_patches(*xs, patch_size=4), xs):
        torch.testing.assert_close(ours.patches(x), o, rtol=0, atol=0)


def test_official_retrieval_and_end_to_end(dyglib, data):
    """Our retrieval (events <= t) equals DyGLib's (timestamps < t + 0.5 with timestamp = event
    index), padded identically; the core then reproduces DyGLib's src/dst embeddings."""
    _, va, _ = data
    ex = va.executions[1]
    L, P = 8, 2
    b, off, ours, hist, node_raw, edge_raw = _official_setup(dyglib, ex, P=P, L=L)
    ev_node = {k[1]: i for i, k in enumerate(b.node_key) if k[0] == 'event'}
    from forecasting.core.graph import actor_entity
    cut = np.arange(0, len(ex.events), 2)
    u = np.asarray([b.node_index[actor_entity(ex.events[t])] for t in cut])
    v = np.asarray([ev_node[t] for t in cut])
    qt = cut + 0.5
    # ---- retrieval / padding equivalence
    for nodes in (u, v):
        nb, eb, tb = off.neighbor_sampler.get_all_first_hop_neighbors(node_ids=nodes + 1, node_interact_times=qt)
        o_ids, o_eids, o_times = off.pad_sequences(node_ids=nodes + 1, node_interact_times=qt, nodes_neighbor_ids_list=nb,
                                                   nodes_edge_ids_list=eb, nodes_neighbor_times_list=tb,
                                                   patch_size=P, max_input_sequence_length=L)
        s = hist.sequences(nodes, cut, qt, L, width=o_ids.shape[1])
        np.testing.assert_array_equal(s.ids, o_ids)
        np.testing.assert_array_equal(s.iid + 1, o_eids)
        np.testing.assert_allclose(s.times.astype(np.float32), o_times, rtol=0, atol=0)
    # ---- end-to-end embeddings
    with torch.no_grad():
        oh_u, oh_v = off.compute_src_dst_node_temporal_embeddings(src_node_ids=u + 1, dst_node_ids=v + 1, node_interact_times=qt)
    sides = []
    for nodes in (u, v):
        nb, *_ = off.neighbor_sampler.get_all_first_hop_neighbors(node_ids=nodes + 1, node_interact_times=qt)
        w = min(max(len(x) for x in nb), L - 1) + 1
        w += (-w) % P
        s = hist.sequences(nodes, cut, qt, L, width=w)
        ids = torch.as_tensor(s.ids)
        sides.append(SeqInputs(ids, torch.as_tensor(node_raw)[ids], torch.as_tensor(edge_raw)[torch.as_tensor(s.iid + 1)],
                               torch.as_tensor((qt[:, None] - s.times).astype(np.float32))))
    with torch.no_grad():
        mh_u, mh_v = ours(*sides)
    torch.testing.assert_close(mh_u, oh_u, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mh_v, oh_v, rtol=1e-5, atol=1e-5)
    # 'fixed' padding = DyGLib output when the batch contains a saturated sequence: pad both sides to L
    s = hist.sequences(u, cut, qt, L)
    assert s.length.max() == L - 1                         # the actor side saturates in this batch
    ids = torch.as_tensor(s.ids)
    fu = SeqInputs(ids, torch.as_tensor(node_raw)[ids], torch.as_tensor(edge_raw)[torch.as_tensor(s.iid + 1)],
                   torch.as_tensor((qt[:, None] - s.times).astype(np.float32)))
    with torch.no_grad():
        fh_u, _ = ours(fu, sides[1])
    torch.testing.assert_close(fh_u, oh_u, rtol=1e-5, atol=1e-5)
    # ... and differs from it when the batch does not saturate (DyGLib's batch-dependence)
    early = cut < 4
    with torch.no_grad():
        oe_u, _ = off.compute_src_dst_node_temporal_embeddings(src_node_ids=u[early] + 1, dst_node_ids=v[early] + 1,
                                                               node_interact_times=qt[early])
    assert not torch.allclose(oe_u, oh_u[torch.as_tensor(early)], atol=1e-4)


# ============================================================================ retrieval bounds
def test_retrieval_cutoff_bounded_and_matches_bruteforce(data):
    _, va, _ = data
    L = 6
    for ex in va.executions[:4]:
        b, batches = interaction_stream(ex)
        hist = TemporalHistories.from_stream(b, batches)
        flat = [i for bt in batches for i in bt]
        N = len(b.node_key)
        for t in range(0, len(ex.events), 3):
            nodes = np.arange(N)
            s = hist.sequences(nodes, np.full(N, t), np.full(N, ex.events[t].t_rel), L)
            for n in range(N):
                got = [int(x) for x in s.iid[n] if x >= 0]
                assert all(flat[i].event_idx <= t for i in got)
                ref = [k for k, i in enumerate(flat) if i.event_idx <= t and n in (i.src, i.dst)][-(L - 1):]
                assert got == ref
                for j, i in enumerate(got):                 # neighbor = the other endpoint, direction bit
                    it = flat[i]
                    assert s.ids[n, j + 1] - 1 == (it.dst if it.src == n else it.src)
                    assert s.link[n, j + 1] == 1 + 2 * it.rel + (0 if it.src == n else 1)
            # a node first referenced after t has an empty history at t
            late = [n for n in range(N) if b.node_first_event[n] > t]
            assert all(s.length[n] == 0 for n in late)


def test_retrieval_ignores_future_mutation(data):
    _, va, _ = data
    ex = va.executions[2]
    for t in (3, 10, 20):
        mut = mutate_future(ex, t, seed=t)
        h1 = TemporalHistories.from_stream(*interaction_stream(ex))
        h2 = TemporalHistories.from_stream(*interaction_stream(mut))
        n = int(build_nodes_at(ex, t))
        a = h1.sequences(np.arange(n), np.full(n, t), np.zeros(n), 8)
        c = h2.sequences(np.arange(n), np.full(n, t), np.zeros(n), 8)
        for f in ('ids', 'link', 'times', 'iid', 'length'):
            np.testing.assert_array_equal(getattr(a, f), getattr(c, f))


def build_nodes_at(ex, t):
    from forecasting.core.graph import build_graph
    return build_graph(ex).num_nodes_at(t)


# ============================================================================ forecaster contract
def test_registered():
    assert REGISTRY['dygformer'] is DyGFormerForecaster


def test_fit_and_prefix_invariance(data, fitted):
    _, va, _ = data
    m, rep = fitted
    assert len(rep['history']) == 2 and np.isfinite(rep['best_val_selection_metric'])
    for ex in va.executions[:3]:
        check_prefix_invariance(m.score_execution, ex, list(range(0, len(ex.events) - 1, 2)), atol=1e-6)


def test_masked_padding_prefix_invariance(data):
    tr, va, _ = data
    m = DyGFormerForecaster({**SMALL, 'epochs': 1, 'padding': 'masked'}, HashingContentEncoder(16))
    m.fit(tr, va)
    ex = va.executions[0]
    check_prefix_invariance(m.score_execution, ex, list(range(0, len(ex.events) - 1, 3)), atol=1e-6)


def test_privileged_variant_same_scores(data, fitted):
    _, _, c = data
    m, _ = fitted
    for t in c[:5]:
        a = m.score_execution(observe_trace(t, 'u'), [2, 9, 17])
        b = m.score_execution(observe_trace(privileged_variant(t), 'u'), [2, 9, 17])
        np.testing.assert_array_equal(a, b)


def test_determinism(data):
    tr, va, _ = data
    ex = va.executions[0]
    s = []
    for _ in range(2):
        m = DyGFormerForecaster({**SMALL, 'epochs': 1, 'seed': 5}, HashingContentEncoder(16))
        m.fit(tr, va)
        s.append(m.score_execution(ex, [1, 6, 15]))
    np.testing.assert_array_equal(s[0], s[1])


def test_save_load_roundtrip(data, fitted, tmp_path):
    _, va, _ = data
    m, _ = fitted
    m.save(tmp_path / 'm')
    m2 = DyGFormerForecaster.load(tmp_path / 'm', HashingContentEncoder(16))
    ex = va.executions[1]
    np.testing.assert_allclose(m.score_execution(ex, [2, 5, 11]), m2.score_execution(ex, [2, 5, 11]), atol=1e-7)


def test_query_chunking_does_not_change_scores(data, fitted):
    _, va, _ = data
    m, _ = fitted
    ex = va.executions[2]
    cut = list(range(0, len(ex.events) - 1))
    full = m.score_execution(ex, cut)
    m.config['max_batch_queries'] = 5
    try:
        np.testing.assert_allclose(m.score_execution(ex, cut), full, atol=1e-6)
    finally:
        m.config['max_batch_queries'] = DYGFORMER_DEFAULTS['max_batch_queries']


# ============================================================================ ablation switches
def _module(data, **over):
    tr, _, _ = data
    m = DyGFormerForecaster({**SMALL, **over}, HashingContentEncoder(16))
    m.featurizer.fit(tr.executions)
    torch.manual_seed(0)
    return m, m.build_module().eval()


def test_ablation_parameter_counts_identical(data):
    base = sum(p.numel() for p in _module(data)[1].parameters())
    for over in ({'use_cooccurrence': False}, {'use_time_encoding': False}, {'relation_mode': 'untyped'},
                 {'content_mode': 'zero'}, {'telemetry_mode': 'zero'}, {'time_mode': 'zero'}, {'padding': 'masked'}):
        assert sum(p.numel() for p in _module(data, **over)[1].parameters()) == base, over


@pytest.mark.parametrize('switch,attr', [('use_cooccurrence', 'neighbor_co_occurrence_encoder'),
                                         ('use_time_encoding', 'time_encoder')])
def test_channel_ablation_removes_exactly_that_channel(data, switch, attr):
    """With the switch off, replacing the channel's encoder by random noise changes nothing; with
    it on, it does (the switch is not vacuous)."""
    _, va, _ = data
    ex = va.executions[0]
    cut = torch.as_tensor([3, 8, 14])
    for on in (True, False):
        m, mod = _module(data, **{switch: on})
        arr = m.featurizer.transform(ex)
        ref = m.forward_execution(mod, ex, arr, cut, torch.device('cpu')).detach()
        enc = getattr(mod.core, attr)
        orig = enc.forward

        def noisy(*a, _o=orig, **k):
            out = _o(*a, **k)
            return tuple(torch.randn_like(o) for o in out) if isinstance(out, tuple) else torch.randn_like(out)
        enc.forward = noisy
        got = m.forward_execution(mod, ex, arr, cut, torch.device('cpu')).detach()
        enc.forward = orig
        if on:
            assert not torch.allclose(got, ref)
        else:
            torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_relation_ablation_changes_only_link_types(data):
    _, va, _ = data
    ex = va.executions[3]
    m, _ = _module(data)
    arr = m.featurizer.transform(ex)
    hist, layout, t_rel = m.queries(ex, arr, len(ex.events) - 1)
    cut = np.arange(len(ex.events))
    typed = m.sequences(hist, layout, t_rel, cut)
    m.config['relation_mode'] = 'untyped'
    untyped = m.sequences(hist, layout, t_rel, cut)
    for a, b in zip(typed[:2], untyped[:2]):
        for f in ('ids', 'times', 'iid', 'length'):
            np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
        assert set(np.unique(b.link)) <= {0, 1, 2} and len(set(np.unique(a.link))) > 3
        np.testing.assert_array_equal(b.link == 0, a.link == 0)
        np.testing.assert_array_equal((b.link - 1) % 2, (a.link - 1) % 2)   # direction bit kept


def test_featurizer_ablations_zero_only_their_inputs(data):
    tr, va, _ = data
    ex = va.executions[0]
    full = _module(data)[0].featurizer.transform(ex)
    for over, field in (({'content_mode': 'zero'}, 'content'), ({'telemetry_mode': 'zero'}, 'scalars'),
                        ({'time_mode': 'zero'}, 'time')):
        z = _module(data, **over)[0].featurizer.transform(ex)
        for f in ('etype', 'role', 'tool', 'artifact', 'scalars', 'time', 'content', 't_rel', 'context'):
            a, b = getattr(full, f), getattr(z, f)
            if f == field or (field == 'time' and f == 't_rel'):
                assert a.shape == b.shape and not b.any() and a.any()
            else:
                np.testing.assert_array_equal(a, b)


# ============================================================================ configs
def test_config_and_hpo_space(data):
    from forecasting.models.classical_common import load_method_config
    cfg = yaml.safe_load((CFG_DIR / 'dygformer.yaml').read_text())
    method, flat, ablations = load_method_config(CFG_DIR / 'dygformer.yaml')   # shared loader
    assert method == cfg['method'] == 'dygformer' and ablations == cfg['ablations']
    flat.pop('hpo')
    assert set(cfg['trainer']) <= set(NEURAL_DEFAULTS) and set(cfg['model']) <= set(DYGFORMER_DEFAULTS)
    for name, over in cfg['ablations'].items():
        assert set(over) <= set(NEURAL_DEFAULTS) | set(DYGFORMER_DEFAULTS), name
    space = cfg['hpo']['space']
    trials = sample_configs(space, cfg['hpo']['n_trials'], cfg['hpo']['seed'])
    assert len(trials) == cfg['hpo']['n_trials'] == NEURAL_N_TRIALS == 8      # requirement 6: equal neural budget
    tr, _, _ = data
    counts = []
    for trial in trials:
        m = DyGFormerForecaster({**flat, **trial, 'device': 'cpu'}, HashingContentEncoder(16))
        m.featurizer.fit(tr.executions)
        counts.append(sum(p.numel() for p in m.build_module().parameters()))
    assert all(1e4 < c < 5e6 for c in counts)

"""(E) R-GCN baseline: PyG RGCNConv == paper eq. (2)-(4), prefix-only normalization (no degree
leakage), prefix contract, privileged-metadata invariance, determinism, persistence, ablation
switches, configs."""
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from forecasting.core.content import HashingContentEncoder
from forecasting.core.graph import REL_ID, RELATIONS, build_graph
from forecasting.core.leakage import check_prefix_invariance
from forecasting.core.observe import eval_meta, observe_trace
from forecasting.core.schema import ForecastDataset, PredictionInstance
from forecasting.models.base import REGISTRY
from forecasting.models.graph_inputs import event_tensors, node_layout
from forecasting.models.rgcn import (N_CONV_REL, N_REL, RGCN_DEFAULTS, RGCNForecaster, graph_arrays,
                                     per_relation_loop, prefix_batch)
from forecasting.synthetic import privileged_variant, synthetic_corpus
from forecasting.training.hpo import NEURAL_N_TRIALS, sample_configs
from forecasting.training.neural import NEURAL_DEFAULTS

torch.set_num_threads(4)
CFG_DIR = Path(__file__).resolve().parents[1] / 'configs'
SMALL = {'device': 'cpu', 'hidden_dim': 16, 'num_bases': 4, 'num_blocks': 4, 'cat_dim': 4,
         'content_proj_dim': 8, 'context_dim': 4}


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
    m = RGCNForecaster({**SMALL, 'epochs': 2, 'patience': 5}, HashingContentEncoder(16))
    rep = m.fit(tr.model_view(), va.model_view())
    return m, rep


# ============================================================================ layer fidelity
def _random_graph(seed, n=9, R=5, E=40):
    g = torch.Generator().manual_seed(seed)
    src = torch.randint(0, n, (E,), generator=g)
    dst = torch.randint(0, n - 1, (E,), generator=g)      # node n-1 has no incoming edge
    et = torch.randint(0, R, (E,), generator=g)
    ei = torch.stack([torch.cat([src, src[:3]]), torch.cat([dst, dst[:3]])])   # + duplicate (multi-)edges
    return torch.randn(n, 8, generator=g), ei, torch.cat([et, et[:3]]), R


def _paper_eq2(x, ei, et, R, W, W0, bias):
    """h_i' = sum_r sum_{j in N_i^r} (1/|N_i^r|) W_r h_j + W_0 h_i (+ b), written out with loops."""
    out = x @ W0 + bias
    for i in range(x.shape[0]):
        for r in range(R):
            js = [int(ei[0, e]) for e in range(ei.shape[1]) if int(et[e]) == r and int(ei[1, e]) == i]
            if js:
                out[i] = out[i] + sum(x[j] @ W[r] for j in js) / len(js)
    return out


@pytest.mark.parametrize('decomposition', ['none', 'basis', 'block'])
def test_pyg_rgcnconv_equals_paper_formula(decomposition):
    from torch_geometric.nn import RGCNConv
    x, ei, et, R = _random_graph(0)
    kw = {'num_bases': 3} if decomposition == 'basis' else {'num_blocks': 4} if decomposition == 'block' else {}
    conv = RGCNConv(8, 8, R, aggr='mean', root_weight=True, bias=True, **kw)
    with torch.no_grad():
        conv.bias.normal_()
        if decomposition == 'basis':        # eq. (3): W_r = sum_b a_rb V_b
            W = torch.stack([sum(conv.comp[r, b] * conv.weight[b] for b in range(3)) for r in range(R)])
        elif decomposition == 'block':      # eq. (4): W_r = diag(Q_1r, ..., Q_Br)
            W = torch.stack([torch.block_diag(*[conv.weight[r, b] for b in range(4)]) for r in range(R)])
        else:
            W = conv.weight
        ref = _paper_eq2(x, ei, et, R, W, conv.root, conv.bias)
        with per_relation_loop():
            got = conv(x, ei, et)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_segment_matmul_path_is_bypassed(monkeypatch):
    """With pyg_lib present PyG would take segment_matmul (normalized by total in-degree).
    per_relation_loop() forces the per-relation loop even when the backend flags request it."""
    import torch_geometric.backend
    import torch_geometric.typing
    from torch_geometric.nn import RGCNConv
    monkeypatch.setattr(torch_geometric.typing, 'WITH_SEGMM', True)
    monkeypatch.setattr(torch_geometric.backend, 'use_segment_matmul', True)
    x, ei, et, R = _random_graph(1)
    conv = RGCNConv(8, 8, R, aggr='mean')
    with torch.no_grad(), per_relation_loop():
        got = conv(x, ei, et)
        ref = _paper_eq2(x, ei, et, R, conv.weight, conv.root, conv.bias)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
    assert torch_geometric.backend.use_segment_matmul is True          # flag restored


def test_fast_rgcnconv_also_matches_formula():
    """FastRGCNConv is faithful too (per-relation normalization in its aggregate); it is not used
    only because it materializes one weight matrix per edge (memory)."""
    from torch_geometric.nn import FastRGCNConv
    x, ei, et, R = _random_graph(2)
    conv = FastRGCNConv(8, 8, R, aggr='mean')
    with torch.no_grad():
        ref = _paper_eq2(x, ei, et, R, conv.weight, conv.root, conv.bias)
        torch.testing.assert_close(conv(x, ei, et), ref, rtol=1e-5, atol=1e-5)
    # sanity: a total-in-degree mean (what the segment_matmul path computes) is NOT eq. (2)
    with torch.no_grad():
        deg = torch.bincount(ei[1], minlength=x.shape[0]).clamp(min=1).float()
        tot = x @ conv.root + conv.bias
        for e in range(ei.shape[1]):
            j, i, r = int(ei[0, e]), int(ei[1, e]), int(et[e])
            tot[i] = tot[i] + x[j] @ conv.weight[r] / deg[i]
        assert not torch.allclose(tot, ref, atol=1e-4)


# ============================================================================ prefix-only normalization
def _in_degree(src, dst, rel, n):
    """|N_i^r| for canonical (r) and inverse (r + 13) relations."""
    deg = np.zeros((n, N_CONV_REL), np.int64)
    np.add.at(deg, (dst, rel), 1)
    np.add.at(deg, (src, rel + N_REL), 1)
    return deg


def test_normalization_constants_computed_on_prefix(data):
    tr, va, _ = data
    m = RGCNForecaster(SMALL, HashingContentEncoder(16))
    m.featurizer.fit(tr.executions)
    for ex in va.executions[:4]:
        T = len(ex.events)
        b = build_graph(ex)
        g, layout = graph_arrays(b), node_layout(b, ex, m.featurizer)
        cut = np.arange(0, T, 2)
        pb = prefix_batch(g, layout, cut)
        nn_ = np.bincount(pb.batch, minlength=len(cut))
        off = np.r_[0, np.cumsum(nn_)[:-1]]
        full = _in_degree(g.src, g.dst, g.rel, b.num_nodes_at(T - 1))
        leaked = False
        for k, t in enumerate(cut):
            s = build_graph(ex.prefix(int(t))).snapshot(int(t))
            assert nn_[k] == s.num_nodes
            in_blk = (pb.edge_index[1] >= off[k]) & (pb.edge_index[1] < off[k] + nn_[k])
            deg = np.zeros((nn_[k], N_CONV_REL), np.int64)
            np.add.at(deg, (pb.edge_index[1][in_blk] - off[k], pb.edge_type[in_blk]), 1)
            np.testing.assert_array_equal(deg, _in_degree(s.src, s.dst, s.rel, s.num_nodes))
            # every batched edge stays inside its block and was created at or before t
            assert ((pb.edge_index[0][in_blk] >= off[k]) & (pb.edge_index[0][in_blk] < off[k] + nn_[k])).all()
            leaked |= bool((deg != full[: nn_[k]]).any())
        assert leaked        # the full-graph degrees differ, so the check above is not vacuous


def test_batched_states_equal_standalone_prefix_states(data):
    """Final-layer node states of G_t inside the block-diagonal batch equal those computed on the
    graph built from events[0..t] alone, and differ from the full-graph states of the same nodes."""
    tr, va, _ = data
    m = RGCNForecaster(SMALL, HashingContentEncoder(16))
    m.featurizer.fit(tr.executions)
    torch.manual_seed(0)
    mod = m.build_module().eval()
    ex = va.executions[1]
    arr = m.featurizer.transform(ex)
    dev = torch.device('cpu')
    T = len(ex.events)
    cut = np.arange(0, T - 1, 3)
    g, layout, x0, _ = m.prepare(mod, ex, arr, int(cut.max()), dev)
    pb = prefix_batch(g, layout, cut)
    with torch.no_grad():
        H = mod.node_states(x0, pb)
        gF, layF, x0F, _ = m.prepare(mod, ex, arr, T - 1, dev)
        HF = mod.node_states(x0F, prefix_batch(gF, layF, np.asarray([T - 1])))
    differs = False
    for k, t in enumerate(cut):
        rows = torch.as_tensor(np.nonzero(pb.batch == k)[0])
        with torch.no_grad():
            g1, lay1, x01, _ = m.prepare(mod, ex.prefix(int(t)), arr, int(t), dev)
            H1 = mod.node_states(x01, prefix_batch(g1, lay1, np.asarray([t])))
        torch.testing.assert_close(H[rows], H1, rtol=1e-5, atol=1e-6)
        differs |= not torch.allclose(H1, HF[: len(H1)], atol=1e-5)
    assert differs


# ============================================================================ forecaster contract
def test_registered():
    assert REGISTRY['rgcn'] is RGCNForecaster


def test_fit_and_prefix_invariance(data, fitted):
    _, va, _ = data
    m, rep = fitted
    assert len(rep['history']) == 2 and np.isfinite(rep['best_val_selection_metric'])
    for ex in va.executions[:3]:
        check_prefix_invariance(m.score_execution, ex, list(range(0, len(ex.events) - 1, 2)), atol=1e-6)


@pytest.mark.parametrize('decomposition', ['block', 'none'])
def test_other_decompositions_prefix_invariance(data, decomposition):
    tr, va, _ = data
    m = RGCNForecaster({**SMALL, 'decomposition': decomposition}, HashingContentEncoder(16))
    m.featurizer.fit(tr.executions)
    torch.manual_seed(0)
    m.module = m.build_module()
    ex = va.executions[2]
    check_prefix_invariance(m.score_execution, ex, list(range(0, len(ex.events) - 1, 4)), atol=1e-6)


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
        m = RGCNForecaster({**SMALL, 'epochs': 1, 'seed': 5}, HashingContentEncoder(16))
        m.fit(tr, va)
        s.append(m.score_execution(ex, [1, 6, 15]))
    np.testing.assert_array_equal(s[0], s[1])


def test_save_load_roundtrip(data, fitted, tmp_path):
    _, va, _ = data
    m, _ = fitted
    m.save(tmp_path / 'm')
    m2 = RGCNForecaster.load(tmp_path / 'm', HashingContentEncoder(16))
    ex = va.executions[1]
    np.testing.assert_allclose(m.score_execution(ex, [2, 5, 11]), m2.score_execution(ex, [2, 5, 11]), atol=1e-7)


def test_chunking_does_not_change_scores(data, fitted):
    _, va, _ = data
    m, _ = fitted
    ex = va.executions[2]
    cut = list(range(0, len(ex.events) - 1))
    full = m.score_execution(ex, cut)
    m.config['max_batch_nodes'] = 60
    try:
        np.testing.assert_allclose(m.score_execution(ex, cut), full, atol=1e-6)
    finally:
        m.config['max_batch_nodes'] = RGCN_DEFAULTS['max_batch_nodes']


# ============================================================================ ablation switches
def _forecaster(data, **over):
    tr, _, _ = data
    m = RGCNForecaster({**SMALL, **over}, HashingContentEncoder(16))
    m.featurizer.fit(tr.executions)
    return m


def _nparams(m):
    return sum(p.numel() for p in m.build_module().parameters())


def test_ablation_parameter_counts_identical(data):
    base = _nparams(_forecaster(data))
    for over in ({'relation_mode': 'untyped'}, {'drop_dependency_edges': True}, {'content_mode': 'zero'},
                 {'telemetry_mode': 'zero'}, {'time_mode': 'zero'}):
        assert _nparams(_forecaster(data, **over)) == base, over


def test_structural_ablations_change_only_intended_edges(data):
    _, va, _ = data
    ex = va.executions[3]
    m = _forecaster(data)
    b = build_graph(ex)
    g, layout = graph_arrays(b), node_layout(b, ex, m.featurizer)
    cut = np.arange(0, len(ex.events), 2)
    typed = prefix_batch(g, layout, cut)
    untyped = prefix_batch(g, layout, cut, relation_mode='untyped')
    nodep = prefix_batch(g, layout, cut, drop_dependency_edges=True)
    dep = REL_ID['depends_on']
    # untyped: identical edges, relation collapsed to one canonical + one inverse type
    np.testing.assert_array_equal(untyped.edge_index, typed.edge_index)
    assert set(np.unique(untyped.edge_type)) == {0, N_REL}
    np.testing.assert_array_equal(untyped.edge_type >= N_REL, typed.edge_type >= N_REL)
    # no dependency edges: exactly the depends_on edges (both directions) removed, rest unchanged
    keep = (typed.edge_type != dep) & (typed.edge_type != dep + N_REL)
    assert (~keep).any()
    np.testing.assert_array_equal(nodep.edge_index, typed.edge_index[:, keep])
    np.testing.assert_array_equal(nodep.edge_type, typed.edge_type[keep])
    for a in (untyped, nodep):
        for f in ('gather', 'batch', 'last_event'):
            np.testing.assert_array_equal(getattr(a, f), getattr(typed, f))


def test_featurizer_ablations_zero_only_their_inputs(data):
    _, va, _ = data
    ex = va.executions[0]
    full = _forecaster(data).featurizer.transform(ex)
    for over, field in (({'content_mode': 'zero'}, 'content'), ({'telemetry_mode': 'zero'}, 'scalars'),
                        ({'time_mode': 'zero'}, 'time')):
        z = _forecaster(data, **over).featurizer.transform(ex)
        for f in ('etype', 'role', 'tool', 'artifact', 'scalars', 'time', 'content', 't_rel', 'context'):
            a, b = getattr(full, f), getattr(z, f)
            if f == field or (field == 'time' and f == 't_rel'):
                assert a.shape == b.shape and not b.any() and a.any()
            else:
                np.testing.assert_array_equal(a, b)


def test_node_inputs_prefix_safe(data):
    """Node input vectors of G_t are identical whether computed from the full execution or from
    events[0..t] (event rows and entity rows)."""
    _, va, _ = data
    m = _forecaster(data)
    torch.manual_seed(0)
    mod = m.build_module()
    ex = va.executions[1]
    T = len(ex.events)
    with torch.no_grad():
        bF = build_graph(ex)
        xF = mod.encoder.nodes(node_layout(bF, ex, m.featurizer), event_tensors(m.featurizer.transform(ex), T, torch.device('cpu')))
        for t in range(0, T, 5):
            p = ex.prefix(t)
            bt = build_graph(p)
            xt = mod.encoder.nodes(node_layout(bt, p, m.featurizer),
                                   event_tensors(m.featurizer.transform(p), t + 1, torch.device('cpu')))
            # equal up to BLAS row-blocking rounding (the leakage checks use the same 1e-6)
            torch.testing.assert_close(xt, xF[: bF.num_nodes_at(t)], rtol=0, atol=1e-6)


# ============================================================================ configs
def test_config_and_hpo_space(data):
    from forecasting.models.classical_common import load_method_config
    cfg = yaml.safe_load((CFG_DIR / 'rgcn.yaml').read_text())
    method, flat, ablations = load_method_config(CFG_DIR / 'rgcn.yaml')        # shared loader
    assert method == cfg['method'] == 'rgcn' and ablations == cfg['ablations']
    flat.pop('hpo')
    assert set(cfg['trainer']) <= set(NEURAL_DEFAULTS) and set(cfg['model']) <= set(RGCN_DEFAULTS)
    for name, over in cfg['ablations'].items():
        assert set(over) <= set(NEURAL_DEFAULTS) | set(RGCN_DEFAULTS), name
    trials = sample_configs(cfg['hpo']['space'], cfg['hpo']['n_trials'], cfg['hpo']['seed'])
    assert len(trials) == cfg['hpo']['n_trials'] == NEURAL_N_TRIALS == 8      # requirement 6: equal neural budget
    counts = [_nparams(_forecaster(data, **{**flat, **t, 'device': 'cpu'})) for t in trials]
    assert all(1e4 < c < 5e6 for c in counts)

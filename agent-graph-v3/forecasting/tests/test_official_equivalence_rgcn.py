"""Paper-formula equivalence of the R-GCN forward pass that is TRAINED.

No runnable official R-GCN exists in this environment: the authors' code is Keras/Theano
(tkipf/relational-gcn) and TensorFlow 1.4 (MichSchli/RelationPrediction) (docs/REFERENCES.md C2,
C3).  ``test_rgcn.py`` checks one PyG ``RGCNConv`` layer against eq. (2)-(4) on a random graph.
This file runs ``RGCNForecaster.forward_execution`` itself -- prefix graphs of
``core.graph.build_graph``, the shared ``NodeInputEncoder``, two PyG ``RGCNConv`` layers on the
block-diagonal batch of all cutoffs, ReLU, the readout and the head -- on a synthetic execution,
and an INDEPENDENT dense implementation of Schlichtkrull et al. (ESWC 2018) eq. (2) with basis
(eq. 3) or block-diagonal (eq. 4) weights, per-relation normalization 1/c_{i,r} = 1/|N_i^r| over
canonical and inverse relations (footnote 1), and the self-connection W_0, evaluated separately on
each prefix graph G_t built from ``events[0..t]`` alone (``build_graph(ex.prefix(t)).snapshot(t)``).
Weights are read from our PyG layers.  Compared: final-layer node states of every G_t, logits, and
every parameter gradient after one backward pass.

Conventions: multi-edges (an event naming the same artifact twice) are counted per edge in
|N_i^r| (PyG's mean over incoming edges of relation r, as in ``test_rgcn.py``); PyG's bias term is
kept (documented adaptation, docs/BASELINES_NEURAL.md section 1).
"""
import copy

import numpy as np
import pytest
import torch

from forecasting.core.content import HashingContentEncoder
from forecasting.core.graph import RELATIONS, build_graph
from forecasting.core.observe import observe_trace
from forecasting.models.graph_inputs import event_tensors, node_layout
from forecasting.models.rgcn import N_CONV_REL, RGCNForecaster
from forecasting.synthetic import synthetic_corpus

torch.set_num_threads(4)
CPU = torch.device('cpu')
NR = len(RELATIONS)
SMALL = {'device': 'cpu', 'hidden_dim': 16, 'num_bases': 4, 'num_blocks': 4, 'cat_dim': 4,
         'content_proj_dim': 8, 'context_dim': 4, 'num_layers': 2}
FWD_TOL = dict(rtol=1e-5, atol=1e-5)
GRAD_TOL = dict(rtol=1e-4, atol=1e-5)


@pytest.fixture(scope='module')
def setting():
    c = synthetic_corpus(n_fixtures_per_family=1, seed=11, topologies=('branch_and_verify', 'coordinator_workers'))
    train = [observe_trace(t, f'x{k:03d}') for k, t in enumerate(c[::2])]
    return train, observe_trace(c[10], 'q')


def relation_weights(conv, decomposition):
    """W_r (r = 0..25) of one PyG layer, from its parameters (x @ W_r convention)."""
    if decomposition == 'basis':                   # eq. (3): W_r = sum_b a_rb V_b
        return torch.einsum('rb,bio->rio', conv.comp, conv.weight)
    if decomposition == 'block':                   # eq. (4): W_r = diag(Q_1r, ..., Q_Br)
        return torch.stack([torch.block_diag(*conv.weight[r]) for r in range(conv.weight.shape[0])])
    return conv.weight


def paper_layer(h, src, dst, rel, W, W0, bias):
    """eq. (2): h_i' = sum_r sum_{j in N_i^r} W_r h_j / |N_i^r| + W_0 h_i (+ b), relations = 13
    canonical (j -> i along the edge) + 13 inverse (i -> j against it); dense per-relation means."""
    n = h.shape[0]
    out = h @ W0 + bias
    for r in range(N_CONV_REL):
        if r < NR:
            sel = rel == r
            j, i = src[sel], dst[sel]
        else:
            sel = rel == r - NR
            j, i = dst[sel], src[sel]
        if len(i) == 0:
            continue
        A = torch.zeros(n, n)
        A.index_put_((torch.as_tensor(i), torch.as_tensor(j)), torch.ones(len(i)), accumulate=True)
        deg = A.sum(1, keepdim=True)
        out = out + torch.where(deg > 0, A / deg.clamp(min=1), A) @ (h @ W[r])
    return out


def paper_forward(ref, m, ex, arr, cut, decomposition):
    """Per-cutoff: G_t from events[0..t] alone, two eq.-(2) layers with ReLU, readout, head."""
    logits, states = [], []
    ctx = ref.context(torch.as_tensor(arr.context))
    Ws = [relation_weights(conv, decomposition) for conv in ref.convs]
    for t in cut:
        pre = ex.prefix(int(t))
        g = build_graph(pre)
        s = g.snapshot(int(t))
        lay = node_layout(g, pre, m.featurizer)
        h = ref.encoder.nodes(lay, event_tensors(arr, int(t) + 1, CPU))
        for conv, W in zip(ref.convs, Ws):
            h = torch.relu(paper_layer(h, s.src, s.dst, s.rel, W, conv.root, conv.bias))
        states.append(h)
        z = torch.cat([h.mean(0), h.max(0).values, h[int(lay.event_node[int(t)])], ctx])
        logits.append(ref.head(z.unsqueeze(0)).squeeze())
    return torch.stack(logits), states


@pytest.mark.parametrize('decomposition', ['basis', 'block'])
def test_rgcn_forward_execution_equals_paper_formula_on_prefix_graphs(setting, decomposition):
    train, ex = setting
    m = RGCNForecaster({**SMALL, 'decomposition': decomposition}, HashingContentEncoder(16))
    m.featurizer.fit(train)
    torch.manual_seed(0)
    mod = m.build_module().eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in mod.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=g))
    m.module = mod
    ref = copy.deepcopy(mod)
    arr = m.featurizer.transform(ex)
    cut = np.arange(0, len(ex.events) - 1, 3)
    caps = []
    hk = mod.convs[-1].register_forward_hook(lambda _m, _i, out: caps.append(out))
    logits = m.forward_execution(mod, ex, arr, torch.as_tensor(cut), CPU)
    hk.remove()
    lo, states = paper_forward(ref, m, ex, arr, cut, decomposition)
    # ---- final-layer states of every block (block k = G_{cut[k]}) and logits
    H = torch.relu(caps[0])
    sizes = [len(s) for s in states]
    assert H.shape[0] == sum(sizes)
    for k, part in enumerate(torch.split(H, sizes)):
        torch.testing.assert_close(part, states[k], **FWD_TOL)
    torch.testing.assert_close(logits, lo, **FWD_TOL)
    # ---- non-vacuous: several relations, per-relation in-degrees > 1 (normalization matters)
    s = build_graph(ex).snapshot(int(cut[-1]))
    assert len(np.unique(s.rel)) >= 8
    deg = np.zeros((s.num_nodes, NR), np.int64)
    np.add.at(deg, (s.dst, s.rel), 1)
    assert deg.max() > 1
    # ---- gradients
    w = torch.linspace(-1.0, 1.5, len(cut))
    (logits * w).sum().backward()
    (lo * w).sum().backward()
    g_ref = dict(ref.named_parameters())
    n = 0
    for k, p in mod.named_parameters():
        if p.grad is None:
            continue
        assert g_ref[k].grad is not None, k
        torch.testing.assert_close(p.grad, g_ref[k].grad, **GRAD_TOL)
        n += 1
    assert n == sum(1 for _ in mod.parameters())                 # every parameter receives gradient


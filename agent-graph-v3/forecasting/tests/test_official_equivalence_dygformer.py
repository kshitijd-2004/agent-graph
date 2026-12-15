"""Official-code equivalence of the DyGFormer forward pass that is TRAINED.

``test_dygformer.py`` compares DyGLib's modules with ours on random raw features (timestamps =
event index).  This file runs ``DyGFormerForecaster.forward_execution`` itself -- the
``core.graph.interaction_stream`` histories (``TemporalHistories``), the shared
``NodeInputEncoder``, the (relation, direction) link embedding, the real relative clock, the query
pair, the ported DyGFormer core and the ``pair_pool`` readout -- on a synthetic execution, and the
OFFICIAL ``DyGFormer.compute_src_dst_node_temporal_embeddings`` (github.com/yule-BUAA/DyGLib @
3aacc36, with its own ``NeighborSampler`` ('recent'), ``pad_sequences``, co-occurrence encoder,
time encoder, patching, Transformer stack and output pooling, imported from the pinned clone) on
the same interaction stream, called on several consecutive query batches.  Compared: the source
and destination embeddings, the logits, and every parameter gradient after one backward pass.

Mapping of conventions (documented adaptations; docs/BASELINES_NEURAL.md section 2):
  * node ids: ours 0..N-1 -> official 1..N (0 = padding); edge id k+1 = interaction k;
  * visibility of events <= t: DyGLib returns interactions strictly before the query time, so the
    official query time is the next float64 after t_rel(e_t).  Event times are multiples of 0.25 s,
    so every time difference rounds to the same float32 value on both sides;
  * padding: ours pads every sequence to L ('fixed'); DyGLib pads to the longest sequence of the
    batch.  Each official batch gets one extra query on a node whose history is saturated at the
    batch's latest time (output discarded), so DyGLib's batch maximum is L on both sides;
  * link features: DyGLib uses one feature row per interaction for both endpoints; our link
    embedding depends on the direction w.r.t. the history owner.  The two direction rows of each
    relation are tied here (the untied lookup is covered by
    ``test_dygformer.py::test_retrieval_cutoff_bounded_and_matches_bruteforce``);
  * DyGLib takes fixed numpy features; its tables are replaced by tensors computed by a COPY of our
    encoder and link embedding, and the readout of our head is applied to the official embeddings
    (no official counterpart).  Gradients of the copy are compared with ours.
"""
import copy
import dataclasses
import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from forecasting.core.content import HashingContentEncoder
from forecasting.core.graph import interaction_stream
from forecasting.core.observe import observe_trace
from forecasting.core.schema import ObservedExecution
from forecasting.models.dygformer import DYGLIB_REVISION, DyGFormerForecaster
from forecasting.models.graph_inputs import event_tensors
from forecasting.synthetic import synthetic_corpus

torch.set_num_threads(4)
DYGLIB = Path(os.environ.get('AGENTPROP_DYGLIB', '/work/nvme/biha/kdhande_forecasting/official/DyGLib'))
CPU = torch.device('cpu')
SMALL = {'device': 'cpu', 'node_feat_dim': 24, 'edge_feat_dim': 8, 'time_feat_dim': 12,
         'channel_embedding_dim': 12, 'max_input_sequence_length': 8, 'patch_size': 2, 'num_layers': 2,
         'content_proj_dim': 8, 'cat_dim': 4, 'context_dim': 4}
FWD_TOL = dict(rtol=1e-5, atol=1e-5)
GRAD_TOL = dict(rtol=1e-4, atol=1e-5)


def _collides(k):
    return k in ('models', 'utils') or k.startswith(('models.', 'utils.'))


@pytest.fixture(scope='module')
def dyglib():
    if not (DYGLIB / 'models' / 'DyGFormer.py').exists():
        pytest.skip(f'DyGLib clone not found at {DYGLIB}')
    rev = subprocess.run(['git', '-C', str(DYGLIB), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                         timeout=30).stdout.strip()
    assert rev == DYGLIB_REVISION, f'DyGLib clone at {rev!r}, expected {DYGLIB_REVISION}'
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if _collides(k)}
    sys.path.insert(0, str(DYGLIB))
    try:
        mods = {n: importlib.import_module(n) for n in ('models.DyGFormer', 'utils.utils', 'utils.DataLoader')}
    finally:
        sys.path.remove(str(DYGLIB))
        for k in [k for k in sys.modules if _collides(k)]:
            del sys.modules[k]
        sys.modules.update(saved)
    return mods


@pytest.fixture(scope='module')
def setting():
    c = synthetic_corpus(n_fixtures_per_family=1, seed=11, topologies=('branch_and_verify', 'coordinator_workers'))
    train = [observe_trace(t, f'x{k:03d}') for k, t in enumerate(c[::2])]
    ex = observe_trace(c[10], 'q')
    t = 0.25 * np.cumsum(np.random.RandomState(0).randint(1, 13, len(ex.events)))
    ex = ObservedExecution(ex.uid, tuple(dataclasses.replace(e, t_rel=float(x)) for e, x in zip(ex.events, t)),
                           ex.context)
    return train, ex


def build(train, cfg):
    m = DyGFormerForecaster({**SMALL, **cfg}, HashingContentEncoder(16))
    m.featurizer.fit(train)
    torch.manual_seed(0)
    mod = m.build_module().eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in mod.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=g))
        mod.link_embedding.weight[0] = 0                                    # padding row stays zero
        mod.core.time_encoder.w.weight.copy_(torch.linspace(0.01, 1.0, SMALL['time_feat_dim']).unsqueeze(1))
        mod.link_embedding.weight[2::2] = mod.link_embedding.weight[1::2]   # tie direction rows
    m.module = mod
    return m


def official_forward(dyglib, m, ex, arr, cut, n_batches):
    mod, cfg = m.module, m.config
    ref = copy.deepcopy(mod)
    L, P = int(cfg['max_input_sequence_length']), int(cfg['patch_size'])
    tmax = int(cut.max())
    _, layout, t_rel = m.queries(ex, arr, tmax)
    _, batches = interaction_stream(ex.prefix(tmax))
    flat = [i for bt in batches for i in bt]
    src = np.asarray([i.src for i in flat]) + 1
    dst = np.asarray([i.dst for i in flat]) + 1
    ev = np.asarray([i.event_idx for i in flat])
    rel = torch.as_tensor([i.rel for i in flat] if cfg['relation_mode'] == 'typed' else [0] * len(flat))
    a = event_tensors(arr, tmax + 1, CPU)
    x = ref.encoder.nodes(layout, a)
    node_tab = torch.cat([x.new_zeros(1, x.shape[1]), x])
    edge_tab = torch.cat([x.new_zeros(1, int(cfg['edge_feat_dim'])), ref.link_embedding.weight[1 + 2 * rel]])
    Data = dyglib['utils.DataLoader'].Data
    data = Data(src_node_ids=src, dst_node_ids=dst, node_interact_times=t_rel[ev], edge_ids=np.arange(1, len(flat) + 1),
                labels=np.zeros(len(flat)))
    sampler = dyglib['utils.utils'].get_neighbor_sampler(data, sample_neighbor_strategy='recent')
    off = dyglib['models.DyGFormer'].DyGFormer(
        node_raw_features=np.zeros((len(node_tab), x.shape[1]), np.float32),
        edge_raw_features=np.zeros((len(flat) + 1, int(cfg['edge_feat_dim'])), np.float32),
        neighbor_sampler=sampler, time_feat_dim=int(cfg['time_feat_dim']),
        channel_embedding_dim=int(cfg['channel_embedding_dim']), patch_size=P, num_layers=int(cfg['num_layers']),
        num_heads=int(cfg['num_heads']), dropout=float(cfg['dropout']), max_input_sequence_length=L,
        device='cpu').eval()
    off.load_state_dict(mod.core.state_dict(), strict=True)               # identical parameter names
    off.node_raw_features, off.edge_raw_features = node_tab, edge_tab
    busy = int(np.argmax(np.bincount(np.concatenate([src, dst]))))       # saturated history (padding anchor)
    xe = x[torch.as_tensor(layout.event_node)]
    cm = torch.cumsum(xe, 0) / torch.arange(1, len(xe) + 1, dtype=xe.dtype).unsqueeze(1)
    ctx = ref.context(a['context'])
    hu, hv, logits = [], [], []
    for chunk in np.array_split(np.arange(len(cut)), n_batches):
        c = cut[chunk]
        qt = np.nextafter(t_rel[c], np.inf)
        anchor_t = np.nextafter(t_rel[c.max()], np.inf)
        assert (data.node_interact_times[(src == busy) | (dst == busy)] < anchor_t).sum() >= L - 1
        u = np.r_[layout.actor_node[c] + 1, busy]
        v = np.r_[layout.event_node[c] + 1, busy]
        ou, ov = off.compute_src_dst_node_temporal_embeddings(src_node_ids=u, dst_node_ids=v,
                                                              node_interact_times=np.r_[qt, anchor_t])
        ou, ov = ou[:-1], ov[:-1]
        hu.append(ou)
        hv.append(ov)
        logits.append(ref.head(torch.cat([ou, ov, cm[torch.as_tensor(c)], ctx.expand(len(c), -1)], -1)).squeeze(-1))
    return off, ref, torch.cat(hu), torch.cat(hv), torch.cat(logits)


@pytest.mark.parametrize('extra', [{}, {'num_layers': 1, 'patch_size': 4, 'relation_mode': 'untyped'}],
                         ids=['default_L8_P2_2layers', 'untyped_P4_1layer'])
def test_dygformer_forward_execution_equals_official_dyglib(dyglib, setting, extra):
    train, ex = setting
    m = build(train, extra)
    cut = np.arange(0, len(ex.events) - 1)
    arr = m.featurizer.transform(ex)
    caps = []
    h = m.module.core.register_forward_hook(lambda _m, _i, out: caps.append(out))
    logits = m.forward_execution(m.module, ex, arr, torch.as_tensor(cut), CPU)
    h.remove()
    assert len(caps) == 1
    mu, mv = caps[0]
    off, ref, ou, ov, lo = official_forward(dyglib, m, ex, arr, cut, n_batches=4)
    # ---- non-vacuous: histories are truncated to L-1 and co-occurrence counts are nonzero
    hist, layout, t_rel = m.queries(ex, arr, int(cut.max()))
    su, sv, _ = m.sequences(hist, layout, t_rel, cut)
    L = int(m.config['max_input_sequence_length'])
    assert su.length.max() == L - 1 and sv.length.max() >= 2
    cu, cv = m.module.core.neighbor_co_occurrence_encoder.count_nodes_appearances(
        torch.as_tensor(su.ids), torch.as_tensor(sv.ids))
    assert (cu[..., 1] > 0).any() and (cv[..., 0] > 0).any()
    # ---- forward
    torch.testing.assert_close(mu, ou, **FWD_TOL)
    torch.testing.assert_close(mv, ov, **FWD_TOL)
    torch.testing.assert_close(logits, lo, **FWD_TOL)
    # ---- one backward pass, same loss
    w = torch.linspace(-1.0, 1.5, len(cut))
    (logits * w).sum().backward()
    (lo * w).sum().backward()
    g_ours = {k: p.grad for k, p in m.module.named_parameters() if p.grad is not None}
    checked = set()
    for k, p in off.named_parameters():                       # official DyGFormer parameters
        assert p.grad is not None and p.grad.abs().sum() > 0, k
        torch.testing.assert_close(g_ours['core.' + k], p.grad, **GRAD_TOL)
        checked.add('core.' + k)
    g_ref = {k: p.grad for k, p in ref.named_parameters() if p.grad is not None}
    for k, g in g_ours.items():                              # encoder / link embedding / head / context
        if k in checked:
            continue
        if k == 'link_embedding.weight':
            torch.testing.assert_close(g[1::2] + g[2::2], g_ref[k][1::2], **GRAD_TOL)   # tied direction rows
            assert g_ref[k][2::2].abs().sum() == 0
        else:
            torch.testing.assert_close(g, g_ref[k], **GRAD_TOL)
        checked.add(k)
    assert checked == set(g_ours)
    assert any(k.startswith('core.transformers.') for k in checked) and 'encoder.event_in.weight' in checked

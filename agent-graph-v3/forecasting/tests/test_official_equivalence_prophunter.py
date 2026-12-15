"""Official-code equivalence of the PropHunter forward pass that is TRAINED.

``test_prophunter.py`` compares isolated TGN pieces with the official code and runs our recurrence /
embedding functions on a random interaction list.  This file instead runs PropHunter's own module
-- ``PropHunterNet.forward_plans`` on ``PropHunter.plan`` (``core.graph.interaction_stream`` star
expansion, ``models/graph_inputs.NodeInputEncoder``, the [TGN] recurrence and graph-attention
embedding, the [FORECAST] readout) -- on a synthetic execution in the real schema, and the OFFICIAL
TGN class (github.com/twitter-research/tgn @ d55bbe6, ``model/tgn.py::TGN`` with its own Memory,
message aggregator, message function, GRU memory updater, ``GraphAttentionEmbedding`` and
``NeighborFinder``, imported from the pinned clone) on the same interaction stream.  Weights are
copied from our module.  Compared: memory states after every cutoff batch, the temporal
embeddings of every readout node, the logits, the gradient of the loss w.r.t. every memory
snapshot, and every parameter gradient after one backward pass.

Mapping of conventions (all documented adaptations; docs/PROPHUNTER_SPEC.md sections 1, 6, 7):
  * node ids: ours 0..N-1 -> official 1..N (official node 0 and edge 0 are padding);
  * one official batch = the interactions of one event, in ``interaction_stream`` order;
  * memory read at cutoff s AFTER batch s [FORECAST]: the official model stores the raw messages of
    batch s (``memory_update_at_start=True``); they are applied with the official
    ``TGN.update_memory`` before the cutoff-s query.  Memory is never detached, so gradients flow
    through the whole in-execution recurrence, as in PropHunter (spec section 7; official training
    instead detaches after every backward: ``backprop_every``);
  * neighbours with event index <= s [FORECAST]: the official ``NeighborFinder`` returns
    interactions strictly before the query time, so the official query time is the next float64
    after t_s.  Event times are multiples of 0.25 s, so every time difference rounds to the same
    float32 value on both sides (the official code subtracts in float64 and casts);
  * edge features [HET]: the official message function and attention use ONE feature per
    interaction for both endpoints; PropHunter's [rho(r, direction); v_event] depends on the
    direction.  The two direction rows of rho are tied here, which makes the two conventions
    coincide (the untied lookup is covered by
    ``test_prophunter.py::test_incremental_memory_equals_naive_rebuild``);
  * the official model takes fixed numpy node / edge features; its tables are replaced by tensors
    computed by a COPY of our input encoder and relation embedding, and the readout of our head is
    applied to the official embeddings (no official counterpart).  Gradients of the copy are
    compared with ours.

Known paper-vs-official-code difference (not an adaptation of ours): the paper applies the message
function before aggregation (Rossi et al. 2020, eqs. 1 and 3; Algorithm 1 lines 5-6), the official
code after it (``TGN.update_memory`` / ``get_updated_memory``: aggregate raw messages, then
``compute_message``).  The two orders coincide for the identity message function and for the
``last`` aggregator; they differ only for ``mean`` + ``mlp``
(``test_mean_aggregator_with_mlp_message_follows_paper_order``), the cell dropped by author decision
D5 (2026-12-03; PropHunter refuses it).  The end-to-end comparison below covers EVERY remaining
cell: (last, identity), (mean, identity), (last, mlp).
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
from forecasting.models.graph_inputs import event_tensors
from forecasting.models.prophunter import MLPMessageFunction, PropHunter, aggregate_messages
from forecasting.synthetic import synthetic_corpus

torch.set_num_threads(4)

OFFICIAL_TGN = Path(os.environ.get('OFFICIAL_TGN', '/work/nvme/biha/kdhande_forecasting/official/tgn'))
OFFICIAL_REV = 'd55bbe678acabb9fc3879c408fd1f2e15919667c'
SMALL = {'hidden_dim': 16, 'cat_dim': 4, 'content_proj_dim': 8, 'rel_dim': 4, 'context_dim': 4, 'device': 'cpu'}
CPU = torch.device('cpu')
FWD_TOL = dict(rtol=1e-5, atol=2e-5)          # forward values (float32, 57 recurrent steps)
GRAD_TOL = dict(rtol=1e-4, atol=1e-5)         # gradients


@pytest.fixture(scope='module')
def tgn():
    """Official TGN modules imported from the pinned clone by explicit path, isolated in
    sys.modules (its top-level package names 'utils', 'model', 'modules' are generic)."""
    if not (OFFICIAL_TGN / 'model' / 'tgn.py').exists():
        pytest.skip(f'official TGN clone not found at {OFFICIAL_TGN}')
    rev = subprocess.run(['git', '-C', str(OFFICIAL_TGN), 'rev-parse', 'HEAD'], capture_output=True,
                         text=True, timeout=30).stdout.strip()
    assert rev == OFFICIAL_REV, f'official TGN clone at {rev!r}, expected {OFFICIAL_REV}'
    names = ('utils', 'model', 'modules')
    saved = {k: v for k, v in sys.modules.items() if k.split('.')[0] in names}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(OFFICIAL_TGN))
    try:
        mods = {n: importlib.import_module(n) for n in (
            'model.tgn', 'modules.message_aggregator', 'modules.message_function', 'utils.utils')}
    finally:
        sys.path.remove(str(OFFICIAL_TGN))
        for k in [k for k in sys.modules if k.split('.')[0] in names]:
            del sys.modules[k]
        sys.modules.update(saved)
    return mods


@pytest.fixture(scope='module')
def setting():
    """Training executions (featurizer vocabularies / standardization only) and one 58-event
    coordinator-workers execution whose clock is replaced by float32-exact, strictly increasing
    times (multiples of 0.25 s)."""
    c = synthetic_corpus(n_fixtures_per_family=1, seed=11, topologies=('branch_and_verify', 'coordinator_workers'))
    train = [observe_trace(t, f'x{k:03d}') for k, t in enumerate(c[::2])]
    ex = observe_trace(c[10], 'q')
    t = 0.25 * np.cumsum(np.random.RandomState(0).randint(1, 13, len(ex.events)))
    ex = ObservedExecution(ex.uid, tuple(dataclasses.replace(e, t_rel=float(x)) for e, x in zip(ex.events, t)),
                           ex.context)
    return train, ex


def build(train, cfg):
    """PropHunter with a fitted featurizer and non-default weights everywhere (biases nonzero,
    time-encoder frequencies that resolve the 0.25-100 s gaps), direction rows of rho tied."""
    m = PropHunter({**SMALL, **cfg}, HashingContentEncoder(16))
    m.featurizer.fit(train)
    torch.manual_seed(0)
    net = m.build_module().eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=g))
        net.time_encoder.w.weight.copy_(torch.linspace(0.01, 1.0, net.d_time).unsqueeze(1))
        net.rel_emb.weight[1::2] = net.rel_emb.weight[0::2]
    m.module = net
    return m


def ours_forward(m, ex, cut):
    arr = m.featurizer.transform(ex)
    plan = m.plan(ex, arr, cut)
    out, st = m.module.forward_plans([plan], [arr], CPU, return_state=True)
    st['snapshots'].retain_grad()
    st['Z'].retain_grad()
    return arr, plan, out[0], st


def official_forward(tgn, m, ex, arr, plan, st):
    """The official TGN driven over the same stream; readout of a copy of our head on its embeddings."""
    net, cfg = m.module, m.config
    ref = copy.deepcopy(net)                                  # [HET] inputs / [FORECAST] head
    d, N, S = net.d, plan.n_nodes, plan.n_steps - 1
    L, K = int(cfg['n_layers']), int(cfg['n_neighbors'])
    t = plan.t
    _, batches = interaction_stream(ex.prefix(S))
    ints = [(it.src, it.dst, it.rel, s) for s, bt in enumerate(batches) for it in bt]
    V = ref.encoder.nodes(plan.layout, event_tensors(arr, S + 1, CPU))
    EV = V[torch.as_tensor(plan.layout.event_node)]
    EF = torch.cat([ref.rel_emb(torch.as_tensor([2 * r for _, _, r, _ in ints])),
                    EV[torch.as_tensor([s for *_, s in ints])]], -1)
    node_tab = torch.cat([V.new_zeros(1, d), V])
    edge_tab = torch.cat([EF.new_zeros(1, EF.shape[1]), EF])
    adj = [[] for _ in range(N + 1)]
    for k, (u, v, _, s) in enumerate(ints):
        adj[u + 1].append((v + 1, k + 1, float(t[s])))
        adj[v + 1].append((u + 1, k + 1, float(t[s])))
    msg_dim = int(cfg['message_dim'] or d) if cfg['message_function'] == 'mlp' else 100   # ignored for identity
    off = tgn['model.tgn'].TGN(
        tgn['utils.utils'].NeighborFinder(adj, uniform=False), np.zeros((N + 1, d), np.float32),
        np.zeros((len(ints) + 1, EF.shape[1]), np.float32), 'cpu', n_layers=L, n_heads=int(cfg['n_heads']),
        dropout=float(cfg['dropout']), use_memory=True, memory_update_at_start=True, message_dimension=msg_dim,
        memory_dimension=d, embedding_module_type='graph_attention', message_function=cfg['message_function'],
        aggregator_type=cfg['aggregator'], memory_updater_type='gru', n_neighbors=K).eval()
    off.time_encoder.load_state_dict(net.time_encoder.state_dict())
    off.memory_updater.memory_updater.load_state_dict(net.memory_updater.state_dict())
    if cfg['message_function'] == 'mlp':
        off.message_function.mlp.load_state_dict(net.message_function.mlp.state_dict())
    for l in range(L):
        off.embedding_module.attention_models[l].load_state_dict(net.attention_models[l].state_dict())
    off.node_raw_features = off.embedding_module.node_features = node_tab
    off.edge_raw_features = off.embedding_module.edge_features = edge_tab

    every = list(range(N + 1))
    step_of = np.asarray([s for *_, s in ints])
    rows = st['query_rows']
    qn = st['query_nodes']
    ctx = ref.context(torch.as_tensor(arr.context))
    mems, Z, logits = [], [], []
    off.memory.__init_memory__()
    ci = 0
    for s in range(S + 1):
        ks = np.flatnonzero(step_of == s)
        src = np.asarray([ints[k][0] + 1 for k in ks])
        dst = np.asarray([ints[k][1] + 1 for k in ks])
        off.compute_temporal_embeddings(src, dst, src, np.full(len(ks), t[s]), ks + 1, K)  # stores batch-s messages
        if ci < len(plan.cutoffs) and plan.cutoffs[ci] == s:
            off.update_memory(every, off.memory.messages)          # official update with pending messages
            off.memory.clear_messages(every)
            mem = off.memory.get_memory(every)
            mem.retain_grad()
            q = qn[rows == ci] + 1
            z = off.embedding_module.compute_embedding(memory=mem, source_nodes=q,
                                                       timestamps=np.full(len(q), np.nextafter(t[s], np.inf)),
                                                       n_layers=L, n_neighbors=K)
            z.retain_grad()
            ent = z[1:]
            pooled = [ent.mean(0), ent.max(0).values] if len(ent) else [z.new_zeros(d), z.new_zeros(d)]
            logits.append(ref.head(torch.cat(pooled + [z[0], ctx]).unsqueeze(0)).squeeze())
            mems.append(mem)
            Z.append(z)
            ci += 1
    assert ci == len(plan.cutoffs)
    return off, ref, mems, Z, torch.stack(logits)


def grads(module):
    return {k: p.grad.clone() for k, p in module.named_parameters() if p.grad is not None}


CONFIGS = {
    # default architecture (mean aggregator, identity message, 1 attention layer); K small so that
    # most-recent neighbour truncation is exercised
    'mean_identity_L1': {'aggregator': 'mean', 'message_function': 'identity', 'n_layers': 1, 'n_neighbors': 3},
    # official CLI default cell (last aggregator, identity message)
    'last_identity_L1': {'aggregator': 'last', 'message_function': 'identity', 'n_layers': 1, 'n_neighbors': 3},
    # last aggregator, MLP message function, 2 recursive attention layers
    'last_mlp_L2': {'aggregator': 'last', 'message_function': 'mlp', 'n_layers': 2, 'n_neighbors': 3},
}


def test_configs_cover_every_allowed_cell():
    """The end-to-end comparison covers every (aggregator, message function) cell PropHunter allows
    (D5 dropped mean + mlp; PropHunter refuses it)."""
    from forecasting.models.prophunter import ALLOWED_CELLS
    assert {(c['aggregator'], c['message_function']) for c in CONFIGS.values()} == set(ALLOWED_CELLS)
    with pytest.raises(ValueError, match='D5'):
        PropHunter({**SMALL, 'aggregator': 'mean', 'message_function': 'mlp'})


@pytest.mark.parametrize('name', sorted(CONFIGS))
def test_prophunter_module_equals_official_tgn_on_execution_stream(tgn, setting, name):
    train, ex = setting
    m = build(train, CONFIGS[name])
    cut = [0, 1, 4, 9, 16, 25, 31, 40, 48, len(ex.events) - 2]
    arr, plan, logits, st = ours_forward(m, ex, cut)
    off, ref, mems, Zs, lo = official_forward(tgn, m, ex, arr, plan, st)
    assert plan.n_steps == len(ex.events) - 1 and len(plan.cutoffs) == len(cut)
    # ---- non-vacuous: neighbourhoods are truncated (some node has > K entries) and memory is nonzero
    owners = np.bincount(plan.e_owner[plan.e_step <= cut[-1]], minlength=plan.n_nodes)
    assert owners.max() > int(m.config['n_neighbors'])
    # ---- forward: memory after every cutoff batch, embeddings of every readout node, logits
    for i in range(len(cut)):
        assert torch.count_nonzero(st['snapshots'][i]) > 0
        torch.testing.assert_close(st['snapshots'][i], mems[i][1:], **FWD_TOL)
    torch.testing.assert_close(st['Z'], torch.cat(Zs), **FWD_TOL)
    torch.testing.assert_close(logits, lo, **FWD_TOL)
    # ---- one backward pass with the same loss on both sides
    w = torch.linspace(-1.0, 1.5, len(cut))
    (logits * w).sum().backward()
    (lo * w).sum().backward()
    for i in range(len(cut)):                                     # dL / d memory snapshot (embedding path)
        torch.testing.assert_close(st['snapshots'].grad[i], mems[i].grad[1:], **GRAD_TOL)
    torch.testing.assert_close(st['Z'].grad, torch.cat([z.grad for z in Zs]), **GRAD_TOL)   # dL / d embeddings
    g_ours, g_ref = grads(m.module), grads(ref)
    pairs = [('time_encoder.', off.time_encoder), ('memory_updater.', off.memory_updater.memory_updater)]
    pairs += [(f'attention_models.{l}.', off.embedding_module.attention_models[l])
              for l in range(int(m.config['n_layers']))]
    if m.config['message_function'] == 'mlp':
        pairs.append(('message_function.mlp.', off.message_function.mlp))
    checked = set()
    for prefix, mod in pairs:                                     # [TGN] parameters vs official modules
        for k, p in mod.named_parameters():
            assert p.grad is not None and p.grad.abs().sum() > 0, prefix + k
            torch.testing.assert_close(g_ours[prefix + k], p.grad, **GRAD_TOL)
            checked.add(prefix + k)
    for k, g in g_ours.items():                                   # [HET]/[FORECAST] parameters vs the copy
        if k in checked:
            continue
        if k == 'rel_emb.weight':                                 # tied direction rows
            torch.testing.assert_close(g[0::2] + g[1::2], g_ref[k][0::2], **GRAD_TOL)
            assert g_ref[k][1::2].abs().sum() == 0
        else:
            torch.testing.assert_close(g, g_ref[k], **GRAD_TOL)
        checked.add(k)
    assert checked == {k for k, p in m.module.named_parameters() if p.grad is not None}
    assert 'memory_updater.weight_hh' in checked and 'encoder.event_in.weight' in checked


def test_mean_aggregator_with_mlp_message_follows_paper_order(tgn):
    """Why D5 dropped the (mean, mlp) cell: with mean + MLP the paper order (eqs. 1, 3; Algorithm 1
    lines 5-6: m = msg(m_raw), m_bar = agg(m)) and the official order (aggregate the RAW messages, then
    the message function; TGN.update_memory) differ.  The orders coincide for 'last' (and for the
    identity message function).  Kept as documentation of the dropped cell: PropHunter's own
    function pieces follow the paper; the forecaster refuses the cell."""
    torch.manual_seed(3)
    agg_mod = tgn['modules.message_aggregator']
    off_mlp = tgn['modules.message_function'].MLPMessageFunction(12, 5)
    ours_mlp = MLPMessageFunction(12, 5)
    ours_mlp.mlp.load_state_dict(off_mlp.mlp.state_dict())
    raw = torch.randn(4, 12)
    store = {7: [(raw[i], torch.tensor(1.0)) for i in range(4)]}
    pos, last = torch.zeros(4, dtype=torch.long), torch.tensor([3])
    with torch.no_grad():
        for mode, cls in (('mean', agg_mod.MeanMessageAggregator), ('last', agg_mod.LastMessageAggregator)):
            _, agg_raw, _ = cls('cpu').aggregate([7], store)
            official = off_mlp.compute_message(agg_raw)                      # msg(agg(raw))
            ours = aggregate_messages(ours_mlp(raw), pos, 1, last, mode)     # agg(msg(raw))
            paper = (off_mlp.compute_message(raw).mean(0, keepdim=True) if mode == 'mean'
                     else off_mlp.compute_message(raw[-1:]))
            torch.testing.assert_close(ours, paper, rtol=1e-6, atol=1e-6)
            if mode == 'mean':
                assert not torch.allclose(ours, official, atol=1e-4)
            else:
                torch.testing.assert_close(ours, official, rtol=1e-6, atol=1e-6)

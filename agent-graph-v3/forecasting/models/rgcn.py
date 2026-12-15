"""(E) R-GCN -- static relational graph baseline (Schlichtkrull et al., ESWC 2018, arXiv 1703.06103).

Layer (paper eq. 2), with the paper's per-relation normalization c_{i,r} = |N_i^r|:

    h_i^{(l+1)} = sigma( sum_{r in R} sum_{j in N_i^r} (1 / c_{i,r}) W_r^{(l)} h_j^{(l)} + W_0^{(l)} h_i^{(l)} )

R holds every relation of core.graph.RELATIONS in its canonical AND its inverse direction (paper
footnote 1), i.e. |R| = 2 x 13 = 26 relation weights plus the self-connection W_0 (27 transforms).
Parameter sharing: basis decomposition W_r = sum_b a_{rb} V_b (eq. 3, default) or block-diagonal
W_r = diag(Q_{1r}, ..., Q_{Br}) (eq. 4), or none.  The layer is PyG ``RGCNConv(aggr='mean',
root_weight=True)``; ``tests/test_rgcn.py`` checks it against a hand-written eq. 2/3/4.  One PyG
code path does NOT implement c_{i,r}: RGCNConv's ``segment_matmul`` path (taken when pyg_lib is
installed and a size heuristic fires; PyG 2.8 rgcn_conv.py, TODO "Re-weight according to edge type
degree for aggr=mean") averages over ALL incoming edges (c_i = sum_r |N_i^r|).  We force RGCNConv
onto its per-relation loop (:func:`per_relation_loop`).  ``FastRGCNConv`` is faithful (tested) but
materializes one weight matrix per edge (O(|E| d^2) memory), prohibitive for all-cutoff batches.

Forecasting adaptation (see docs/BASELINES_NEURAL.md)
  * graph   = prefix graph G_t of core.graph (event + entity nodes, 13 typed relations);
  * inputs  = shared EventFeaturizer rows (event nodes) / entity ids (entity nodes), including the
              standardized temporal scalars (log t_rel, log dt) -- the model is STATIC (no state
              carried across events), not time-blind;
  * readout = [mean-pool ; max-pool over all nodes of G_t ; h(latest event node e_t) ; context]
              -> MLP -> one logit per cutoff (graph-level binary classification instead of the
              paper's entity classification / DistMult link prediction).
Efficiency: the execution's graph is built once (up to the largest requested cutoff); the prefix
subgraphs of all cutoffs (nodes with first_event <= t = a prefix of the node-id range, edges with
event <= t = a prefix of the edge list) form one block-diagonal batch.  c_{i,r} is computed by the
mean aggregation INSIDE each block, i.e. on the prefix subgraph only (tested).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn

from ..core.content import ContentEmbeddings
from ..core.graph import REL_ID, RELATIONS, PrefixGraphBuilder, build_graph
from ..core.schema import ObservedExecution
from ..features.event_features import EventArrays
from ..training.neural import NeuralForecaster
from .base import register
from .graph_inputs import ContextEmbedding, NodeInputEncoder, NodeLayout, event_tensors, featurizer_dims, fp32_head, node_layout

N_REL = len(RELATIONS)                 # 13 canonical relations
N_CONV_REL = 2 * N_REL                 # + inverse directions (self-loop is RGCNConv's root weight)
DEPENDS_ON = REL_ID['depends_on']

RGCN_DEFAULTS: Dict[str, Any] = {
    'hidden_dim': 128, 'num_layers': 2, 'decomposition': 'basis', 'num_bases': 8, 'num_blocks': 8,
    'dropout': 0.1, 'cat_dim': 16, 'content_proj_dim': 64, 'context_dim': 8, 'use_context': True,
    'relation_mode': 'typed',            # 'typed' | 'untyped' (ablation: all 13 relations -> one)
    'drop_dependency_edges': False,      # ablation: remove depends_on edges (both directions)
    'max_batch_nodes': 200000,           # chunk the block-diagonal batch (memory bound only)
}


@contextlib.contextmanager
def per_relation_loop() -> Iterator[None]:
    """Force PyG RGCNConv onto its per-relation loop (exact c_{i,r} = |N_i^r| mean).  The
    segment_matmul fast path, taken when pyg_lib is installed, normalizes by the total in-degree."""
    import torch_geometric.backend as B
    old = B.use_segment_matmul
    B.use_segment_matmul = False
    try:
        yield
    finally:
        B.use_segment_matmul = old


@dataclass
class PrefixBatch:
    """Block-diagonal batch of the prefix subgraphs G_t for a list of cutoffs."""
    gather: np.ndarray        # [n] row of each batched node in the execution's node table
    batch: np.ndarray         # [n] graph (cutoff) index of each batched node
    edge_index: np.ndarray    # [2, m] batched node ids (forward edges, then inverse edges)
    edge_type: np.ndarray     # [m] conv relation id (r for canonical, r + 13 for inverse)
    last_event: np.ndarray    # [K] batched node id of the event node e_t
    n_graphs: int


@dataclass
class GraphArrays:
    """The execution's full edge list as arrays (built once per call)."""
    b: PrefixGraphBuilder
    src: np.ndarray
    dst: np.ndarray
    rel: np.ndarray


def graph_arrays(b: PrefixGraphBuilder) -> GraphArrays:
    E = b.edges
    return GraphArrays(b, np.fromiter((e.src for e in E), np.int64, len(E)),
                       np.fromiter((e.dst for e in E), np.int64, len(E)),
                       np.fromiter((e.rel for e in E), np.int64, len(E)))


def prefix_batch(g: GraphArrays, layout: NodeLayout, cutoffs: np.ndarray, relation_mode: str = 'typed',
                 drop_dependency_edges: bool = False) -> PrefixBatch:
    cutoffs = np.asarray(cutoffs, np.int64)
    K = len(cutoffs)
    nn_ = np.asarray([g.b.num_nodes_at(int(t)) for t in cutoffs], np.int64)
    ne = np.asarray([g.b.num_edges_at(int(t)) for t in cutoffs], np.int64)
    noff = np.concatenate([[0], np.cumsum(nn_)[:-1]]).astype(np.int64)
    eoff = np.concatenate([[0], np.cumsum(ne)[:-1]]).astype(np.int64)
    gather = np.arange(int(nn_.sum()), dtype=np.int64) - np.repeat(noff, nn_)
    batch = np.repeat(np.arange(K, dtype=np.int64), nn_)
    eid = np.arange(int(ne.sum()), dtype=np.int64) - np.repeat(eoff, ne)    # edge prefix 0..ne_k-1
    shift = np.repeat(noff, ne)
    src, dst, rel = g.src[eid] + shift, g.dst[eid] + shift, g.rel[eid]
    if drop_dependency_edges:
        keep = rel != DEPENDS_ON
        src, dst, rel = src[keep], dst[keep], rel[keep]
    if relation_mode == 'typed':
        fwd = rel
    elif relation_mode == 'untyped':
        fwd = np.zeros_like(rel)
    else:
        raise ValueError(f'relation_mode {relation_mode!r}')
    edge_index = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])
    edge_type = np.concatenate([fwd, fwd + N_REL])
    last = layout.event_node[cutoffs] + noff
    return PrefixBatch(gather, batch, edge_index, edge_type, last, K)


def _pool(h: torch.Tensor, batch: torch.Tensor, K: int):
    from torch_geometric.nn import global_max_pool, global_mean_pool
    return global_mean_pool(h, batch, K), global_max_pool(h, batch, K)


class RGCNModule(nn.Module):
    def __init__(self, dims: Dict[str, int], cfg: Mapping[str, Any]):
        super().__init__()
        from torch_geometric.nn import RGCNConv
        h = int(cfg['hidden_dim'])
        self.encoder = NodeInputEncoder(dims, h, int(cfg['cat_dim']), int(cfg['content_proj_dim']))
        kw: Dict[str, Any] = {}
        dec = cfg['decomposition']
        if dec == 'basis':
            kw['num_bases'] = int(cfg['num_bases'])
        elif dec == 'block':
            kw['num_blocks'] = int(cfg['num_blocks'])
        elif dec != 'none':
            raise ValueError(f'decomposition {dec!r}')
        self.convs = nn.ModuleList([RGCNConv(h, h, N_CONV_REL, aggr='mean', root_weight=True, bias=True, **kw)
                                    for _ in range(int(cfg['num_layers']))])
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(float(cfg['dropout']))
        self.context = ContextEmbedding(dims, int(cfg['context_dim'])) if cfg['use_context'] else None
        hin = 3 * h + (self.context.out_dim if self.context is not None else 0)
        self.head = nn.Sequential(nn.Linear(hin, h), nn.ReLU(), nn.Dropout(float(cfg['dropout'])), nn.Linear(h, 1))

    def node_states(self, x0: torch.Tensor, pb: PrefixBatch) -> torch.Tensor:
        """Final-layer states of every node of every prefix subgraph in the batch."""
        dev = x0.device
        h = x0[torch.as_tensor(pb.gather, device=dev)]
        ei = torch.as_tensor(pb.edge_index, device=dev)
        et = torch.as_tensor(pb.edge_type, device=dev)
        with per_relation_loop():
            for conv in self.convs:
                h = self.dropout(self.act(conv(h, ei, et)))
        return h

    def forward(self, x0: torch.Tensor, pb: PrefixBatch, ctx: Optional[torch.Tensor]) -> torch.Tensor:
        dev = x0.device
        h = self.node_states(x0, pb)
        mean, mx = _pool(h, torch.as_tensor(pb.batch, device=dev), pb.n_graphs)
        parts = [mean, mx, h[torch.as_tensor(pb.last_event, device=dev)]]
        if ctx is not None:
            parts.append(ctx.unsqueeze(0).expand(pb.n_graphs, -1).to(h.dtype))
        return fp32_head(self.head, torch.cat(parts, -1)).squeeze(-1)


def cutoff_chunks(b: PrefixGraphBuilder, cutoffs: np.ndarray, max_nodes: int) -> List[np.ndarray]:
    """Split cutoffs into consecutive chunks whose total prefix-graph size stays <= max_nodes
    (a single cutoff is never split).  Chunking does not change any output."""
    out, cur, tot = [], [], 0
    for t in cutoffs:
        n = b.num_nodes_at(int(t))
        if cur and tot + n > max_nodes:
            out.append(np.asarray(cur, np.int64))
            cur, tot = [], 0
        cur.append(int(t))
        tot += n
    if cur:
        out.append(np.asarray(cur, np.int64))
    return out


@register
class RGCNForecaster(NeuralForecaster):
    name = 'rgcn'

    def __init__(self, config: Mapping[str, Any], content: Optional[ContentEmbeddings] = None):
        cfg = dict(RGCN_DEFAULTS)
        cfg.update(config or {})
        super().__init__(cfg, content)

    def build_module(self) -> nn.Module:
        return RGCNModule(featurizer_dims(self.featurizer), self.config)

    # ---------------------------------------------------------------- per-execution pieces
    def prepare(self, module: RGCNModule, ex: ObservedExecution, arrays: EventArrays, tmax: int,
                device: torch.device):
        """Graph of events[0..tmax], its node layout, node inputs and context (shared by all
        cutoffs <= tmax).  Nothing after tmax is read."""
        b = build_graph(ex.prefix(tmax))
        layout = node_layout(b, ex, self.featurizer)
        a = event_tensors(arrays, tmax + 1, device)
        x0 = module.encoder.nodes(layout, a)
        ctx = module.context(a['context']) if module.context is not None else None
        return graph_arrays(b), layout, x0, ctx

    def forward_execution(self, module: RGCNModule, ex: ObservedExecution, arrays: EventArrays,
                          cutoffs: torch.Tensor, device: torch.device) -> torch.Tensor:
        cut = cutoffs.detach().cpu().numpy().astype(np.int64)
        if len(cut) == 0:
            return torch.zeros(0, device=device)
        g, layout, x0, ctx = self.prepare(module, ex, arrays, int(cut.max()), device)
        cfg = self.config
        out = [module(x0, prefix_batch(g, layout, ch, cfg['relation_mode'], bool(cfg['drop_dependency_edges'])), ctx)
               for ch in cutoff_chunks(g.b, cut, int(cfg['max_batch_nodes']))]
        return torch.cat(out)

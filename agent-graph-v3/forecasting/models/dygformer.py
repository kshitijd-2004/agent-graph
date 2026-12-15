"""(F) DyGFormer -- temporal-graph transformer competitor (Yu, Sun, Du, Lv; "Towards Better Dynamic
Graph Learning: New Architecture and Unified Library", NeurIPS 2023, arXiv 2303.13047).

Official implementation: DyGLib (github.com/yule-BUAA/DyGLib, MIT licence), pinned at
:data:`DYGLIB_REVISION`.  The core below is a line-by-line port of ``models/DyGFormer.py`` and
``models/modules.py::TimeEncoder`` (same module names, so official state dicts load into
:class:`DyGFormerCore` with ``strict=True``); ``tests/test_dygformer.py`` imports the official
modules from the clone and asserts numerically equal outputs.

Original model (for an interaction query (u, v, t)):
  1. S_u^t, S_v^t = first-hop historical interactions of u and v before t (DyGLib
     ``NeighborSampler.find_neighbors_before``: strictly earlier timestamps), most recent L-1
     kept, the node itself prepended (edge id 0, dt = 0), zero-padded (node id 0 = padding).
  2. Neighbor co-occurrence: C_*[i] = (#occurrences of neighbor i in S_u, in S_v);
     X_{*,C} = f(C[:,0]) + f(C[:,1]),  f = Linear(1,d_C)-ReLU-Linear(d_C,d_C)  (paper eq. 1).
  3. Time encoding cos(dt * w + b), w initialized to 1/10^linspace(0,9,d_T), b = 0; trainable in
     DyGLib's DyGFormer (only GraphMixer freezes it) -- ``time_encoder_trainable`` (default True).
  4. Patching with patch size P; each of the 4 channels (neighbor node, link, time,
     co-occurrence) linearly projected to d (= channel_embedding_dim)  (eq. 2).
  5. L-layer pre-LN Transformer encoder over [Z_u ; Z_v] (4d wide)  (eqs. 3-7).
  6. h_u, h_v = mean over each node's patch outputs, then W_out  (eq. 8).
  Original objective: dynamic link prediction, MergeLayer(h_u, h_v) -> sigmoid, BCE with one
  random negative destination per positive.

Forecasting adaptation (documented in docs/BASELINES_NEURAL.md)
  * Interactions = core.graph.interaction_stream (star expansion; identical node / relation sets
    to the R-GCN prefix graph).  Neighbor histories are undirected (as DyGLib's adjacency); the
    link feature is a learned embedding of (relation type, direction w.r.t. the history owner),
    2 x 13 types, id 0 = no link (self entry / padding, zero vector as DyGLib's edge row 0).
  * Node features = shared EventFeaturizer inputs through graph_inputs.NodeInputEncoder (learned,
    where DyGLib uses fixed raw feature rows); row 0 = zero padding vector.
  * Visibility: the query at cutoff t may use EVERY interaction created by events 0..t (cut by
    event index, so same-timestamp interactions of event t are visible and later events with an
    equal t_rel are not).  DyGLib's strict '< t' excludes the query interaction itself, which has
    no analogue here: the forecast is issued after event t has been observed.
  * Query pair at cutoff t (one logit per cutoff): u = actor entity of e_t (agent / user /
    system), v = event node e_t, query time = t_rel(e_t).  S_v^t is the star of e_t (its actor,
    consumed events, previous events, tool, artifacts, handoff counterpart); S_u^t is the actor's
    recent history; co-occurrence measures their overlap.  Readout 'pair_pool' (default) adds the
    running mean of event-node input vectors over e_0..e_t (a pooled prefix summary, the analogue
    of the R-GCN's global pooling); 'pair' uses [h_u ; h_v ; context] only.  Head = DyGLib
    MergeLayer form fc1 -> ReLU -> fc2 with hidden = node_feat_dim, output 1 logit.
  * Padding: DyGLib pads to the BATCH maximum and runs the transformer / mean pooling without a
    padding mask, so its outputs depend on the other queries in the batch.  'fixed' (default)
    pads every sequence to max_input_sequence_length (= DyGLib's output whenever the batch holds
    one saturated sequence), 'masked' pads likewise but masks padded patches in attention and in
    the mean.  Both are batch-independent, hence prefix-safe under batching of cutoffs.
Efficiency: histories are per-node append-only arrays built once per execution (up to the largest
cutoff); the window of every (node, cutoff) query is found by one vectorized searchsorted.

Licence of the ported DyGLib code (TimeEncoder, NeighborCooccurrenceEncoder, TransformerEncoder,
DyGFormerCore), reproduced as required by its MIT licence:

    MIT License

    Copyright (c) 2023 Yu Le

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MultiheadAttention

from ..core.content import ContentEmbeddings
from ..core.graph import RELATIONS, PrefixGraphBuilder, interaction_stream
from ..core.schema import ObservedExecution
from ..features.event_features import EventArrays
from ..training.neural import NeuralForecaster
from .base import register
from .graph_inputs import ContextEmbedding, NodeInputEncoder, event_tensors, featurizer_dims, fp32_head, node_layout

DYGLIB_REVISION = '3aacc36b94b8d2d8293d70a74fdf6d39089b4163'
N_REL = len(RELATIONS)
N_LINK_TYPES = 1 + 2 * N_REL          # 0 = no link (self entry / padding)

DYGFORMER_DEFAULTS: Dict[str, Any] = {
    'node_feat_dim': 128, 'edge_feat_dim': 32, 'time_feat_dim': 100, 'channel_embedding_dim': 50,
    'patch_size': 1, 'max_input_sequence_length': 32, 'num_layers': 2, 'num_heads': 2, 'dropout': 0.1,
    'time_encoder_trainable': True, 'padding': 'fixed', 'readout': 'pair_pool',
    'cat_dim': 16, 'content_proj_dim': 64, 'context_dim': 8, 'use_context': True,
    'relation_mode': 'typed',            # 'typed' | 'untyped' (ablation: relation type -> one type)
    'use_cooccurrence': True,            # ablation: zero the co-occurrence channel
    'use_time_encoding': True,           # ablation: zero the time-encoding channel
    'max_batch_queries': 256,            # chunk queries (memory bound only; outputs unchanged)
}


# =============================================================================== official core
class TimeEncoder(nn.Module):
    """DyGLib models/modules.py:7-39 (cos(w * dt + b), w init 1 / 10^linspace(0, 9, d))."""

    def __init__(self, time_dim: int, parameter_requires_grad: bool = True):
        super().__init__()
        self.time_dim = time_dim
        self.w = nn.Linear(1, time_dim)
        self.w.weight = nn.Parameter((torch.from_numpy(1 / 10 ** np.linspace(0, 9, time_dim, dtype=np.float32))).reshape(time_dim, -1))
        self.w.bias = nn.Parameter(torch.zeros(time_dim))
        if not parameter_requires_grad:
            self.w.weight.requires_grad = False
            self.w.bias.requires_grad = False

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        return torch.cos(self.w(timestamps.unsqueeze(dim=2)))


class NeighborCooccurrenceEncoder(nn.Module):
    """DyGLib models/DyGFormer.py:320-415, with the per-row np.unique counting vectorized
    (pairwise equality); padded positions (id 0) get zero appearances, as in the original."""

    def __init__(self, neighbor_co_occurrence_feat_dim: int):
        super().__init__()
        self.neighbor_co_occurrence_feat_dim = neighbor_co_occurrence_feat_dim
        self.neighbor_co_occurrence_encode_layer = nn.Sequential(
            nn.Linear(in_features=1, out_features=self.neighbor_co_occurrence_feat_dim),
            nn.ReLU(),
            nn.Linear(in_features=self.neighbor_co_occurrence_feat_dim, out_features=self.neighbor_co_occurrence_feat_dim))

    @staticmethod
    def count_nodes_appearances(src_ids: torch.Tensor, dst_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """[B, Ls, 2] and [B, Ld, 2]: column 0 = count in the source sequence, column 1 = count in
        the destination sequence."""
        def cnt(a, b):
            return (a.unsqueeze(2) == b.unsqueeze(1)).sum(-1).float()
        src_app = torch.stack([cnt(src_ids, src_ids), cnt(src_ids, dst_ids)], dim=2)
        dst_app = torch.stack([cnt(dst_ids, src_ids), cnt(dst_ids, dst_ids)], dim=2)
        src_app = src_app.masked_fill((src_ids == 0).unsqueeze(-1), 0.0)
        dst_app = dst_app.masked_fill((dst_ids == 0).unsqueeze(-1), 0.0)
        return src_app, dst_app

    def forward(self, src_ids: torch.Tensor, dst_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        src_app, dst_app = self.count_nodes_appearances(src_ids, dst_ids)
        src_feat = self.neighbor_co_occurrence_encode_layer(src_app.unsqueeze(dim=-1)).sum(dim=2)
        dst_feat = self.neighbor_co_occurrence_encode_layer(dst_app.unsqueeze(dim=-1)).sum(dim=2)
        return src_feat, dst_feat


class TransformerEncoder(nn.Module):
    """DyGLib models/DyGFormer.py:418-461 (pre-LN MSA + GELU FFN, residuals); optional
    ``key_padding_mask`` (None reproduces the original exactly)."""

    def __init__(self, attention_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.multi_head_attention = MultiheadAttention(embed_dim=attention_dim, num_heads=num_heads, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.linear_layers = nn.ModuleList([
            nn.Linear(in_features=attention_dim, out_features=4 * attention_dim),
            nn.Linear(in_features=4 * attention_dim, out_features=attention_dim)])
        self.norm_layers = nn.ModuleList([nn.LayerNorm(attention_dim), nn.LayerNorm(attention_dim)])

    def forward(self, inputs: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        transposed_inputs = inputs.transpose(0, 1)
        transposed_inputs = self.norm_layers[0](transposed_inputs)
        hidden_states = self.multi_head_attention(query=transposed_inputs, key=transposed_inputs, value=transposed_inputs,
                                                  key_padding_mask=key_padding_mask)[0].transpose(0, 1)
        outputs = inputs + self.dropout(hidden_states)
        hidden_states = self.linear_layers[1](self.dropout(F.gelu(self.linear_layers[0](self.norm_layers[1](outputs)))))
        outputs = outputs + self.dropout(hidden_states)
        return outputs


@dataclass
class SeqInputs:
    """One side (source or destination) of a batch of queries, already padded.
    ids [B, L] (0 = padding, node id + 1 otherwise), node [B, L, d_N], edge [B, L, d_E], dt [B, L]."""
    ids: torch.Tensor
    node: torch.Tensor
    edge: torch.Tensor
    dt: torch.Tensor


class DyGFormerCore(nn.Module):
    """DyGLib ``DyGFormer.compute_src_dst_node_temporal_embeddings`` after neighbor retrieval and
    padding (lines 102-194), on already-gathered feature tensors."""

    def __init__(self, node_feat_dim: int, edge_feat_dim: int, time_feat_dim: int, channel_embedding_dim: int,
                 patch_size: int = 1, num_layers: int = 2, num_heads: int = 2, dropout: float = 0.1,
                 output_dim: Optional[int] = None, time_encoder_trainable: bool = True):
        super().__init__()
        self.node_feat_dim, self.edge_feat_dim, self.time_feat_dim = node_feat_dim, edge_feat_dim, time_feat_dim
        self.channel_embedding_dim, self.patch_size = channel_embedding_dim, patch_size
        self.time_encoder = TimeEncoder(time_dim=time_feat_dim, parameter_requires_grad=time_encoder_trainable)
        self.neighbor_co_occurrence_feat_dim = channel_embedding_dim
        self.neighbor_co_occurrence_encoder = NeighborCooccurrenceEncoder(self.neighbor_co_occurrence_feat_dim)
        self.projection_layer = nn.ModuleDict({
            'node': nn.Linear(patch_size * node_feat_dim, channel_embedding_dim, bias=True),
            'edge': nn.Linear(patch_size * edge_feat_dim, channel_embedding_dim, bias=True),
            'time': nn.Linear(patch_size * time_feat_dim, channel_embedding_dim, bias=True),
            'neighbor_co_occurrence': nn.Linear(patch_size * self.neighbor_co_occurrence_feat_dim, channel_embedding_dim, bias=True)})
        self.num_channels = 4
        self.transformers = nn.ModuleList([
            TransformerEncoder(attention_dim=self.num_channels * channel_embedding_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)])
        self.output_layer = nn.Linear(self.num_channels * channel_embedding_dim,
                                      output_dim if output_dim is not None else node_feat_dim, bias=True)

    def patches(self, x: torch.Tensor) -> torch.Tensor:
        """[B, L, d] -> [B, L/P, P*d]; identical to DyGLib get_patches (lines 270-306)."""
        B, L, d = x.shape
        assert L % self.patch_size == 0
        return x.reshape(B, L // self.patch_size, self.patch_size * d)

    def channel_patches(self, s: SeqInputs, cooc: torch.Tensor, use_time: bool, use_cooc: bool) -> torch.Tensor:
        time_feat = self.time_encoder(s.dt.float()).masked_fill((s.ids == 0).unsqueeze(-1), 0.0)
        if not use_time:
            time_feat = torch.zeros_like(time_feat)
        if not use_cooc:
            cooc = torch.zeros_like(cooc)
        ch = [self.projection_layer['node'](self.patches(s.node)),
              self.projection_layer['edge'](self.patches(s.edge)),
              self.projection_layer['time'](self.patches(time_feat.to(s.node.dtype))),
              self.projection_layer['neighbor_co_occurrence'](self.patches(cooc.to(s.node.dtype)))]
        B, n = ch[0].shape[:2]
        return torch.stack(ch, dim=2).reshape(B, n, self.num_channels * self.channel_embedding_dim)

    def forward(self, src: SeqInputs, dst: SeqInputs, use_time: bool = True, use_cooccurrence: bool = True,
                mask_padding: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        src_cooc, dst_cooc = self.neighbor_co_occurrence_encoder(src.ids, dst.ids)
        zs = self.channel_patches(src, src_cooc, use_time, use_cooccurrence)
        zd = self.channel_patches(dst, dst_cooc, use_time, use_cooccurrence)
        ns, nd = zs.shape[1], zd.shape[1]
        z = torch.cat([zs, zd], dim=1)
        kpm = None
        if mask_padding:
            P = self.patch_size
            vs = (src.ids != 0).reshape(src.ids.shape[0], ns, P).any(-1)
            vd = (dst.ids != 0).reshape(dst.ids.shape[0], nd, P).any(-1)
            valid = torch.cat([vs, vd], dim=1)
            kpm = ~valid
        for transformer in self.transformers:
            z = transformer(z, key_padding_mask=kpm)
        hs, hd = z[:, :ns, :], z[:, ns:ns + nd, :]
        if mask_padding:
            ws, wd = vs.unsqueeze(-1).to(z.dtype), vd.unsqueeze(-1).to(z.dtype)
            hs = (hs * ws).sum(1) / ws.sum(1)
            hd = (hd * wd).sum(1) / wd.sum(1)
        else:
            hs, hd = torch.mean(hs, dim=1), torch.mean(hd, dim=1)
        return self.output_layer(hs), self.output_layer(hd)


# =============================================================================== neighbor retrieval
@dataclass
class PaddedSequences:
    """Numpy padded first-hop sequences of a batch of (node, cutoff) queries (DyGLib layout:
    position 0 = the node itself, then its most recent <= L-1 interactions oldest-first, then
    zero padding)."""
    ids: np.ndarray        # [K, L] node id + 1, 0 = padding
    link: np.ndarray       # [K, L] link-type id (0 = self / padding)
    times: np.ndarray      # [K, L] interaction time of each entry (query time for the self entry)
    iid: np.ndarray        # [K, L] interaction index (-1 for self / padding) -- for tests
    length: np.ndarray     # [K] number of history entries (excluding the self entry)


class TemporalHistories:
    """Per-node append-only first-hop interaction histories of one execution (undirected, as
    DyGLib's ``get_neighbor_sampler`` adjacency), in chronological = interaction order.

    ``window(nodes, cut)`` returns, for each query, the half-open range of the node's entries
    created by events <= cut, truncated to the most recent ``L - 1``.  One vectorized searchsorted
    over the (owner, event) composite key serves all cutoffs of the execution."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, rel: np.ndarray, times: np.ndarray,
                 event: np.ndarray, n_nodes: int):
        n = len(src)
        owner = np.concatenate([src, dst]).astype(np.int64)
        nbr = np.concatenate([dst, src]).astype(np.int64)
        direction = np.concatenate([np.zeros(n, np.int64), np.ones(n, np.int64)])
        iid = np.concatenate([np.arange(n, dtype=np.int64)] * 2)
        order = np.lexsort((direction, iid, owner))       # owner-major, then interaction order
        self.owner, self.nbr, self.dir, self.iid = owner[order], nbr[order], direction[order], iid[order]
        self.rel = np.asarray(rel, np.int64)[self.iid]
        self.time = np.asarray(times, np.float64)[self.iid]
        self.event = np.asarray(event, np.int64)[self.iid]
        self.n_nodes = int(n_nodes)
        self.span = int(self.event.max()) + 2 if len(self.event) else 1
        self.key = self.owner * self.span + self.event      # non-decreasing (events are chronological)
        assert (np.diff(self.key) >= 0).all()
        self.start = np.searchsorted(self.owner, np.arange(self.n_nodes + 1), side='left')

    @classmethod
    def from_stream(cls, b: PrefixGraphBuilder, batches, times: Optional[np.ndarray] = None) -> 'TemporalHistories':
        """``times[s]`` = time of event s (default: the interactions' own t_rel)."""
        flat = [i for bt in batches for i in bt]
        src = np.fromiter((i.src for i in flat), np.int64, len(flat))
        dst = np.fromiter((i.dst for i in flat), np.int64, len(flat))
        rel = np.fromiter((i.rel for i in flat), np.int64, len(flat))
        ev = np.fromiter((i.event_idx for i in flat), np.int64, len(flat))
        t = (np.fromiter((i.t_rel for i in flat), np.float64, len(flat)) if times is None
             else np.asarray(times, np.float64)[ev])
        return cls(src, dst, rel, t, ev, len(b.node_key))

    def window(self, nodes: np.ndarray, cut_events: np.ndarray, L: int) -> Tuple[np.ndarray, np.ndarray]:
        nodes = np.asarray(nodes, np.int64)
        cut = np.minimum(np.asarray(cut_events, np.int64), self.span - 1)
        end = np.searchsorted(self.key, nodes * self.span + cut, side='right')
        start = np.maximum(self.start[nodes], end - (L - 1))
        return start, end

    def sequences(self, nodes: np.ndarray, cut_events: np.ndarray, query_times: np.ndarray, L: int,
                  relation_mode: str = 'typed', width: Optional[int] = None) -> PaddedSequences:
        """Padded sequences of width ``width`` (default ``L``, the 'fixed' padding).  A smaller
        width (>= longest sequence in the batch, as DyGLib's batch-max padding) is used only by the
        official-implementation comparison tests."""
        assert L > 1, 'max_input_sequence_length must be > 1'
        if relation_mode not in ('typed', 'untyped'):
            raise ValueError(f'relation_mode {relation_mode!r}')
        nodes = np.asarray(nodes, np.int64)
        K = len(nodes)
        W = int(width) if width is not None else L
        start, end = self.window(nodes, cut_events, L)
        length = end - start
        assert K == 0 or int(length.max()) <= W - 1, 'width shorter than the longest sequence'
        pos = np.arange(W - 1, dtype=np.int64)[None, :]
        valid = pos < length[:, None]
        idx = np.where(valid, start[:, None] + pos, 0)
        ids = np.zeros((K, W), np.int64)
        link = np.zeros((K, W), np.int64)
        times = np.zeros((K, W), np.float64)
        iid = np.full((K, W), -1, np.int64)
        ids[:, 0] = nodes + 1
        times[:, 0] = query_times
        if len(self.nbr):
            rel = self.rel[idx] if relation_mode == 'typed' else np.zeros_like(idx)
            ids[:, 1:] = np.where(valid, self.nbr[idx] + 1, 0)
            link[:, 1:] = np.where(valid, 1 + 2 * rel + self.dir[idx], 0)
            times[:, 1:] = np.where(valid, self.time[idx], 0.0)
            iid[:, 1:] = np.where(valid, self.iid[idx], -1)
        return PaddedSequences(ids, link, times, iid, length)


# =============================================================================== forecaster
class DyGFormerModule(nn.Module):
    def __init__(self, dims: Dict[str, int], cfg: Mapping[str, Any]):
        super().__init__()
        dN = int(cfg['node_feat_dim'])
        self.encoder = NodeInputEncoder(dims, dN, int(cfg['cat_dim']), int(cfg['content_proj_dim']))
        self.link_embedding = nn.Embedding(N_LINK_TYPES, int(cfg['edge_feat_dim']), padding_idx=0)
        self.core = DyGFormerCore(dN, int(cfg['edge_feat_dim']), int(cfg['time_feat_dim']),
                                  int(cfg['channel_embedding_dim']), int(cfg['patch_size']), int(cfg['num_layers']),
                                  int(cfg['num_heads']), float(cfg['dropout']), output_dim=dN,
                                  time_encoder_trainable=bool(cfg['time_encoder_trainable']))
        self.context = ContextEmbedding(dims, int(cfg['context_dim'])) if cfg['use_context'] else None
        self.pool = cfg['readout'] == 'pair_pool'
        if cfg['readout'] not in ('pair', 'pair_pool'):
            raise ValueError(f"readout {cfg['readout']!r}")
        hin = 2 * dN + (dN if self.pool else 0) + (self.context.out_dim if self.context is not None else 0)
        # DyGLib MergeLayer form: fc1 -> ReLU -> fc2 (hidden = node_feat_dim), one output logit
        self.head = nn.Sequential(nn.Linear(hin, dN), nn.ReLU(), nn.Linear(dN, 1))


def _side(module: DyGFormerModule, node_tab: torch.Tensor, seq: PaddedSequences, qt: np.ndarray,
          sl: slice, device) -> SeqInputs:
    ids = torch.as_tensor(seq.ids[sl], device=device)
    dt = torch.as_tensor((qt[sl, None] - seq.times[sl]).astype(np.float32), device=device)
    return SeqInputs(ids, node_tab[ids], module.link_embedding(torch.as_tensor(seq.link[sl], device=device)), dt)


@register
class DyGFormerForecaster(NeuralForecaster):
    name = 'dygformer'

    def __init__(self, config: Mapping[str, Any], content: Optional[ContentEmbeddings] = None):
        cfg = dict(DYGFORMER_DEFAULTS)
        cfg.update(config or {})
        super().__init__(cfg, content)
        L, P = int(cfg['max_input_sequence_length']), int(cfg['patch_size'])
        if L <= 1 or L % P:
            raise ValueError(f'max_input_sequence_length {L} must be > 1 and a multiple of patch_size {P}')
        if cfg['padding'] not in ('fixed', 'masked'):
            raise ValueError(f"padding {cfg['padding']!r}")

    def build_module(self) -> nn.Module:
        return DyGFormerModule(featurizer_dims(self.featurizer), self.config)

    def queries(self, ex: ObservedExecution, arrays: EventArrays, tmax: int):
        """Histories of events[0..tmax], node layout, and per-event query nodes / times."""
        b, batches = interaction_stream(ex.prefix(tmax))
        t_rel = np.asarray(arrays.t_rel[: tmax + 1], np.float64)   # time_mode='zero' -> all zero
        hist = TemporalHistories.from_stream(b, batches, times=t_rel)
        layout = node_layout(b, ex, self.featurizer)
        return hist, layout, t_rel

    def sequences(self, hist: TemporalHistories, layout, t_rel: np.ndarray, cut: np.ndarray):
        cfg = self.config
        L = int(cfg['max_input_sequence_length'])
        qt = t_rel[cut]
        su = hist.sequences(layout.actor_node[cut], cut, qt, L, cfg['relation_mode'])
        sv = hist.sequences(layout.event_node[cut], cut, qt, L, cfg['relation_mode'])
        return su, sv, qt

    def forward_execution(self, module: DyGFormerModule, ex: ObservedExecution, arrays: EventArrays,
                          cutoffs: torch.Tensor, device: torch.device) -> torch.Tensor:
        cut = cutoffs.detach().cpu().numpy().astype(np.int64)
        if len(cut) == 0:
            return torch.zeros(0, device=device)
        cfg = self.config
        tmax = int(cut.max())
        hist, layout, t_rel = self.queries(ex, arrays, tmax)
        a = event_tensors(arrays, tmax + 1, device)
        x = module.encoder.nodes(layout, a)                                   # [N, d_N]
        node_tab = torch.cat([x.new_zeros(1, x.shape[1]), x], 0)               # row 0 = padding
        su, sv, qt = self.sequences(hist, layout, t_rel, cut)
        extra: List[torch.Tensor] = []
        if module.pool:
            xe = x[torch.as_tensor(layout.event_node, device=device)]          # event rows 0..tmax
            cm = torch.cumsum(xe, 0) / torch.arange(1, len(xe) + 1, device=device, dtype=xe.dtype).unsqueeze(1)
            extra.append(cm[torch.as_tensor(cut, device=device)])
        if module.context is not None:
            extra.append(module.context(a['context']).unsqueeze(0).expand(len(cut), -1).to(x.dtype))
        out = []
        step = int(cfg['max_batch_queries'])
        for i in range(0, len(cut), step):
            sl = slice(i, i + step)
            hu, hv = module.core(_side(module, node_tab, su, qt, sl, device), _side(module, node_tab, sv, qt, sl, device),
                                 use_time=bool(cfg['use_time_encoding']), use_cooccurrence=bool(cfg['use_cooccurrence']),
                                 mask_padding=cfg['padding'] == 'masked')
            parts = [hu, hv] + [e[sl] for e in extra]
            out.append(fp32_head(module.head, torch.cat(parts, -1)).squeeze(-1))
        return torch.cat(out)

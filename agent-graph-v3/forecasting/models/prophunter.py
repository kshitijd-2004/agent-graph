"""PropHunter: Temporal Graph Networks (TGN; Rossi et al. 2020, arXiv:2006.10637 -- an arXiv preprint
presented at the ICML 2020 Workshop on Graph Representation Learning and Beyond (GRL+), not in the
main proceedings) adapted to prefix-level forecasting of future calibrated M2 alarms on multi-agent
execution graphs.

PropHunter IS a TGN.  It adds no new learning mechanism.  Every component below is tagged

  [TGN]      original TGN component, transcribed from the official implementation
             (github.com/twitter-research/tgn @ d55bbe678acabb9fc3879c408fd1f2e15919667c,
             Apache-2.0; file/line references given per component);
  [HET]      adaptation to heterogeneous, directed, typed multi-agent execution graphs;
  [FORECAST] adaptation from link prediction to prefix-level (graph-level) forecasting;
  [NEW]      genuinely new component -- there is none.

Full mathematical specification: ``forecasting/docs/PROPHUNTER_SPEC.md``.

Processing of one execution x with cutoffs C (ascending), S = max C
-------------------------------------------------------------------
The interaction stream of the prefix ``x[:S+1]`` (``core.graph.interaction_stream``; star expansion,
node ids = prefix-graph ids, shared with R-GCN / DyGFormer) is processed one EVENT at a time.
For s = 0..S:

  (1) batch B_s = the interactions created by event s;
  (2) every interaction (u -> v, r) in B_s yields a source-side and a destination-side message
      computed from the memories BEFORE the batch, s(s^-):
          m_u = msg([ s_u ; s_v ; e_{r,out}(s) ; phi(t_s - t_u^last) ])
          m_v = msg([ s_v ; s_u ; e_{r,in}(s)  ; phi(t_s - t_v^last) ])
      messages of the same node within B_s are aggregated (last / mean), and the memory of every
      node with a message is updated by a GRU:  s_i <- GRU(m_bar_i, s_i),  t_i^last <- t_s;
  (3) if s in C: temporal embeddings z_i(t_s) by graph attention over the K most recent temporal
      neighbours of i with event index <= s (memory = s(s^+), i.e. INCLUDING event s);
  (4) if s in C: readout  logit_s = MLP([mean_U z ; max_U z ; z_{event s} ; context]).

Ordering (re-derived for this task; docs section 6).  The official TGN applies the messages of
batch b only at the START of batch b+1 (``memory_update_at_start``), so the memory used to
score the interactions of batch b never contains them -- they are the link-prediction TARGETS.
Here the target is a FUTURE alarm and event s is part of the observed prefix at cutoff s, so the
memory read at cutoff s must contain event s and must not contain event s+1.  The loop above
satisfies both; ``memory_update_at_start=True`` reproduces the official one-event lag (diagnostic
only; tested in ``tests/test_prophunter.py::test_official_previous_batch_convention_lags_one_event``).

Efficiency.  Everything that does not depend on the recurrent state is precomputed once per
forward in numpy (message schedule, aggregation positions, time gaps, neighbour tables) or in one
batched tensor op (event encodings, edge features, time encodings of every message).  The only
sequential part is the per-event GRU recurrence (~10 small ops per event).  Embeddings and readouts
of ALL cutoffs are computed in one batched attention call after the recurrence from stored memory
snapshots.  ``forward_batch`` runs several executions in lock-step (block-diagonal memory); the
shared trainer currently calls ``forward_execution`` per execution.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..core.content import ContentEmbeddings
from ..core.graph import NTYPE_ID, REL_ID, RELATIONS, interaction_stream
from ..core.schema import ObservedExecution
from ..features.event_features import EventArrays
from ..training.neural import NeuralForecaster
from .base import register
from .graph_inputs import ContextEmbedding, NodeInputEncoder, event_tensors, featurizer_dims, fp32_head, node_layout

N_REL = len(RELATIONS)
DEPENDS_ON = REL_ID['depends_on']
EVENT_T = NTYPE_ID['event']

PROPHUNTER_DEFAULTS: Dict[str, Any] = {
    # --- [TGN] hyperparameters (names follow the official CLI where one exists)
    'hidden_dim': 128,                 # d = memory_dim = node-feature dim = embedding dim (tied, as official)
    'time_dim': None,                  # None -> hidden_dim (official: TimeEncode(dimension=n_node_features))
    'message_function': 'identity',    # 'identity' (paper; official CLI default) | 'mlp' (TGN class default)
    'message_dim': None,               # mlp only; None -> hidden_dim
    'aggregator': 'mean',              # 'last' (official CLI default) | 'mean'; see spec section 2.3
    'embedding_module': 'graph_attention',   # 'graph_attention' | 'identity' (official --embedding_module)
    'n_layers': 1,                     # official --n_layer
    'n_neighbors': 10,                 # official --n_degree; most-recent sampling (official default)
    'n_heads': 2,                      # official --n_head
    'dropout': 0.1,                    # official --drop_out (attention dropout); also readout dropout
    'use_memory': True,                # official --use_memory; False = ablation 'without temporal memory'
    'memory_update_at_start': False,   # True = official lagged convention (diagnostic only, see docstring)
    # --- [HET] input adaptation (shared encoder of models/graph_inputs.py, same sizes as R-GCN)
    'cat_dim': 16, 'content_proj_dim': 64, 'rel_dim': 16,
    'relation_mode': 'typed',          # 'typed' | 'untyped' (ablation: 13 relations -> one; direction kept)
    'drop_dependency_edges': False,    # ablation: remove depends_on interactions
    'use_time_encoding': True,         # False: phi == 0 (ablation; combine with time_mode='zero')
    # --- [FORECAST] readout
    'context_dim': 8, 'use_context': True,
}

#: (aggregator, message_function) cells that are NOT part of PropHunter (author decision D5,
#: 2026-12-03).  mean + MLP is the only cell where the TGN paper (message function, then
#: aggregation; Rossi et al. 2020 eqs. 1, 3, Algorithm 1 l. 5-6) and the official code @ d55bbe6
#: (aggregate raw messages, then message function; tgn.py update_memory / get_updated_memory)
#: differ, so it was dropped rather than resolved.  The three remaining cells are order-invariant:
#: identity commutes with any aggregation, and 'last' selects one message, so msg(last(raw)) ==
#: last(msg(raw)) (tests/test_prophunter.py::test_remaining_cells_are_order_invariant).  Mirrored
#: by ``hpo.space.exclude`` in configs/prophunter.yaml (tested).
EXCLUDED_CELLS: Tuple[Dict[str, str], ...] = ({'aggregator': 'mean', 'message_function': 'mlp'},)
ALLOWED_CELLS: Tuple[Tuple[str, str], ...] = (('last', 'identity'), ('last', 'mlp'), ('mean', 'identity'))


def check_tgn_cell(cfg: Mapping[str, Any]) -> None:
    """Refuse an (aggregator, message_function) cell excluded by D5 (any config: trials, ablations,
    manual runs).  Unknown values are rejected later by :class:`PropHunterNet`."""
    for cell in EXCLUDED_CELLS:
        if all(cfg.get(k) == v for k, v in cell.items()):
            raise ValueError(
                f"PropHunter: aggregator={cfg.get('aggregator')!r} with message_function="
                f"{cfg.get('message_function')!r} is excluded by author decision D5 (2026-12-03): it is "
                'the only cell where the TGN paper (message function, then aggregation) and the official '
                'code d55bbe6 (aggregation, then message function) differ.  Use one of the faithful '
                f'cells {list(ALLOWED_CELLS)} (docs/PROPHUNTER_SPEC.md sections 2.2 and 14).')


# ======================================================================================
# [TGN] components, transcribed from the official implementation
# ======================================================================================
class TimeEncode(nn.Module):
    """[TGN] phi(dt) = cos(dt * w + b), w initialised to 1/10^linspace(0, 9, dim), b = 0, both
    learnable.  Official: model/time_encoding.py lines 5-25.  Accepts any input shape [...]
    and returns [..., dim] (the official forward expects [B, L])."""

    def __init__(self, dimension: int):
        super().__init__()
        self.dimension = int(dimension)
        self.w = nn.Linear(1, self.dimension)
        self.w.weight = nn.Parameter(torch.from_numpy(1 / 10 ** np.linspace(0, 9, self.dimension))
                                     .float().reshape(self.dimension, -1))
        self.w.bias = nn.Parameter(torch.zeros(self.dimension).float())

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return torch.cos(self.w(t.unsqueeze(-1)))


class MergeLayer(nn.Module):
    """[TGN] official utils/utils.py lines 5-18: fc2(relu(fc1([x1 ; x2]))), xavier-normal init."""

    def __init__(self, dim1: int, dim2: int, dim3: int, dim4: int):
        super().__init__()
        self.fc1 = nn.Linear(dim1 + dim2, dim3)
        self.fc2 = nn.Linear(dim3, dim4)
        self.act = nn.ReLU()
        nn.init.xavier_normal_(self.fc1.weight)
        nn.init.xavier_normal_(self.fc2.weight)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(torch.cat([x1, x2], dim=1))))


class TemporalAttentionLayer(nn.Module):
    """[TGN] official model/temporal_attention.py lines 7-90 (TGAT-style temporal attention).

    query = [h_i ; phi(0)],  key = value = [h_j ; e_ij ; phi(t - t_ij)] over the sampled temporal
    neighbours j; multi-head attention; nodes without any valid neighbour get a zero attention
    output (official trick: unmask the first slot, attend, zero the result); output =
    MergeLayer(attn, h_i).  Deviations: robust to batch size 1 (explicit squeeze dims) and the
    padding mask is not modified in place.  Parameter names equal the official ones."""

    def __init__(self, n_node_features: int, n_neighbors_features: int, n_edge_features: int,
                 time_dim: int, output_dimension: int, n_head: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_head = n_head
        self.feat_dim = n_node_features
        self.time_dim = time_dim
        self.query_dim = n_node_features + time_dim
        self.key_dim = n_neighbors_features + time_dim + n_edge_features
        self.merger = MergeLayer(self.query_dim, n_node_features, n_node_features, output_dimension)
        self.multi_head_target = nn.MultiheadAttention(embed_dim=self.query_dim, kdim=self.key_dim,
                                                       vdim=self.key_dim, num_heads=n_head, dropout=dropout)

    def forward(self, src_node_features, src_time_features, neighbors_features, neighbors_time_features,
                edge_features, neighbors_padding_mask):
        query = torch.cat([src_node_features.unsqueeze(1), src_time_features], dim=2)
        key = torch.cat([neighbors_features, edge_features, neighbors_time_features], dim=2)
        query = query.permute([1, 0, 2])
        key = key.permute([1, 0, 2])
        invalid = neighbors_padding_mask.all(dim=1, keepdim=True)
        mask = neighbors_padding_mask.clone()
        mask[invalid.squeeze(1), 0] = False
        attn_output, attn_w = self.multi_head_target(query=query, key=key, value=key, key_padding_mask=mask)
        attn_output = attn_output.squeeze(0).masked_fill(invalid, 0)
        attn_w = attn_w.squeeze(1).masked_fill(invalid, 0)
        return self.merger(attn_output, src_node_features), attn_w


class MLPMessageFunction(nn.Module):
    """[TGN] official modules/message_function.py lines 13-26 (raw -> raw//2 -> message_dim)."""

    def __init__(self, raw_message_dimension: int, message_dimension: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(raw_message_dimension, raw_message_dimension // 2), nn.ReLU(),
                                 nn.Linear(raw_message_dimension // 2, message_dimension))

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        return self.mlp(raw)


class IdentityMessageFunction(nn.Module):
    """[TGN] official modules/message_function.py lines 29-33."""

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        return raw


def aggregate_messages(msg: torch.Tensor, pos: torch.Tensor, n_recv: int, last_idx: torch.Tensor,
                       mode: str) -> torch.Tensor:
    """[TGN] message aggregation (official modules/message_aggregator.py lines 34-84).

    ``msg`` [M, D] in arrival order, ``pos`` [M] receiver slot of each message (receivers sorted by
    node id, as ``np.unique`` in the official code), ``last_idx`` [n_recv] index of each receiver's
    last message.  'last' keeps the last message; 'mean' averages all messages.  The mean is a
    dense one-hot matmul (deterministic on GPU, unlike scatter-add)."""
    if mode == 'last':
        return msg[last_idx]
    if mode == 'mean':
        oh = (pos.unsqueeze(0) == torch.arange(n_recv, device=msg.device).unsqueeze(1)).to(msg.dtype)
        return (oh @ msg) / oh.sum(1, keepdim=True)
    raise ValueError(f'aggregator {mode!r}')


# ======================================================================================
# Execution plan: everything that does not depend on learned parameters (numpy)
# ======================================================================================
@dataclass
class ExecutionPlan:
    """Interaction schedule, neighbour entries and readout sets of one execution prefix x[:S+1].

    Every interaction k = (u -> v, r, s) gives two ENTRIES (2k: owner u, other v, direction out;
    2k+1: owner v, other u, direction in).  An entry is both (a) the message its owner receives
    in batch s and (b) a temporal neighbour of its owner from event s on.
    """
    n_nodes: int                 # nodes of G_S
    n_steps: int                 # S + 1 processed events
    layout: Any                  # graph_inputs.NodeLayout of G_S
    node_type: np.ndarray        # [N]
    node_first: np.ndarray       # [N] creating event
    e_owner: np.ndarray          # [E] entry owner node
    e_other: np.ndarray          # [E] other endpoint
    e_reldir: np.ndarray         # [E] 2*relation + (0: owner is source, 1: owner is destination)
    e_step: np.ndarray           # [E] creating event s
    e_dt: np.ndarray             # [E] t_s - t_owner^last (time since the owner's previous update)
    e_mrank: np.ndarray          # [E] processing rank within its batch (source msgs, then destination)
    t: np.ndarray                # [S+1] event times (featurizer t_rel; zero under time_mode='zero')
    cutoffs: np.ndarray          # [C] unique ascending cutoffs (S = cutoffs[-1])


def interaction_entries(src: np.ndarray, dst: np.ndarray, rel: np.ndarray, step: np.ndarray, t: np.ndarray,
                        n_nodes: int) -> Dict[str, np.ndarray]:
    """Entries of a chronological interaction list (numpy; no learned parameters).

    Interaction k = (src_k -> dst_k, rel_k) created by event step_k at time t[step_k] gives entries
    2k (owner src_k, other dst_k, reldir 2 rel_k) and 2k+1 (owner dst_k, other src_k, reldir
    2 rel_k + 1).  ``mrank`` is the [TGN] processing rank of the entry's message inside its batch:
    all source-side messages in interaction order, then all destination-side messages (official
    tgn.py lines 166-178 store source messages, then destination messages, per node list).
    ``dt`` = t_s - t^last(owner), with t^last the time of the owner's previous memory update and 0
    before the first one (official tgn.py line 266 and Memory.__init_memory__)."""
    n_int = len(src)
    E = 2 * n_int
    owner = np.empty(E, np.int64)
    other = np.empty(E, np.int64)
    reldir = np.empty(E, np.int64)
    owner[0::2], owner[1::2] = src, dst
    other[0::2], other[1::2] = dst, src
    reldir[0::2], reldir[1::2] = 2 * rel, 2 * rel + 1
    estep = np.repeat(np.asarray(step, np.int64), 2)
    n_steps = len(t)
    role = np.tile(np.asarray([0, 1], np.int64), n_int)
    order = np.lexsort((np.arange(E), role, estep))
    ptr = np.searchsorted(estep[order], np.arange(n_steps + 1))
    mrank = np.empty(E, np.int64)
    last = np.zeros(n_nodes, np.float64)
    dt = np.zeros(E, np.float64)
    for s in range(n_steps):
        idx = order[ptr[s]:ptr[s + 1]]
        if len(idx):
            mrank[idx] = np.arange(len(idx))
            own = owner[idx]
            dt[idx] = t[s] - last[own]
            last[np.unique(own)] = t[s]
    return {'owner': owner, 'other': other, 'reldir': reldir, 'step': estep, 'dt': dt, 'mrank': mrank}


def build_plan(ex: ObservedExecution, arrays: EventArrays, cutoffs: Sequence[int], featurizer,
               drop_dependency_edges: bool = False) -> ExecutionPlan:
    """Plan for the prefix x[:max(cutoffs)+1].  Events after max(cutoffs) are never read: the
    interaction stream is built from ``ex.prefix(S)`` and only featurizer rows 0..S are used."""
    cut = np.unique(np.asarray(cutoffs, np.int64))
    S = int(cut[-1])
    assert cut[0] >= 0 and S < len(ex.events), (cut[0], S, len(ex.events))
    pre = ex.prefix(S)
    b, batches = interaction_stream(pre)
    lay = node_layout(b, pre, featurizer)
    N = len(b.node_type)
    ints = [(it.src, it.dst, it.rel, s) for s, batch in enumerate(batches) for it in batch
            if not (drop_dependency_edges and it.rel == DEPENDS_ON)]
    src, dst, rel, stp = (np.asarray([x[i] for x in ints], np.int64) for i in range(4))
    t = np.asarray(arrays.t_rel[:S + 1], np.float64)
    e = interaction_entries(src, dst, rel, stp, t, N)
    return ExecutionPlan(N, S + 1, lay, np.asarray(b.node_type, np.int64), np.asarray(b.node_first_event, np.int64),
                         e['owner'], e['other'], e['reldir'], e['step'], e['dt'], e['mrank'], t, cut)


@dataclass
class MessageSchedule:
    """Per-batch message / receiver index arrays (numpy), merged over executions."""
    order: np.ndarray        # entry ids in processing order (step-major, execution, in-batch rank)
    m_ptr: np.ndarray        # [n_steps+1] message range of each batch
    r_node: np.ndarray       # receivers (global node id), sorted within each batch
    r_ptr: np.ndarray        # [n_steps+1] receiver range of each batch
    m_pos: np.ndarray        # receiver slot (within its batch) of each message
    r_last: np.ndarray       # index (within its batch) of each receiver's last message


def message_schedule(e_owner: np.ndarray, e_step: np.ndarray, e_plan: np.ndarray, e_mrank: np.ndarray,
                     n_nodes: int, n_steps: int) -> MessageSchedule:
    mo = np.lexsort((e_mrank, e_plan, e_step))
    m_step = e_step[mo]
    m_ptr = np.searchsorted(m_step, np.arange(n_steps + 1))
    key = m_step * n_nodes + e_owner[mo]
    rkey, first_rev = np.unique(key[::-1], return_index=True)
    r_last = len(key) - 1 - first_rev
    r_step = rkey // n_nodes
    r_ptr = np.searchsorted(r_step, np.arange(n_steps + 1))
    m_pos = np.searchsorted(rkey, key) - r_ptr[m_step]
    return MessageSchedule(mo, m_ptr, rkey % n_nodes, r_ptr, m_pos, r_last - m_ptr[r_step])


def memory_step(S: torch.Tensor, own: torch.Tensor, oth: torch.Tensor, ef: torch.Tensor, phi_dt: torch.Tensor,
                recv: torch.Tensor, pos: torch.Tensor, last_idx: torch.Tensor, message_function: nn.Module,
                memory_updater: nn.Module, aggregator: str) -> torch.Tensor:
    """[TGN] one batch: raw messages [s_own ; s_other ; e ; phi(dt)] from the PRE-batch memory
    (official tgn.py lines 256-276), message function, aggregation per receiver, GRU update
    (official memory_updater.py lines 17-29; the official ``layer_norm`` there is unused).
    Out-of-place, so gradients flow through the whole recurrence.
    Order: message function, THEN aggregation, as in the paper (eqs. 1, 3; Algorithm 1 lines 5-6).
    The official code aggregates raw messages and applies the message function afterwards
    (tgn.py update_memory / get_updated_memory); the two orders are identical in every cell
    PropHunter allows (mean + MLP, the only cell where they differ, is excluded by D5;
    :data:`EXCLUDED_CELLS`, docs/PROPHUNTER_SPEC.md section 2.2)."""
    raw = torch.cat([S[own], S[oth], ef, phi_dt], -1)
    m = message_function(raw)
    agg = aggregate_messages(m, pos, len(recv), last_idx, aggregator)
    new = memory_updater(agg, S[recv]).to(S.dtype)
    return S.index_copy(0, recv, new)


def memory_recurrence(sched: MessageSchedule, e_owner: np.ndarray, e_other: np.ndarray, EF: torch.Tensor,
                      PHI: torch.Tensor, n_nodes: int, d: int, snap_steps: Sequence[int],
                      message_function: nn.Module, memory_updater: nn.Module, aggregator: str,
                      memory_update_at_start: bool, device: torch.device) -> List[torch.Tensor]:
    """[TGN] memory over batches 0..n_steps-1, s_i(0) = 0.  Returns the memory READ at each step in
    ``snap_steps``: after the batch (PropHunter) or before it (official update-at-start lag).
    ``EF`` / ``PHI``: edge features and time encodings of every entry (entry order)."""
    T = lambda x: torch.as_tensor(x, device=device)            # noqa: E731
    mo_t = T(sched.order)
    own_t, oth_t = T(e_owner[sched.order]), T(e_other[sched.order])
    EF_m, PHI_m = EF[mo_t], PHI[mo_t]
    r_node_t, m_pos_t, r_last_t = T(sched.r_node), T(sched.m_pos), T(sched.r_last)
    S = torch.zeros(n_nodes, d, device=device)
    want = set(int(x) for x in snap_steps)
    snaps: List[torch.Tensor] = []
    for s in range(len(sched.m_ptr) - 1):
        a, b = int(sched.m_ptr[s]), int(sched.m_ptr[s + 1])
        S_prev = S
        if b > a:
            ra, rb = int(sched.r_ptr[s]), int(sched.r_ptr[s + 1])
            S = memory_step(S, own_t[a:b], oth_t[a:b], EF_m[a:b], PHI_m[a:b], r_node_t[ra:rb], m_pos_t[a:b],
                            r_last_t[ra:rb], message_function, memory_updater, aggregator)
        if s in want:
            snaps.append(S_prev if memory_update_at_start else S)
    return snaps


class TemporalNeighbourhood:
    """[TGN] most-recent temporal neighbour sampler (official utils/utils.py NeighborFinder,
    lines 103-186, uniform=False), over entries of possibly several executions with GLOBAL node ids.

    [FORECAST] The bound is an EVENT INDEX, inclusive: a query (i, s) returns the K most recent
    entries of node i created by events <= s (official: interactions with timestamp strictly before
    the query time, because the query's own interactions are the link-prediction targets).
    Within a node, entries are in chronological / interaction order (official: stable sort by
    timestamp of an edge list in interaction order).  Left-padded with a mask, as official."""

    def __init__(self, owner: np.ndarray, step: np.ndarray, n_nodes: int):
        order = np.argsort(owner, kind='stable')
        self.order = order
        self.stride = int(step.max()) + 2 if len(step) else 2
        so = owner[order]
        self.key = so * self.stride + step[order]
        assert np.all(np.diff(self.key) >= 0), 'entries must be chronological within each node'
        self.ptr = np.searchsorted(so, np.arange(n_nodes + 1))

    def query(self, node: np.ndarray, step: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """(entry ids [B, K], valid mask [B, K]) of the K most recent entries with step <= s."""
        node = np.asarray(node, np.int64)
        step = np.minimum(np.asarray(step, np.int64), self.stride - 1)
        hi = np.searchsorted(self.key, node * self.stride + step, side='right')
        lo = self.ptr[node]
        pos = hi[:, None] - k + np.arange(k)[None, :]
        valid = pos >= lo[:, None]
        if len(self.order) == 0:
            return np.zeros((len(node), k), np.int64), np.zeros((len(node), k), bool)
        ent = self.order[np.where(valid, pos, lo[:, None].clip(0, len(self.order) - 1))]
        return ent, valid


def temporal_embedding(layers: nn.ModuleList, phi: Callable[[torch.Tensor], torch.Tensor],
                       base: Callable[[np.ndarray, np.ndarray], torch.Tensor],
                       edge_features: Callable[[np.ndarray], torch.Tensor],
                       nbhd: TemporalNeighbourhood, e_other: np.ndarray, e_time: torch.Tensor,
                       snap: np.ndarray, node: np.ndarray, step: np.ndarray, t_query: torch.Tensor,
                       n_layers: int, n_neighbors: int) -> torch.Tensor:
    """[TGN] GraphEmbedding.compute_embedding (official modules/embedding_module.py lines 76-145).

    z^(0)_i = base(snap, i)  (= memory s_i + node features v_i, official line 98)
    z^(l)_i = Attn_l( z^(l-1)_i, phi(0), {z^(l-1)_j, e_ij, phi(t - t_ij)}_{j in N_K(i, s)} )
    Neighbour embeddings are computed recursively at the SAME query time and memory snapshot
    (official line 124-128).  ``snap`` selects the memory snapshot (one per cutoff), ``step`` the
    neighbourhood bound and ``t_query`` the query time of each item."""
    h = base(snap, node)
    if n_layers == 0:
        return h
    src_conv = temporal_embedding(layers, phi, base, edge_features, nbhd, e_other, e_time, snap, node, step,
                                  t_query, n_layers - 1, n_neighbors)
    B, K = len(node), n_neighbors
    ent, valid = nbhd.query(node, step, K)
    nb_node = e_other[ent].reshape(-1)
    nb = temporal_embedding(layers, phi, base, edge_features, nbhd, e_other, e_time, np.repeat(snap, K), nb_node,
                            np.repeat(step, K), t_query.repeat_interleave(K), n_layers - 1, K)
    ent_t = torch.as_tensor(ent, device=t_query.device)
    dt = t_query.unsqueeze(1) - e_time[ent_t]
    mask = torch.as_tensor(~valid, device=t_query.device)
    out, _ = layers[n_layers - 1](src_conv, phi(torch.zeros_like(t_query).unsqueeze(1)), nb.view(B, K, -1),
                                  phi(dt), edge_features(ent), mask)
    return out


# ======================================================================================
# The network
# ======================================================================================
class PropHunterNet(nn.Module):
    def __init__(self, dims: Dict[str, int], cfg: Mapping[str, Any]):
        super().__init__()
        check_tgn_cell(cfg)                                  # D5: mean + MLP is not a PropHunter cell
        self.cfg = dict(cfg)
        d = int(cfg['hidden_dim'])
        dt = int(cfg['time_dim'] or d)
        dr = int(cfg['rel_dim'])
        self.d, self.d_time, self.d_edge = d, dt, dr + d
        self.n_layers, self.n_neighbors = int(cfg['n_layers']), int(cfg['n_neighbors'])
        if (d + dt) % int(cfg['n_heads']):
            raise ValueError('hidden_dim + time_dim must be divisible by n_heads')
        if cfg['embedding_module'] not in ('graph_attention', 'identity'):
            raise ValueError(f"embedding_module {cfg['embedding_module']!r}")
        if cfg['embedding_module'] == 'identity' and not cfg['use_memory']:
            raise ValueError('identity embedding without memory has no input')
        if cfg['relation_mode'] not in ('typed', 'untyped'):
            raise ValueError(f"relation_mode {cfg['relation_mode']!r}")
        # [HET] node inputs: the encoder shared with R-GCN / DyGFormer.  v_i = encoder(node i).
        self.encoder = NodeInputEncoder(dims, d, int(cfg['cat_dim']), int(cfg['content_proj_dim']))
        # [HET] directed relation embedding rho(r, dir): edge feature e = [rho(r, dir) ; v_{event s}]
        self.rel_emb = nn.Embedding(2 * N_REL, dr)
        # [TGN] memory modules
        self.time_encoder = TimeEncode(dt)
        raw = 2 * d + self.d_edge + dt                       # official tgn.py line 60-61
        if cfg['message_function'] == 'identity':
            self.message_function, msg_dim = IdentityMessageFunction(), raw
        elif cfg['message_function'] == 'mlp':
            msg_dim = int(cfg['message_dim'] or d)
            self.message_function = MLPMessageFunction(raw, msg_dim)
        else:
            raise ValueError(f"message_function {cfg['message_function']!r}")
        self.memory_updater = nn.GRUCell(msg_dim, d)          # official memory_updater.py line 64-65
        # [TGN] graph-attention embedding (created for every embedding_module so parameter counts
        # of ablations are identical; unused for 'identity')
        self.attention_models = nn.ModuleList([
            TemporalAttentionLayer(d, d, self.d_edge, dt, d, int(cfg['n_heads']), float(cfg['dropout']))
            for _ in range(self.n_layers)])
        # [FORECAST] readout head (same shape as the R-GCN head: [mean ; max ; last event ; ctx])
        self.context = ContextEmbedding(dims, int(cfg['context_dim'])) if cfg['use_context'] else None
        hin = 3 * d + (self.context.out_dim if self.context is not None else 0)
        self.head = nn.Sequential(nn.Linear(hin, d), nn.ReLU(), nn.Dropout(float(cfg['dropout'])), nn.Linear(d, 1))

    # ------------------------------------------------------------------ pieces
    def phi(self, dt: torch.Tensor) -> torch.Tensor:
        """[TGN] time encoding; always evaluated in float32 (under bf16 autocast, dt * w with dt of
        hundreds of seconds would lose the phase of every high-frequency component)."""
        if not self.cfg['use_time_encoding']:
            return dt.new_zeros(*dt.shape, self.d_time, dtype=torch.float32)
        with torch.autocast(dt.device.type, enabled=False):
            return self.time_encoder(dt.float())

    def reldir(self, rd: np.ndarray) -> np.ndarray:
        return rd % 2 if self.cfg['relation_mode'] == 'untyped' else rd

    # ------------------------------------------------------------------ forward
    def forward_plans(self, plans: Sequence[ExecutionPlan], arrays: Sequence[EventArrays], device: torch.device,
                      return_state: bool = False):
        """Logits for every cutoff of every plan (list of [C_k] tensors).  Plans are processed in
        lock-step with block-diagonal memory; plan k never reads another plan's rows."""
        cfg = self.cfg
        n_off = np.cumsum([0] + [p.n_nodes for p in plans])
        v_off = np.cumsum([0] + [p.n_steps for p in plans])
        NT = int(n_off[-1])
        # ---- [HET] node features v (shared encoder) and event encodings (edge-feature part)
        v_parts, ev_parts, ctx = [], [], []
        for p, a in zip(plans, arrays):
            at = event_tensors(a, p.n_steps, device)
            v = self.encoder.nodes(p.layout, at)
            v_parts.append(v)
            ev_parts.append(v[torch.as_tensor(p.layout.event_node, device=device)])
            if self.context is not None:
                ctx.append(self.context(at['context']))
        V = torch.cat(v_parts)                                   # [NT, d]
        EV = torch.cat(ev_parts)                                 # [sum steps, d]
        # ---- global entry table
        cat = lambda f: np.concatenate([f(k, p) for k, p in enumerate(plans)])   # noqa: E731
        e_owner = cat(lambda k, p: p.e_owner + n_off[k])
        e_other = cat(lambda k, p: p.e_other + n_off[k])
        e_step = cat(lambda k, p: p.e_step)
        e_event = cat(lambda k, p: p.e_step + v_off[k])
        e_plan = cat(lambda k, p: np.full(len(p.e_owner), k, np.int64))
        e_mrank = cat(lambda k, p: p.e_mrank)
        e_reldir = self.reldir(cat(lambda k, p: p.e_reldir))
        t_all = torch.as_tensor(np.concatenate([p.t for p in plans]), dtype=torch.float32, device=device)
        e_time = t_all[torch.as_tensor(e_event, device=device)]
        EF = torch.cat([self.rel_emb(torch.as_tensor(e_reldir, device=device)),
                        EV[torch.as_tensor(e_event, device=device)].to(self.rel_emb.weight.dtype)], -1)

        def edge_features(ent: np.ndarray) -> torch.Tensor:
            return EF[torch.as_tensor(ent, device=device)]

        # ---- snapshots needed: (step) for every cutoff of every plan
        snap_steps = np.unique(np.concatenate([p.cutoffs for p in plans]))
        max_steps = max(p.n_steps for p in plans)
        if cfg['use_memory']:
            sched = message_schedule(e_owner, e_step, e_plan, e_mrank, NT, max_steps)
            e_dt = np.concatenate([p.e_dt for p in plans])
            PHI = self.phi(torch.as_tensor(e_dt, dtype=torch.float32, device=device))
            snaps = memory_recurrence(sched, e_owner, e_other, EF, PHI, NT, self.d, snap_steps,
                                      self.message_function, self.memory_updater, cfg['aggregator'],
                                      bool(cfg['memory_update_at_start']), device)
            SN = torch.stack(snaps)                                  # [n_snap, NT, d]
        else:
            SN = None                                                # ablation: s_i(t) == 0
        SNf = SN.reshape(-1, self.d) if SN is not None else None

        def base(snap: np.ndarray, node: np.ndarray) -> torch.Tensor:
            nd = torch.as_tensor(node, device=device)
            if cfg['embedding_module'] == 'identity':
                return SNf[torch.as_tensor(snap * NT + node, device=device)]   # official IdentityEmbedding
            if SNf is None:
                return V[nd]
            return SNf[torch.as_tensor(snap * NT + node, device=device)] + V[nd]

        # ---- [FORECAST] readout items: per (plan, cutoff): latest event node + entity nodes so far
        q_rows, q_node, q_snap, q_step, q_t = [], [], [], [], []
        row = 0
        for k, p in enumerate(plans):
            ent = np.flatnonzero(p.node_type != EVENT_T)
            ent_first = p.node_first[ent]
            for c in p.cutoffs:
                si = int(np.searchsorted(snap_steps, c))
                ents = ent[: int(np.searchsorted(ent_first, c, side='right'))]
                nodes = np.concatenate([[p.layout.event_node[c]], ents]) + n_off[k]
                q_node.append(nodes)
                q_rows.append(np.full(len(nodes), row))
                q_snap.append(np.full(len(nodes), si))
                q_step.append(np.full(len(nodes), c))
                q_t.append(np.full(len(nodes), p.t[c]))
                row += 1
        q_node, q_rows, q_snap, q_step = (np.concatenate(x) for x in (q_node, q_rows, q_snap, q_step))
        q_tt = torch.as_tensor(np.concatenate(q_t), dtype=torch.float32, device=device)
        if cfg['embedding_module'] == 'identity':
            Z = base(q_snap, q_node)
        else:
            nbhd = TemporalNeighbourhood(e_owner, e_step, NT)
            Z = temporal_embedding(self.attention_models, self.phi, base, edge_features, nbhd, e_other, e_time,
                                   q_snap, q_node, q_step, q_tt, self.n_layers, self.n_neighbors)
        n_rows = row
        first = np.r_[True, q_rows[1:] != q_rows[:-1]]              # the latest event node of each row
        Zf = Z.float()
        # dense pooling (deterministic): scatter into [rows, Qmax, d]; slot 0 = latest event node,
        # slots 1.. = entity nodes U_t (agents, user, system, tools, artifacts) existing at t
        qmax = int(np.bincount(q_rows).max())
        col = np.arange(len(q_rows)) - np.searchsorted(q_rows, q_rows)
        flat = q_rows * qmax + col
        dense = Zf.new_zeros(n_rows * qmax, self.d).index_copy(0, torch.as_tensor(flat, device=device), Zf)
        dense = dense.view(n_rows, qmax, self.d)
        em = np.zeros(n_rows * qmax, bool)
        em[flat[~first]] = True
        emask = torch.as_tensor(em.reshape(n_rows, qmax, 1), device=device)
        cnt = emask.sum(1).to(Zf.dtype)                              # [rows, 1]
        mean = (dense * emask).sum(1) / cnt.clamp(min=1)
        mx = dense.masked_fill(~emask, float('-inf')).max(1).values
        mx = torch.where(cnt > 0, mx, torch.zeros_like(mx))
        z_last = dense[:, 0]
        parts = [mean, mx, z_last]
        if self.context is not None:
            per_plan = np.asarray([len(p.cutoffs) for p in plans])
            parts.append(torch.cat([c.unsqueeze(0).expand(int(n), -1) for c, n in zip(ctx, per_plan)]).to(mean.dtype))
        logits = fp32_head(self.head, torch.cat(parts, -1)).squeeze(-1)
        out = list(torch.split(logits, [len(p.cutoffs) for p in plans]))
        if return_state:
            return out, {'snapshots': SN, 'snap_steps': snap_steps, 'node_offsets': n_off, 'Z': Z,
                         'query_nodes': q_node, 'query_rows': q_rows}
        return out


# ======================================================================================
# Forecaster
# ======================================================================================
@register
class PropHunter(NeuralForecaster):
    """PropHunter = TGN for prefix-level forecasting (registered name 'prophunter')."""
    name = 'prophunter'

    def __init__(self, config: Mapping[str, Any], content: Optional[ContentEmbeddings] = None):
        cfg = dict(PROPHUNTER_DEFAULTS)
        cfg.update(config or {})
        check_tgn_cell(cfg)                                  # D5: refuse before any fitting work
        super().__init__(cfg, content)

    def build_module(self) -> nn.Module:
        return PropHunterNet(featurizer_dims(self.featurizer), self.config)

    def plan(self, ex: ObservedExecution, arrays: EventArrays, cutoffs: Sequence[int]) -> ExecutionPlan:
        return build_plan(ex, arrays, cutoffs, self.featurizer, bool(self.config['drop_dependency_edges']))

    def forward_execution(self, module: PropHunterNet, ex: ObservedExecution, arrays: EventArrays,
                          cutoffs: torch.Tensor, device: torch.device) -> torch.Tensor:
        return self.forward_batch(module, [ex], [arrays], [cutoffs], device)[0]

    def forward_batch(self, module: PropHunterNet, exs: Sequence[ObservedExecution], arrays: Sequence[EventArrays],
                      cutoffs: Sequence[torch.Tensor], device: torch.device) -> List[torch.Tensor]:
        """Lock-step processing of several executions (block-diagonal memory; executions never
        interact).  Returns one logit tensor per execution, aligned with its ``cutoffs``."""
        out: List[Optional[torch.Tensor]] = [None] * len(exs)
        plans, arrs, maps, which = [], [], [], []
        for i, (ex, a, c) in enumerate(zip(exs, arrays, cutoffs)):
            c = np.asarray(c.detach().cpu().numpy() if torch.is_tensor(c) else c, np.int64)
            if len(c) == 0:
                out[i] = torch.zeros(0, device=device)
                continue
            p = self.plan(ex, a, c)
            plans.append(p)
            arrs.append(a)
            maps.append(np.searchsorted(p.cutoffs, c))
            which.append(i)
        if plans:
            res = module.forward_plans(plans, arrs, device)
            for i, r, m in zip(which, res, maps):
                out[i] = r[torch.as_tensor(m, device=device)]
        return out

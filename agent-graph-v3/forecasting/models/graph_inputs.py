"""Node-input encoder shared by the two neural graph baselines (R-GCN, DyGFormer).

Both baselines read exactly the arrays produced by
:class:`forecasting.features.event_features.EventFeaturizer` (the fairness contract of the
framework) and turn them into one input vector per prefix-graph node:

event node e_s   act( W_ev [ E_type(etype_s) ; E_role(role_s) ; E_tool(tool_s) ; E_art(art_s) ;
                           scalars_s ; time_s ; W_c content_s ] )
entity node n    act( W_ent [ E_ntype(type_n) ; E_kind(vocab_n) ] )
                 where E_kind is the role / tool / artifact table of the entity's kind (shared with
                 the event-side tables, so the agent node 'researcher' and events acted by
                 'researcher' use the same role embedding); user / system nodes have no vocab
                 embedding (zero vector) and are identified by their node type.

Every event row depends only on events[0..s] (see EventFeaturizer) and every entity row only on
the entity key, so the node inputs of a prefix graph are prefix-safe.  The capacity-preserving
featurizer ablations (content / telemetry / time zeroed) act on these inputs unchanged.

The deployment context (task_family, topology vocab ids) is embedded by :class:`ContextEmbedding`
and given to the readout heads of both models.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from ..core.graph import NTYPE_ID, PrefixGraphBuilder, actor_entity
from ..core.schema import ObservedExecution
from ..features.event_features import SCALAR_NAMES, TIME_NAMES, EventArrays, EventFeaturizer


def fp32_head(head: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run a readout head in float32 even under bf16 autocast, so logits / scores are not quantized to
    bfloat16 (about 8 significant bits: ties that change AUPRC, the selection metric; the classical methods
    score in float64).  Audit 2026-12-13, fairness F4."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        return head(x.float())


def featurizer_dims(f: EventFeaturizer) -> Dict[str, int]:
    """Input sizes of a FITTED featurizer (identical after ``load_state``)."""
    return dict(n_event_types=f.n_event_types, n_role=len(f.role), n_tool=len(f.tool),
                n_artifact=len(f.artifact), n_node_types=f.n_node_types, n_scalar=len(SCALAR_NAMES),
                n_time=len(TIME_NAMES), content_dim=f.content_dim, n_family=len(f.family),
                n_topology=len(f.topology))


def event_tensors(a: EventArrays, n: int, device: torch.device) -> Dict[str, torch.Tensor]:
    """Rows 0..n-1 of the featurizer arrays as tensors (rows >= n are never touched)."""
    return {
        'etype': torch.as_tensor(a.etype[:n], device=device),
        'role': torch.as_tensor(a.role[:n], device=device),
        'tool': torch.as_tensor(a.tool[:n], device=device),
        'artifact': torch.as_tensor(a.artifact[:n], device=device),
        'scalars': torch.as_tensor(a.scalars[:n], device=device),
        'time': torch.as_tensor(a.time[:n], device=device),
        'content': torch.as_tensor(a.content[:n], device=device),
        't_rel': torch.as_tensor(a.t_rel[:n], device=device),
        'context': torch.as_tensor(a.context, device=device),
    }


@dataclass
class NodeLayout:
    """Where every prefix-graph node gets its input from (numpy, execution-local)."""
    n_nodes: int
    event_node: np.ndarray      # [n_events] node id of event s
    actor_node: np.ndarray      # [n_events] node id of the actor entity of event s
    entity_node: np.ndarray     # [n_ent] node ids of entity nodes
    entity_ntype: np.ndarray    # [n_ent] node-type id
    entity_vid: np.ndarray      # [n_ent] vocab id in the entity kind's vocabulary


def node_layout(b: PrefixGraphBuilder, ex: ObservedExecution, f: EventFeaturizer) -> NodeLayout:
    keys = b.node_key
    ev_node = np.full(b.n_events, -1, np.int64)
    ent = []
    for i, k in enumerate(keys):
        if k[0] == 'event':
            ev_node[k[1]] = i
        else:
            ent.append(i)
    ent = np.asarray(ent, np.int64)
    nt, vid = f.entity_ids([keys[i] for i in ent])
    actor = np.asarray([b.node_index[actor_entity(ex.events[s])] for s in range(b.n_events)], np.int64)
    assert (ev_node >= 0).all()
    return NodeLayout(len(keys), ev_node, actor, ent, nt.astype(np.int64), vid.astype(np.int64))


class NodeInputEncoder(nn.Module):
    """Type-specific input encoders for event and entity nodes (see module docstring)."""

    def __init__(self, dims: Dict[str, int], out_dim: int, cat_dim: int = 16, content_proj_dim: int = 64):
        super().__init__()
        self.out_dim, self.cat_dim = int(out_dim), int(cat_dim)
        self.etype = nn.Embedding(dims['n_event_types'], cat_dim)
        self.role = nn.Embedding(dims['n_role'], cat_dim)
        self.tool = nn.Embedding(dims['n_tool'], cat_dim)
        self.artifact = nn.Embedding(dims['n_artifact'], cat_dim)
        self.ntype = nn.Embedding(dims['n_node_types'], cat_dim)
        cdim = int(dims['content_dim'])
        self.content = nn.Linear(cdim, content_proj_dim) if cdim > 0 else None
        d_ev = 4 * cat_dim + dims['n_scalar'] + dims['n_time'] + (content_proj_dim if cdim > 0 else 0)
        self.event_in = nn.Linear(d_ev, out_dim)
        self.entity_in = nn.Linear(2 * cat_dim, out_dim)
        self.act = nn.ReLU()

    def events(self, a: Dict[str, torch.Tensor]) -> torch.Tensor:
        parts = [self.etype(a['etype']), self.role(a['role']), self.tool(a['tool']),
                 self.artifact(a['artifact']), a['scalars'], a['time']]
        if self.content is not None:
            parts.append(self.content(a['content']))
        return self.act(self.event_in(torch.cat(parts, -1)))

    def entities(self, ntype: torch.Tensor, vid: torch.Tensor) -> torch.Tensor:
        def pick(kind: str, table: nn.Embedding) -> torch.Tensor:
            m = (ntype == NTYPE_ID[kind])
            return table(torch.where(m, vid, torch.zeros_like(vid))) * m.unsqueeze(-1).to(table.weight.dtype)
        v = pick('agent', self.role) + pick('tool', self.tool) + pick('artifact', self.artifact)
        return self.act(self.entity_in(torch.cat([self.ntype(ntype), v], -1)))

    def nodes(self, layout: NodeLayout, a: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Input vectors of all ``layout.n_nodes`` nodes, in node-id order."""
        device = a['etype'].device
        xe = self.events(a)
        xn = self.entities(torch.as_tensor(layout.entity_ntype, device=device),
                           torch.as_tensor(layout.entity_vid, device=device)).to(xe.dtype)
        x = xe.new_zeros(layout.n_nodes, self.out_dim)
        x = x.index_copy(0, torch.as_tensor(layout.event_node, device=device), xe)
        if len(layout.entity_node):
            x = x.index_copy(0, torch.as_tensor(layout.entity_node, device=device), xn)
        return x


class ContextEmbedding(nn.Module):
    """Deployment context (task_family, topology) known before the first event."""

    def __init__(self, dims: Dict[str, int], dim: int):
        super().__init__()
        self.family = nn.Embedding(dims['n_family'], dim)
        self.topology = nn.Embedding(dims['n_topology'], dim)
        self.out_dim = 2 * int(dim)

    def forward(self, context_ids: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.family(context_ids[0]), self.topology(context_ids[1])], -1)

"""Prefix-bounded heterogeneous execution graph, built incrementally.

Mathematical definition (see docs/GRAPH.md for examples)
-------------------------------------------------------
For an execution with observed events e_0..e_{T-1}, the prefix graph at cutoff t is

    G_t = (V_t, E_t, phi, psi, tau)

V_t   = V^ent_t  U  V^ev_t
        V^ev_t  = {e_0..e_t}                      one EVENT node per observed event
        V^ent_t = entities referenced by e_0..e_t  persistent ENTITY nodes:
                  agent(role), tool(name), artifact(path), user, system
phi   : V_t -> node types {event, agent, tool, artifact, user, system}
E_t   = { (u, v, r, s) : the edge was created by event e_s, s <= t }   directed, typed
psi   : relation type r in RELATIONS
tau   : edge time = t_rel(e_s); edge event index = s

Each event e_s creates exactly the edges listed in :func:`event_edges`; this is a STAR
EXPANSION of the event's hyperedge (actor, event, tool / artifact / counterpart agent,
consumed events): every multi-entity event is represented by its own event node joined to
each participating entity by a typed edge, so no information is lost by pairwise
decomposition and no entity-entity clique edges are invented.

Because edges are only ever ADDED with s = index of the creating event and node existence is
defined by first reference, G_t is exactly the builder state after events 0..t.  Nothing about
e_{t+1..} -- nodes, edges, degrees, counts -- can influence G_t.  ``snapshot(t)`` on a builder fed
the whole execution is identical to the builder fed only the prefix (tested).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .schema import ROLE_SYSTEM, ROLE_USER, ObservedEvent, ObservedExecution

NODE_TYPES: Tuple[str, ...] = ('event', 'agent', 'tool', 'artifact', 'user', 'system')

#: Directed relation types.  Direction follows information flow where one exists.
RELATIONS: Tuple[str, ...] = (
    'acts',              # actor entity (agent / user / system) -> event
    'depends_on',        # consumed earlier event -> consuming event   (runtime dependency record)
    'next',              # previous event in the stream -> event        (chronological order)
    'next_same_actor',   # actor's previous event -> event              (per-actor sequence)
    'invokes',           # tool_call event -> tool
    'returns',           # tool -> tool_result event
    'reads',             # artifact -> tool_result event of a read (content delivered)
    'writes',            # tool_call event of a write -> artifact (content written)
    'references',        # event naming an artifact without moving its content: read request,
                         # write confirmation, handoff / submit report and source paths
    'handoff_from',      # sender agent -> agent_handoff event
    'handoff_to',        # agent_handoff event -> receiving agent
    'activates',         # topology_transition event -> agent whose stage starts
    'delivers',          # final_response event -> user
)
REL_ID = {r: i for i, r in enumerate(RELATIONS)}
NTYPE_ID = {n: i for i, n in enumerate(NODE_TYPES)}

READ_TOOLS = ('read_text_file', 'read_file', 'list_directory', 'search_files')
WRITE_TOOLS = ('write_file', 'edit_file', 'append_file')


@dataclass(frozen=True)
class Edge:
    src: int
    dst: int
    rel: int
    t_rel: float
    event_idx: int


def entity_key(kind: str, name: str) -> Tuple[str, str]:
    return (kind, name)


def actor_entity(ev: ObservedEvent) -> Tuple[str, str]:
    if ev.role == ROLE_USER:
        return ('user', 'user')
    if ev.role == ROLE_SYSTEM:
        return ('system', 'system')
    return ('agent', ev.role)


def event_edges(ev: ObservedEvent, prev_event: int, prev_same_actor: int) -> List[Tuple[Tuple, Tuple, str]]:
    """Edges created by event ``ev`` as (src_key, dst_key, relation) with node keys
    ``('event', idx)`` or ``(entity_kind, name)``.  Deterministic order."""
    me = ('event', ev.idx)
    out: List[Tuple[Tuple, Tuple, str]] = [(actor_entity(ev), me, 'acts')]
    for j in ev.depends_on:
        out.append((('event', j), me, 'depends_on'))
    if prev_event >= 0:
        out.append((('event', prev_event), me, 'next'))
    if prev_same_actor >= 0:
        out.append((('event', prev_same_actor), me, 'next_same_actor'))
    et = ev.event_type
    if et == 'tool_call' and ev.tool_name:
        out.append((me, ('tool', ev.tool_name), 'invokes'))
    if et == 'tool_result' and ev.tool_name:
        out.append((('tool', ev.tool_name), me, 'returns'))
    if ev.artifact_path and et in ('tool_call', 'tool_result'):
        # Information flows artifact -> tool_result for reads (the result carries the content)
        # and tool_call -> artifact for writes (the call carries the content).  The other side of
        # each pair (read request, write confirmation) only names the artifact: 'references'.
        art = ('artifact', ev.artifact_path)
        if ev.tool_name in WRITE_TOOLS and et == 'tool_call':
            out.append((me, art, 'writes'))
        elif ev.tool_name in READ_TOOLS and et == 'tool_result':
            out.append((art, me, 'reads'))
        else:
            out.append((me, art, 'references'))
    for p in ev.artifact_refs:
        out.append((me, ('artifact', p), 'references'))
    if et == 'agent_handoff':
        if ev.handoff_from:
            out.append((('agent', ev.handoff_from), me, 'handoff_from'))
        if ev.handoff_to:
            out.append((me, ('agent', ev.handoff_to), 'handoff_to'))
    if et == 'topology_transition' and ev.role not in (ROLE_SYSTEM, ROLE_USER):
        out.append((me, ('agent', ev.role), 'activates'))
    if et == 'final_response':
        out.append((me, ('user', 'user'), 'delivers'))
    return out


class PrefixGraphBuilder:
    """Incremental heterogeneous prefix graph.  Feed events in order with :meth:`add`."""

    def __init__(self):
        self.node_index: Dict[Tuple, int] = {}
        self.node_type: List[int] = []
        self.node_key: List[Tuple] = []
        self.node_first_event: List[int] = []
        self.edges: List[Edge] = []
        self.n_events = 0
        self._last_by_actor: Dict[Tuple, int] = {}
        self._edge_start: List[int] = []         # first edge index created by event s

    def _node(self, key: Tuple, s: int) -> int:
        i = self.node_index.get(key)
        if i is None:
            i = len(self.node_type)
            self.node_index[key] = i
            self.node_type.append(NTYPE_ID[key[0]])
            self.node_key.append(key)
            self.node_first_event.append(s)
        return i

    def add(self, ev: ObservedEvent) -> List[Edge]:
        """Add event ``ev`` (must be the next event); return the edges it created."""
        assert ev.idx == self.n_events, (ev.idx, self.n_events)
        s = ev.idx
        self._edge_start.append(len(self.edges))
        actor = actor_entity(ev)
        self._node(('event', s), s)
        new: List[Edge] = []
        for src, dst, rel in event_edges(ev, s - 1, self._last_by_actor.get(actor, -1)):
            e = Edge(self._node(src, s), self._node(dst, s), REL_ID[rel], ev.t_rel, s)
            new.append(e)
        self.edges.extend(new)
        self._last_by_actor[actor] = s
        self.n_events += 1
        return new

    def extend(self, events: Sequence[ObservedEvent]) -> 'PrefixGraphBuilder':
        for ev in events:
            self.add(ev)
        return self

    # ------------------------------------------------------------------ snapshots
    def num_nodes_at(self, t: int) -> int:
        """Nodes existing at cutoff t (node ids are assigned in first-reference order)."""
        return int(np.searchsorted(np.asarray(self.node_first_event), t, side='right'))

    def num_edges_at(self, t: int) -> int:
        return self._edge_start[t + 1] if t + 1 < len(self._edge_start) else len(self.edges)

    def snapshot(self, t: int) -> 'GraphSnapshot':
        """G_t as arrays.  Requires t < n_events."""
        assert 0 <= t < self.n_events
        nn = self.num_nodes_at(t)
        ne = self.num_edges_at(t)
        E = self.edges[:ne]
        return GraphSnapshot(
            t=t,
            node_type=np.asarray(self.node_type[:nn], np.int64),
            node_key=list(self.node_key[:nn]),
            node_first_event=np.asarray(self.node_first_event[:nn], np.int64),
            src=np.asarray([e.src for e in E], np.int64),
            dst=np.asarray([e.dst for e in E], np.int64),
            rel=np.asarray([e.rel for e in E], np.int64),
            edge_t=np.asarray([e.t_rel for e in E], np.float64),
            edge_event=np.asarray([e.event_idx for e in E], np.int64),
        )


@dataclass
class GraphSnapshot:
    t: int
    node_type: np.ndarray
    node_key: list
    node_first_event: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    rel: np.ndarray
    edge_t: np.ndarray
    edge_event: np.ndarray

    @property
    def num_nodes(self) -> int:
        return len(self.node_type)

    def event_node_ids(self) -> np.ndarray:
        """Node ids of event nodes, ordered by event index."""
        ids = [i for i, k in enumerate(self.node_key) if k[0] == 'event']
        return np.asarray(sorted(ids, key=lambda i: self.node_key[i][1]), np.int64)


def build_graph(ex: ObservedExecution) -> PrefixGraphBuilder:
    return PrefixGraphBuilder().extend(ex.events)


# ---------------------------------------------------------------- temporal interaction stream
@dataclass(frozen=True)
class Interaction:
    """One pairwise temporal interaction for CTDG models (TGN, DyGFormer).

    src, dst     node ids in the execution-local node numbering of PrefixGraphBuilder
    rel          relation id (``RELATIONS``)
    t_rel        interaction time (the creating event's relative time)
    event_idx    creating event; all interactions of one event form one processing batch
    """
    src: int
    dst: int
    rel: int
    t_rel: float
    event_idx: int


def interaction_stream(ex: ObservedExecution) -> Tuple[PrefixGraphBuilder, List[List[Interaction]]]:
    """Star-expanded interactions grouped by creating event: ``batches[s]`` are the
    interactions of event s (in deterministic order).  Uses the same node numbering as the
    prefix graph, so static and temporal models see identical node / relation sets."""
    b = PrefixGraphBuilder()
    batches: List[List[Interaction]] = []
    for ev in ex.events:
        batches.append([Interaction(e.src, e.dst, e.rel, e.t_rel, e.event_idx) for e in b.add(ev)])
    return b, batches

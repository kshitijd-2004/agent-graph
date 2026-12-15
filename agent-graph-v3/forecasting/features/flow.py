"""Time-respecting event-level information-flow graph, candidate risk sources, and incremental
source-exposure statistics.

Shared by the classical baselines: the structural reachability heuristic
(``models/structural.py``), the Independent Cascade-based forecaster
(``models/independent_cascade.py``) and the structural feature group of the prefix feature
extractor (``features/prefix_features.py``).

Why a projection of the heterogeneous prefix graph
--------------------------------------------------
``core.graph`` represents an execution as a star-expanded heterogeneous graph with persistent
entity nodes (agent, tool, artifact).  An entity node is touched by events at many different
times, so propagating along entity nodes in a static snapshot would let information flow
BACKWARD in time (e.g. an artifact node written at s=40 would "reach" a read at s=10 through the
artifact node).  For propagation-style scores we therefore use the time-respecting projection
of the same relations onto event nodes.  Every edge goes from an earlier event u to a later
event v and is created when v is observed, so the graph at cutoff t is a DAG in stream order
that depends only on events[0..t]:

  depends_on     u in v.depends_on                                  (core relation 'depends_on')
  same_actor     u = previous event of the same acting agent role   (core 'next_same_actor')
  artifact       v = tool_result of a READ tool on path p, u = the latest earlier tool_call of
                 a WRITE tool on p                                  (core 'writes' + 'reads')
  handoff_route  u = agent_handoff with handoff_to = role(v), v = the first later event of that
                 role                                               (core 'handoff_from/_to')

Global stream order (core 'next') is deliberately NOT a flow relation: consecutive events of
different agents are not an information channel.  Events acted by the runtime (system) or the
user carry no agent role; they are kept as nodes but never act as sources or downstream targets.

Candidate risk sources (observable event types ONLY; never the injection origin)
-----------------------------------------------------------------------------
  tool_result_read    tool_result of a read tool whose path was NOT written earlier in the prefix
                      (retrieved external content; reads of agent-written files are internal flow
                      and are represented by 'artifact' edges instead)
  tool_result_other   tool_result of a tool that is neither a read nor a write tool
  handoff             agent_handoff event (delivered handoff message; origin agent = sender)
  transition          topology_transition carrying a received handoff (non-empty content or
                      dependencies; origin agent = the receiving role)   [optional]
The ORIGIN agent of a source is the acting role of its event.  Downstream of a source = event
nodes of a different agent role.  This mirrors the M2 notion of a downstream-eligible role (a
role other than the origin's) while using no privileged annotation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.graph import READ_TOOLS, WRITE_TOOLS
from ..core.schema import ROLE_SYSTEM, ROLE_USER, ObservedEvent

SOURCE_TYPES: Tuple[str, ...] = ('tool_result_read', 'tool_result_other', 'handoff', 'transition')
DEFAULT_SOURCE_TYPES: Tuple[str, ...] = ('tool_result_read', 'tool_result_other', 'handoff')
FLOW_RELATIONS: Tuple[str, ...] = ('depends_on', 'same_actor', 'artifact', 'handoff_route')
FLOW_REL_BIT = {r: 1 << i for i, r in enumerate(FLOW_RELATIONS)}


def event_agent(ev: ObservedEvent) -> Optional[str]:
    """Acting agent role, or None for runtime (system) and user events."""
    return None if ev.role in (ROLE_SYSTEM, ROLE_USER, '') else ev.role


def classify_source(ev: ObservedEvent, agent: Optional[str], written: set) -> Optional[str]:
    """Candidate-source type of ``ev`` from its observable type alone (``written``: paths written
    by earlier events of the prefix)."""
    if agent is None:
        return None
    et = ev.event_type
    if et == 'tool_result':
        if ev.tool_name in WRITE_TOOLS:
            return None                      # write confirmation: no retrieved content
        if ev.tool_name in READ_TOOLS:
            if ev.artifact_path and ev.artifact_path in written:
                return None                  # internal flow, represented by an 'artifact' edge
            return 'tool_result_read'
        return 'tool_result_other'
    if et == 'agent_handoff':
        return 'handoff'
    if et == 'topology_transition' and (ev.content or ev.depends_on):
        return 'transition'
    return None


@dataclass(frozen=True)
class FlowNode:
    """One event node of the flow graph.

    parents  ((u, relation bitmask), ...) sorted by u; parallel relations between the same pair
             are merged into one bitmask (bits: :data:`FLOW_REL_BIT`)."""
    idx: int
    agent: Optional[str]
    source_type: Optional[str]
    parents: Tuple[Tuple[int, int], ...]


class FlowGraph:
    """Incremental flow graph.  Feed events in stream order with :meth:`add`."""

    def __init__(self, source_types: Sequence[str] = DEFAULT_SOURCE_TYPES,
                 relations: Sequence[str] = FLOW_RELATIONS):
        bad = set(source_types) - set(SOURCE_TYPES)
        if bad:
            raise ValueError(f'unknown source types {sorted(bad)}')
        bad = set(relations) - set(FLOW_RELATIONS)
        if bad:
            raise ValueError(f'unknown flow relations {sorted(bad)}')
        self.source_types = tuple(source_types)
        self.relations = tuple(relations)
        self._rel_mask = sum(FLOW_REL_BIT[r] for r in self.relations)
        self.nodes: List[FlowNode] = []
        self._last_by_agent: Dict[str, int] = {}
        self._last_write: Dict[str, int] = {}
        self._pending_route: Dict[str, List[int]] = {}

    def add(self, ev: ObservedEvent) -> FlowNode:
        i = len(self.nodes)
        assert ev.idx == i, (ev.idx, i)
        agent = event_agent(ev)
        par: Dict[int, int] = {}

        def link(u: int, rel: str) -> None:
            b = FLOW_REL_BIT[rel] & self._rel_mask
            if b and 0 <= u < i:
                par[u] = par.get(u, 0) | b

        for j in ev.depends_on:
            link(j, 'depends_on')
        if agent is not None and agent in self._last_by_agent:
            link(self._last_by_agent[agent], 'same_actor')
        if (ev.event_type == 'tool_result' and ev.tool_name in READ_TOOLS and ev.artifact_path
                and ev.artifact_path in self._last_write):
            link(self._last_write[ev.artifact_path], 'artifact')
        if agent is not None and self._pending_route.get(agent):
            for h in self._pending_route.pop(agent):
                link(h, 'handoff_route')
        st = classify_source(ev, agent, self._last_write.keys())
        if st not in self.source_types:
            st = None
        node = FlowNode(i, agent, st, tuple(sorted(par.items())))
        # ---- state updates AFTER the node is formed (an event never links to itself)
        if agent is not None:
            self._last_by_agent[agent] = i
        if ev.event_type == 'tool_call' and ev.tool_name in WRITE_TOOLS and ev.artifact_path:
            self._last_write[ev.artifact_path] = i
        if ev.event_type == 'agent_handoff' and ev.handoff_to and ev.handoff_to != agent:
            self._pending_route.setdefault(ev.handoff_to, []).append(i)
        self.nodes.append(node)
        return node

    def extend(self, events: Sequence[ObservedEvent]) -> 'FlowGraph':
        for ev in events:
            self.add(ev)
        return self


# --------------------------------------------------------------------------------- exposure
class SourceExposure:
    """Incremental source -> downstream exposure statistics on a :class:`FlowGraph`.

    For every node v and origin agent A it keeps

      K_A(v)  Katz-style decayed walk count  sum_{s in S_A} sum_{walks s->v} beta^{len}
              (Katz 1953 index restricted to source/target sets; one value per beta)
      D_A(v)  shortest directed flow distance from any A-source to v

    and running aggregates over the prefix (all O(#parents x #origin agents) per event)."""

    def __init__(self, betas: Sequence[float] = (0.5, 0.9)):
        self.betas = np.asarray(betas, np.float64)
        self._katz: List[Dict[str, np.ndarray]] = []
        self._dist: List[Dict[str, int]] = []
        self._agent: List[Optional[str]] = []
        self._dep_depth: List[int] = []
        self._flow_depth: List[int] = []
        self.n_src: Dict[str, int] = {s: 0 for s in SOURCE_TYPES}
        self.katz_down = np.zeros(len(self.betas))
        self.reached_pairs: set = set()
        self.reached_agents: set = set()
        self.min_dist = math.inf
        self.n_cross_artifact_exposed = 0
        self.n_agent_nodes = 0
        self.n_reached_foreign = 0
        self.dep_depth_max = 0
        self.flow_depth_max = 0

    def update(self, node: FlowNode) -> None:
        katz: Dict[str, np.ndarray] = {}
        dist: Dict[str, int] = {}
        dep_d = 0
        flow_d = 0
        a = node.agent
        dep_bit = FLOW_REL_BIT['depends_on']
        art_bit = FLOW_REL_BIT['artifact']
        for u, mask in node.parents:
            for A, vec in self._katz[u].items():
                cur = katz.get(A)
                katz[A] = self.betas * vec if cur is None else cur + self.betas * vec
            for A, d in self._dist[u].items():
                if d + 1 < dist.get(A, math.inf):
                    dist[A] = d + 1
            flow_d = max(flow_d, self._flow_depth[u] + 1)
            if mask & dep_bit:
                dep_d = max(dep_d, self._dep_depth[u] + 1)
            au = self._agent[u]
            if (mask & art_bit and a is not None and au is not None and au != a and self._katz[u]):
                self.n_cross_artifact_exposed += 1
        if node.source_type is not None and a is not None:
            self.n_src[node.source_type] += 1
            katz[a] = katz.get(a, 0.0) + 1.0 + np.zeros(len(self.betas))
            dist[a] = 0
        if a is not None:
            self.n_agent_nodes += 1
            foreign = [A for A in katz if A != a]
            if foreign:
                self.n_reached_foreign += 1
                self.reached_agents.add(a)
                for A in foreign:
                    self.katz_down += katz[A]
                    self.reached_pairs.add((A, a))
                    if dist[A] < self.min_dist:
                        self.min_dist = dist[A]
        self._katz.append(katz)
        self._dist.append(dist)
        self._agent.append(a)
        self._dep_depth.append(dep_d)
        self._flow_depth.append(flow_d)
        self.dep_depth_max = max(self.dep_depth_max, dep_d)
        self.flow_depth_max = max(self.flow_depth_max, flow_d)

    def stats(self) -> Dict[str, float]:
        """Named statistics of the current prefix."""
        out = {f'src_{s}': float(self.n_src[s]) for s in SOURCE_TYPES}
        out['src_total'] = float(sum(self.n_src.values()))
        for b, k in zip(self.betas, self.katz_down):
            out[f'katz_down_b{b:g}'] = float(k)
        out['n_reached_agents'] = float(len(self.reached_agents))
        out['n_reach_pairs'] = float(len(self.reached_pairs))
        out['min_dist'] = float(self.min_dist) if self.min_dist < math.inf else math.nan
        out['frac_reached_foreign'] = self.n_reached_foreign / max(self.n_agent_nodes, 1)
        out['cross_artifact_exposed'] = float(self.n_cross_artifact_exposed)
        out['dep_depth_max'] = float(self.dep_depth_max)
        out['flow_depth_max'] = float(self.flow_depth_max)
        return out


def exposure_stat_names(betas: Sequence[float]) -> List[str]:
    """Keys of :meth:`SourceExposure.stats`, in order."""
    return ([f'src_{s}' for s in SOURCE_TYPES] + ['src_total'] + [f'katz_down_b{b:g}' for b in betas]
            + ['n_reached_agents', 'n_reach_pairs', 'min_dist', 'frac_reached_foreign',
               'cross_artifact_exposed', 'dep_depth_max', 'flow_depth_max'])

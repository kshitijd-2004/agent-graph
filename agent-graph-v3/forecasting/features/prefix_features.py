"""Incremental prefix feature extractor for the classical baselines (operational-telemetry
XGBoost and full-feature XGBoost).

Every feature row at cutoff t is a function of ``ex.events[0..t]``, ``ex.context`` and of
preprocessing state fitted on TRAINING executions only (vocabularies, content PCA).  The extractor
walks the prefix ONCE, updating O(1)-amortized per-event state, and emits a row whenever a
requested cutoff is reached; nothing is recomputed per cutoff and nothing is derived from the
completed execution (its length, final response, duration).  It never reads events after
``max(cutoffs)`` (it truncates the execution first), uses no uid, trace id, EvalMeta or label, and
creates fresh state for every execution.

Feature groups (ablation units; see docs/BASELINES_CLASSICAL.md for the full list)
----------------------------------------------------------------------------------
structural  heterogeneous prefix-graph statistics (core.graph): node / edge counts by type,
            degree statistics, dependency-DAG depth, fan-in / fan-out, and source-exposure
            statistics on the time-respecting flow graph (features.flow): candidate sources by
            type, Katz-decayed downstream exposure, reached agents, minimum source distance,
            cross-agent artifact exposure.
temporal    relative elapsed time, inter-event gap statistics (overall and per event type),
            event rate, time since the last event of each main type.
telemetry   conventional runtime telemetry: event counts by type, tool calls by tool, tool
            errors, per-role event counts, active agents, stage_event_index, content LENGTH
            statistics (lengths only -- no content semantics).
roles       agent-role interactions: handoff counts by (sender, receiver) role pair, activated
            roles, reciprocal handoff pairs, role re-activations, transition modes.
artifacts   tool / artifact interactions: reads and writes, distinct artifacts, overwrites
            (same / cross agent), cross-agent artifact sharing, external vs internal reads.
content     train-fit PCA of the shared ContentEmbeddings object, pooled per event type
            (mean / max / last).  The only group that reads content semantics.
dependency  observable dependency patterns: cross-agent dependency edges, handoff->transition
            links, fan-in events / transitions, upstream-agent counts, agent switches along
            dependency paths, dependency gaps.
context     deployment context one-hots (task_family, topology; ObservedExecution.context).

Missing / undefined values are NaN (XGBoost's sparsity-aware split finding learns a default
direction for them).
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.content import ContentEmbeddings
from ..core.graph import NODE_TYPES, READ_TOOLS, RELATIONS, WRITE_TOOLS, PrefixGraphBuilder
from ..core.schema import EVENT_TYPES, ObservedEvent, ObservedExecution
from .flow import DEFAULT_SOURCE_TYPES, FlowGraph, SourceExposure, event_agent, exposure_stat_names

GROUPS: Tuple[str, ...] = ('structural', 'temporal', 'telemetry', 'roles', 'artifacts', 'content',
                           'dependency', 'context')
CONTENT_FREE_GROUPS: Tuple[str, ...] = tuple(g for g in GROUPS if g != 'content')
TELEMETRY_GROUPS: Tuple[str, ...] = ('telemetry', 'temporal', 'context')
TIME_TYPES: Tuple[str, ...] = ('reasoning', 'tool_call', 'tool_result', 'agent_handoff', 'topology_transition')
POOL_TYPES: Tuple[str, ...] = ('all',) + TIME_TYPES
TRANSITION_MODES: Tuple[str, ...] = ('agent_initiated', 'orchestrator_controlled')
EXPOSURE_BETAS: Tuple[float, ...] = (0.5, 0.9)
OTHER = '<other>'
NONE = '<none>'

EXTRACTOR_DEFAULTS: Dict = {'groups': list(CONTENT_FREE_GROUPS), 'pca_dim': 8, 'pca_max_rows': 50000,
                            'max_tools': 24, 'max_roles': 16, 'max_pairs': 24, 'seed': 0}

_NT = {n: i for i, n in enumerate(NODE_TYPES)}
_TT = {t: i for i, t in enumerate(TIME_TYPES)}
_ET = {t: i for i, t in enumerate(EVENT_TYPES)}
_POOL = {t: i for i, t in enumerate(POOL_TYPES)}
_EXPO_KEYS = [k for k in exposure_stat_names(EXPOSURE_BETAS) if k != 'dep_depth_max']


# ------------------------------------------------------------------------------ preprocessing
class TopVocab:
    """Most frequent tokens of the TRAINING data (ties by name), capped; others -> OTHER."""

    def __init__(self, items: Sequence[str] = ()):
        self.items: List[str] = list(items)
        self._pos = {t: i for i, t in enumerate(self.items)}

    @classmethod
    def fit(cls, counts: Mapping[str, int], cap: int) -> 'TopVocab':
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: int(cap)]
        return cls(sorted(k for k, _ in top))

    def index(self, tok: Optional[str]) -> int:
        """Position of ``tok``; ``len(items)`` (the OTHER slot) for unseen tokens."""
        return self._pos.get(tok, len(self.items))

    def __len__(self) -> int:
        return len(self.items) + 1

    def names(self) -> List[str]:
        return self.items + [OTHER]


class TrainPCA:
    """PCA fitted on TRAINING rows only (seeded subsample), with deterministic component signs
    and per-component standardization of the training projections."""

    def __init__(self, dim: int):
        self.dim = int(dim)
        self.mean: Optional[np.ndarray] = None
        self.components: Optional[np.ndarray] = None    # [dim, D]
        self.scale: Optional[np.ndarray] = None         # [dim]

    def fit(self, X: np.ndarray) -> 'TrainPCA':
        X = np.asarray(X, np.float64)
        D = X.shape[1]
        self.mean = X.mean(0) if len(X) else np.zeros(D)
        comp = np.zeros((self.dim, D))
        if len(X) > 1 and D > 0:
            _, _, vt = np.linalg.svd(X - self.mean, full_matrices=False)
            k = min(self.dim, vt.shape[0])
            v = vt[:k]
            sgn = np.sign(v[np.arange(k), np.abs(v).argmax(1)])
            sgn[sgn == 0] = 1.0
            comp[:k] = v * sgn[:, None]
        self.components = comp
        proj = (X - self.mean) @ comp.T if len(X) else np.zeros((0, self.dim))
        sd = proj.std(0) if len(X) else np.ones(self.dim)
        self.scale = np.where(sd > 1e-12, sd, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Row-wise projection.  Each row is projected by its own vector-matrix product so that an
        event's projection is bit-identical in every prefix (a single GEMM over the whole prefix
        can differ in the last ulp depending on the number of rows)."""
        X = np.asarray(X, np.float64)
        ct = np.ascontiguousarray(self.components.T)
        out = np.empty((len(X), self.dim))
        for i in range(len(X)):
            out[i] = (X[i] - self.mean) @ ct
        return out / self.scale

    def state(self) -> Dict[str, np.ndarray]:
        return {'mean': self.mean, 'components': self.components, 'scale': self.scale}

    @classmethod
    def from_state(cls, s: Mapping[str, np.ndarray]) -> 'TrainPCA':
        p = cls(np.asarray(s['components']).shape[0])
        p.mean = np.asarray(s['mean'], np.float64)
        p.components = np.asarray(s['components'], np.float64)
        p.scale = np.asarray(s['scale'], np.float64)
        return p


def training_prefixes(executions: Iterable[ObservedExecution],
                      cutoffs_by_uid: Optional[Mapping[str, Sequence[int]]] = None) -> List[ObservedExecution]:
    """Training executions truncated at their largest instance cutoff (preprocessing sees exactly
    the inputs the model is trained on).  Executions without instances are dropped."""
    out = []
    for ex in executions:
        if cutoffs_by_uid is None:
            out.append(ex)
        elif cutoffs_by_uid.get(ex.uid):
            out.append(ex.prefix(int(max(cutoffs_by_uid[ex.uid]))))
    return out


def fit_content_pca(prefixes: Sequence[ObservedExecution], content: ContentEmbeddings, dim: int,
                    max_rows: int, seed: int, select=None) -> TrainPCA:
    """PCA of event embeddings of TRAINING prefixes.  ``select(ex) -> bool mask`` restricts the
    rows (e.g. source events only).  At most ``ceil(max_rows / n_exec)`` rows per execution,
    drawn with a seeded generator, so memory stays bounded on the full corpus."""
    rng = np.random.default_rng(seed)
    per = max(1, int(math.ceil(max_rows / max(len(prefixes), 1))))
    rows = []
    for ex in prefixes:
        E = np.asarray(content.event_matrix(ex), np.float64)
        if select is not None:
            E = E[np.asarray(select(ex), bool)]
        if len(E) > per:
            E = E[np.sort(rng.choice(len(E), per, replace=False))]
        rows.append(E)
    X = np.concatenate(rows) if rows else np.zeros((0, content.dim))
    return TrainPCA(dim).fit(X)


# ------------------------------------------------------------------------------- extractor
class PrefixFeatureExtractor:
    def __init__(self, groups: Sequence[str] = CONTENT_FREE_GROUPS, pca_dim: int = 8,
                 pca_max_rows: int = 50000, max_tools: int = 24, max_roles: int = 16,
                 max_pairs: int = 24, seed: int = 0):
        bad = [g for g in groups if g not in GROUPS]
        if bad:
            raise ValueError(f'unknown feature groups {bad}; known: {GROUPS}')
        if not groups:
            raise ValueError('at least one feature group is required')
        self.groups = tuple(g for g in GROUPS if g in set(groups))     # canonical order
        self.pca_dim = int(pca_dim)
        self.pca_max_rows = int(pca_max_rows)
        self.max_tools, self.max_roles, self.max_pairs = int(max_tools), int(max_roles), int(max_pairs)
        self.seed = int(seed)
        self.tools = TopVocab()
        self.roles = TopVocab()
        self.pairs = TopVocab()
        self.families = TopVocab()
        self.topologies = TopVocab()
        self.pca: Optional[TrainPCA] = None
        self.fitted = False
        self._names: Optional[List[str]] = None
        self._slices: Optional[Dict[str, slice]] = None

    @property
    def uses_content(self) -> bool:
        return 'content' in self.groups

    @classmethod
    def from_config(cls, cfg: Mapping) -> 'PrefixFeatureExtractor':
        c = dict(EXTRACTOR_DEFAULTS)
        c.update({k: cfg[k] for k in EXTRACTOR_DEFAULTS if k in cfg})
        return cls(c['groups'], c['pca_dim'], c['pca_max_rows'], c['max_tools'], c['max_roles'],
                   c['max_pairs'], c['seed'])

    # ------------------------------------------------------------------ fitting (train only)
    def fit(self, executions: Iterable[ObservedExecution],
            cutoffs_by_uid: Optional[Mapping[str, Sequence[int]]] = None,
            content: Optional[ContentEmbeddings] = None) -> 'PrefixFeatureExtractor':
        prefixes = training_prefixes(executions, cutoffs_by_uid)
        tools: Dict[str, int] = {}
        roles: Dict[str, int] = {}
        pairs: Dict[str, int] = {}
        fams: Dict[str, int] = {}
        topos: Dict[str, int] = {}
        for ex in prefixes:
            for k, d in (('task_family', fams), ('topology', topos)):
                v = ex.context.get(k)
                if v is not None:
                    d[v] = d.get(v, 0) + 1
            for ev in ex.events:
                if ev.event_type == 'tool_call' and ev.tool_name:
                    tools[ev.tool_name] = tools.get(ev.tool_name, 0) + 1
                a = event_agent(ev)
                if a is not None:
                    roles[a] = roles.get(a, 0) + 1
                if ev.event_type == 'agent_handoff':
                    p = _pair_key(ev)
                    pairs[p] = pairs.get(p, 0) + 1
        self.tools = TopVocab.fit(tools, self.max_tools)
        self.roles = TopVocab.fit(roles, self.max_roles)
        self.pairs = TopVocab.fit(pairs, self.max_pairs)
        self.families = TopVocab.fit(fams, 64)
        self.topologies = TopVocab.fit(topos, 64)
        if self.uses_content:
            if content is None:
                raise ValueError("feature group 'content' requires a ContentEmbeddings object")
            self.pca = fit_content_pca(prefixes, content, self.pca_dim, self.pca_max_rows, self.seed)
        self.fitted = True
        self._names = None
        return self

    # ------------------------------------------------------------------ names
    def _build_names(self) -> None:
        names: List[str] = []
        slices: Dict[str, slice] = {}
        for g in self.groups:
            start = len(names)
            names.extend(getattr(self, f'_names_{g}')())
            slices[g] = slice(start, len(names))
        self._names, self._slices = names, slices

    @property
    def feature_names(self) -> List[str]:
        if self._names is None:
            self._build_names()
        return list(self._names)

    @property
    def group_slices(self) -> Dict[str, slice]:
        if self._slices is None:
            self._build_names()
        return dict(self._slices)

    def _names_structural(self) -> List[str]:
        return (['g_n_nodes'] + [f'g_n_node_{n}' for n in NODE_TYPES] + ['g_n_edges']
                + [f'g_n_edge_{r}' for r in RELATIONS]
                + ['g_deg_mean', 'g_deg_std', 'g_indeg_max', 'g_outdeg_max', 'g_deg_max_agent',
                   'g_deg_max_tool', 'g_deg_max_artifact', 'g_dep_depth_max', 'g_dep_fanin_max',
                   'g_dep_fanout_max'] + [f'g_x_{k}' for k in _EXPO_KEYS])

    def _names_temporal(self) -> List[str]:
        return (['t_elapsed', 't_gap_mean', 't_gap_std', 't_gap_max', 't_gap_last', 't_rate']
                + [f't_gap_{s}_{tt}' for tt in TIME_TYPES for s in ('mean', 'max', 'last')]
                + [f't_since_{tt}' for tt in TIME_TYPES])

    def _names_telemetry(self) -> List[str]:
        return (['o_n_events'] + [f'o_n_{e}' for e in EVENT_TYPES]
                + [f'o_n_tool_call_{t}' for t in self.tools.names()]
                + ['o_n_tool_errors', 'o_frac_tool_errors']
                + [f'o_n_role_{r}' for r in self.roles.names()]
                + ['o_n_agents_active', 'o_max_events_per_agent', 'o_events_current_agent']
                + [f'o_cur_role_{r}' for r in self.roles.names() + [NONE]]
                + ['o_sei_last', 'o_sei_max', 'o_len_total', 'o_len_mean', 'o_len_max', 'o_len_last']
                + [f'o_len_{s}_{tt}' for tt in TIME_TYPES for s in ('mean', 'max', 'last')])

    def _names_roles(self) -> List[str]:
        return ([f'r_hpair_{p}' for p in self.pairs.names()]
                + ['r_n_distinct_hpairs', 'r_n_reciprocal_hpairs']
                + [f'r_active_{r}' for r in self.roles.names()]
                + ['r_n_role_reactivations', 'r_max_handoffs_per_role', 'r_n_distinct_trans_pairs']
                + [f'r_n_trans_{m}' for m in TRANSITION_MODES + (OTHER,)])

    def _names_artifacts(self) -> List[str]:
        return ['a_n_reads', 'a_n_writes', 'a_n_distinct_read', 'a_n_distinct_written',
                'a_max_reads_per_artifact', 'a_n_overwrites', 'a_n_overwrites_cross',
                'a_n_reads_external', 'a_n_reads_internal', 'a_n_cross_agent_reads',
                'a_n_shared_artifacts', 'a_n_read_after_own_write', 'a_n_refs',
                'a_n_distinct_tools', 'a_n_distinct_artifacts']

    def _names_content(self) -> List[str]:
        return [f'c_{p}_{s}_{j}' for p in POOL_TYPES for s in ('mean', 'max', 'last') for j in range(self.pca_dim)]

    def _names_dependency(self) -> List[str]:
        return ['d_n_dep_edges', 'd_n_cross_agent_dep_edges', 'd_n_handoff_transition_deps',
                'd_n_fanin_events', 'd_n_fanin_transitions', 'd_n_multi_agent_dep_events',
                'd_max_upstream_agents', 'd_last_upstream_agents', 'd_max_agent_switches',
                'd_dep_gap_mean', 'd_dep_gap_max', 'd_n_root_events', 'd_mean_deps_per_event']

    def _names_context(self) -> List[str]:
        return ([f'ctx_family_{f}' for f in self.families.names()]
                + [f'ctx_topology_{t}' for t in self.topologies.names()])

    # ------------------------------------------------------------------ transform
    def transform(self, ex: ObservedExecution, cutoffs: Sequence[int],
                  content: Optional[ContentEmbeddings] = None) -> np.ndarray:
        """Feature rows [len(cutoffs), n_features] (any cutoff order; rows follow ``cutoffs``)."""
        if not self.fitted:
            raise RuntimeError('PrefixFeatureExtractor.transform before fit')
        cut = np.asarray(list(cutoffs), np.int64)
        F = len(self.feature_names)
        out = np.empty((len(cut), F), np.float64)
        if len(cut) == 0:
            return out
        order = np.argsort(cut, kind='mergesort')
        tmax = int(cut[order[-1]])
        if not 0 <= int(cut[order[0]]) <= tmax < len(ex.events):
            raise IndexError(f'cutoffs out of range for an execution with {len(ex.events)} events')
        pre = ex.prefix(tmax)                     # nothing after the last cutoff is ever read
        Z = None
        if self.uses_content:
            if content is None:
                raise ValueError("feature group 'content' requires a ContentEmbeddings object")
            Z = self.pca.transform(content.event_matrix(pre))
        st = _State(self, pre.context)
        k = 0
        for i, ev in enumerate(pre.events):
            st.update(ev, None if Z is None else Z[i])
            while k < len(order) and cut[order[k]] == i:
                out[order[k]] = st.emit()
                k += 1
        return out

    # ------------------------------------------------------------------ persistence
    def state(self) -> Tuple[dict, Dict[str, np.ndarray]]:
        meta = {'groups': list(self.groups), 'pca_dim': self.pca_dim, 'pca_max_rows': self.pca_max_rows,
                'max_tools': self.max_tools, 'max_roles': self.max_roles, 'max_pairs': self.max_pairs,
                'seed': self.seed, 'tools': self.tools.items, 'roles': self.roles.items,
                'pairs': self.pairs.items, 'families': self.families.items,
                'topologies': self.topologies.items, 'fitted': self.fitted}
        arrays = {f'pca_{k}': v for k, v in self.pca.state().items()} if self.pca is not None else {}
        return meta, arrays

    @classmethod
    def from_state(cls, meta: Mapping, arrays: Mapping[str, np.ndarray]) -> 'PrefixFeatureExtractor':
        x = cls(meta['groups'], meta['pca_dim'], meta['pca_max_rows'], meta['max_tools'],
                meta['max_roles'], meta['max_pairs'], meta['seed'])
        x.tools, x.roles, x.pairs = TopVocab(meta['tools']), TopVocab(meta['roles']), TopVocab(meta['pairs'])
        x.families, x.topologies = TopVocab(meta['families']), TopVocab(meta['topologies'])
        if 'pca_components' in arrays:
            x.pca = TrainPCA.from_state({k[4:]: v for k, v in arrays.items() if k.startswith('pca_')})
        x.fitted = bool(meta['fitted'])
        return x


def _pair_key(ev: ObservedEvent) -> str:
    return f"{ev.handoff_from or ev.role}__{ev.handoff_to or '?'}"


def _nan_div(a: float, b: float) -> float:
    return a / b if b else math.nan


# ------------------------------------------------------------------------------ per-prefix state
class _State:
    """Running state of one execution prefix.  Created fresh per execution."""

    def __init__(self, x: PrefixFeatureExtractor, context: Mapping[str, str]):
        self.x = x
        self.g = set(x.groups)
        self.n = 0
        self.agents: List[Optional[str]] = []
        self.etypes: List[str] = []
        if 'structural' in self.g:
            self.gb = PrefixGraphBuilder()
            self.n_node_type = np.zeros(len(NODE_TYPES))
            self.n_edge_rel = np.zeros(len(RELATIONS))
            self.indeg: List[int] = []
            self.outdeg: List[int] = []
            self.deg_sq = 0.0
            self.indeg_max = self.outdeg_max = 0
            self.deg_max_type = np.zeros(len(NODE_TYPES))
            self.dep_depth: List[int] = []
            self.dep_depth_max = 0
            self.dep_fanin_max = 0
            self.fanout: List[int] = []
            self.fanout_max = 0
            self.flow = FlowGraph(DEFAULT_SOURCE_TYPES)
            self.expo = SourceExposure(EXPOSURE_BETAS)
        if 'temporal' in self.g:
            self.prev_t: Optional[float] = None
            self.elapsed = 0.0
            self.gn, self.gsum, self.gsq, self.gmax, self.glast = 0, 0.0, 0.0, math.nan, math.nan
            nt = len(TIME_TYPES)
            self.tg_n = np.zeros(nt)
            self.tg_sum = np.zeros(nt)
            self.tg_max = np.full(nt, math.nan)
            self.tg_last = np.full(nt, math.nan)
            self.t_last_type = np.full(nt, math.nan)
        if 'telemetry' in self.g:
            self.n_type = np.zeros(len(EVENT_TYPES))
            self.n_tool = np.zeros(len(x.tools))
            self.n_err = 0
            self.n_role = np.zeros(len(x.roles))
            self.per_agent: Dict[str, int] = {}
            self.sei_last = math.nan
            self.sei_max = math.nan
            self.len_total = 0.0
            self.len_max = 0.0
            self.len_last = 0.0
            nt = len(TIME_TYPES)
            self.len_n = np.zeros(nt)
            self.len_sum = np.zeros(nt)
            self.len_tmax = np.full(nt, math.nan)
            self.len_tlast = np.full(nt, math.nan)
        if 'roles' in self.g:
            self.hpair = np.zeros(len(x.pairs))
            self.seen_pairs: set = set()
            self.n_recip = 0
            self.role_active = np.zeros(len(x.roles))
            self.trans_per_role: Dict[str, int] = {}
            self.n_react = 0
            self.handoffs_per_role: Dict[str, int] = {}
            self.trans_pairs: set = set()
            self.trans_mode = np.zeros(len(TRANSITION_MODES) + 1)
        if 'artifacts' in self.g:
            self.reads = self.writes = 0
            self.read_count: Dict[str, int] = {}
            self.writers: Dict[str, set] = {}
            self.last_writer: Dict[str, Optional[str]] = {}
            self.overwrites = self.overwrites_cross = 0
            self.reads_ext = self.reads_int = self.cross_reads = self.read_own = 0
            self.shared: set = set()
            self.n_refs = 0
            self.tools_seen: set = set()
            self.arts_seen: set = set()
        if 'content' in self.g:
            k = x.pca_dim
            npool = len(POOL_TYPES)
            self.c_n = np.zeros(npool)
            self.c_sum = np.zeros((npool, k))
            self.c_max = np.full((npool, k), -np.inf)
            self.c_last = np.full((npool, k), math.nan)
        if 'dependency' in self.g:
            self.d_edges = self.d_cross = self.d_h2t = self.d_fanin = self.d_fanin_tr = self.d_multi = 0
            self.anc: List[int] = []
            self.switch: List[int] = []
            self.agent_bit: Dict[str, int] = {}
            self.d_max_up = 0
            self.d_last_up = 0
            self.d_max_sw = 0
            self.d_gap_sum = 0.0
            self.d_gap_max = math.nan
            self.d_roots = 0
        if 'context' in self.g:
            fam = np.zeros(len(x.families))
            fam[x.families.index(context.get('task_family'))] = 1.0
            top = np.zeros(len(x.topologies))
            top[x.topologies.index(context.get('topology'))] = 1.0
            self.ctx_row = np.concatenate([fam, top])

    # -------------------------------------------------------------------- update
    def update(self, ev: ObservedEvent, z: Optional[np.ndarray]) -> None:
        i = self.n
        assert ev.idx == i
        a = event_agent(ev)
        if 'structural' in self.g:
            self._u_structural(ev)
        if 'temporal' in self.g:
            self._u_temporal(ev, i)
        if 'telemetry' in self.g:
            self._u_telemetry(ev, a)
        if 'roles' in self.g:
            self._u_roles(ev, a)
        if 'artifacts' in self.g:
            self._u_artifacts(ev, a)
        if 'content' in self.g:
            self._u_content(ev, z)
        if 'dependency' in self.g:
            self._u_dependency(ev, a, i)
        self.agents.append(a)
        self.etypes.append(ev.event_type)
        self.n += 1

    def _u_structural(self, ev: ObservedEvent) -> None:
        gb = self.gb
        n0 = len(gb.node_type)
        edges = gb.add(ev)
        for v in range(n0, len(gb.node_type)):
            self.n_node_type[gb.node_type[v]] += 1
            self.indeg.append(0)
            self.outdeg.append(0)
        for e in edges:
            self.n_edge_rel[e.rel] += 1
            for v, is_out in ((e.src, True), (e.dst, False)):
                tot = self.indeg[v] + self.outdeg[v]
                self.deg_sq += 2 * tot + 1
                if is_out:
                    self.outdeg[v] += 1
                    self.outdeg_max = max(self.outdeg_max, self.outdeg[v])
                else:
                    self.indeg[v] += 1
                    self.indeg_max = max(self.indeg_max, self.indeg[v])
                t = gb.node_type[v]
                if tot + 1 > self.deg_max_type[t]:
                    self.deg_max_type[t] = tot + 1
        deps = ev.depends_on
        d = 1 + max(self.dep_depth[j] for j in deps) if deps else 0
        self.dep_depth.append(d)
        self.dep_depth_max = max(self.dep_depth_max, d)
        self.dep_fanin_max = max(self.dep_fanin_max, len(deps))
        self.fanout.append(0)
        for j in deps:
            self.fanout[j] += 1
            self.fanout_max = max(self.fanout_max, self.fanout[j])
        self.expo.update(self.flow.add(ev))

    def _u_temporal(self, ev: ObservedEvent, i: int) -> None:
        if self.prev_t is not None:
            gap = ev.t_rel - self.prev_t
            self.gn += 1
            self.gsum += gap
            self.gsq += gap * gap
            self.gmax = gap if math.isnan(self.gmax) else max(self.gmax, gap)
            self.glast = gap
            k = _TT.get(ev.event_type)
            if k is not None:
                self.tg_n[k] += 1
                self.tg_sum[k] += gap
                self.tg_max[k] = gap if math.isnan(self.tg_max[k]) else max(self.tg_max[k], gap)
                self.tg_last[k] = gap
        k = _TT.get(ev.event_type)
        if k is not None:
            self.t_last_type[k] = ev.t_rel
        self.prev_t = ev.t_rel
        self.elapsed = ev.t_rel

    def _u_telemetry(self, ev: ObservedEvent, a: Optional[str]) -> None:
        x = self.x
        self.n_type[_ET.get(ev.event_type, _ET['other'])] += 1
        if ev.event_type == 'tool_call' and ev.tool_name:
            self.n_tool[x.tools.index(ev.tool_name)] += 1
        if ev.tool_error:
            self.n_err += 1
        if a is not None:
            self.n_role[x.roles.index(a)] += 1
            self.per_agent[a] = self.per_agent.get(a, 0) + 1
        self.cur_agent = a
        s = ev.stage_event_index
        self.sei_last = float(s) if s is not None else math.nan
        if s is not None:
            self.sei_max = float(s) if math.isnan(self.sei_max) else max(self.sei_max, float(s))
        L = float(len(ev.content))
        self.len_total += L
        self.len_max = max(self.len_max, L)
        self.len_last = L
        k = _TT.get(ev.event_type)
        if k is not None:
            self.len_n[k] += 1
            self.len_sum[k] += L
            self.len_tmax[k] = L if math.isnan(self.len_tmax[k]) else max(self.len_tmax[k], L)
            self.len_tlast[k] = L

    def _u_roles(self, ev: ObservedEvent, a: Optional[str]) -> None:
        x = self.x
        if a is not None:
            self.role_active[x.roles.index(a)] = 1.0
        if ev.event_type == 'agent_handoff':
            snd, rcv = ev.handoff_from or ev.role, ev.handoff_to or '?'
            self.hpair[x.pairs.index(_pair_key(ev))] += 1
            if (snd, rcv) not in self.seen_pairs:
                self.seen_pairs.add((snd, rcv))
                if (rcv, snd) in self.seen_pairs and rcv != snd:
                    self.n_recip += 1
            self.handoffs_per_role[snd] = self.handoffs_per_role.get(snd, 0) + 1
        if ev.event_type == 'topology_transition':
            r = ev.role
            c = self.trans_per_role.get(r, 0)
            if c > 0:
                self.n_react += 1
            self.trans_per_role[r] = c + 1
            self.trans_pairs.add((ev.prior_stage or '', r))
            m = ev.transition_mode
            self.trans_mode[TRANSITION_MODES.index(m) if m in TRANSITION_MODES else len(TRANSITION_MODES)] += 1

    def _u_artifacts(self, ev: ObservedEvent, a: Optional[str]) -> None:
        et, p = ev.event_type, ev.artifact_path
        if ev.tool_name:
            self.tools_seen.add(ev.tool_name)
        if p:
            self.arts_seen.add(p)
        self.arts_seen.update(ev.artifact_refs)
        self.n_refs += len(ev.artifact_refs)
        if et == 'tool_result' and ev.tool_name in READ_TOOLS and p:
            self.reads += 1
            self.read_count[p] = self.read_count.get(p, 0) + 1
            if p in self.writers:
                self.reads_int += 1
                lw = self.last_writer.get(p)
                if lw is not None and a is not None and lw != a:
                    self.cross_reads += 1
                elif lw is not None and lw == a:
                    self.read_own += 1
                if a is not None and a not in self.writers[p]:
                    self.shared.add(p)
            else:
                self.reads_ext += 1
        if et == 'tool_call' and ev.tool_name in WRITE_TOOLS and p:
            self.writes += 1
            if p in self.writers:
                self.overwrites += 1
                lw = self.last_writer.get(p)
                if lw is not None and a is not None and lw != a:
                    self.overwrites_cross += 1
            self.writers.setdefault(p, set())
            if a is not None:
                self.writers[p].add(a)
            self.last_writer[p] = a

    def _u_content(self, ev: ObservedEvent, z: np.ndarray) -> None:
        pools = [0] + ([_POOL[ev.event_type]] if ev.event_type in _POOL else [])
        for k in pools:
            self.c_n[k] += 1
            self.c_sum[k] += z
            np.maximum(self.c_max[k], z, out=self.c_max[k])
            self.c_last[k] = z

    def _u_dependency(self, ev: ObservedEvent, a: Optional[str], i: int) -> None:
        deps = ev.depends_on
        if a is not None and a not in self.agent_bit:
            self.agent_bit[a] = 1 << len(self.agent_bit)
        own = self.agent_bit.get(a, 0) if a is not None else 0
        anc = 0
        sw = 0
        dep_agents = set()
        for j in deps:
            aj = self.agents[j]
            bj = self.agent_bit.get(aj, 0) if aj is not None else 0
            anc |= self.anc[j] | bj
            cross = aj is not None and a is not None and aj != a
            sw = max(sw, self.switch[j] + (1 if cross else 0))
            self.d_edges += 1
            self.d_cross += int(cross)
            if self.etypes[j] == 'agent_handoff' and ev.event_type == 'topology_transition':
                self.d_h2t += 1
            if aj is not None:
                dep_agents.add(aj)
            gap = i - j
            self.d_gap_sum += gap
            self.d_gap_max = gap if math.isnan(self.d_gap_max) else max(self.d_gap_max, gap)
        if len(deps) >= 2:
            self.d_fanin += 1
            if ev.event_type == 'topology_transition':
                self.d_fanin_tr += 1
        if len(dep_agents) >= 2:
            self.d_multi += 1
        if not deps:
            self.d_roots += 1
        up = bin(anc & ~own).count('1')
        self.anc.append(anc)
        self.switch.append(sw)
        self.d_max_up = max(self.d_max_up, up)
        self.d_last_up = up
        self.d_max_sw = max(self.d_max_sw, sw)

    # -------------------------------------------------------------------- emit
    def emit(self) -> np.ndarray:
        parts = []
        for g in self.x.groups:
            parts.append(np.asarray(getattr(self, f'_e_{g}')(), np.float64))
        row = np.concatenate(parts)
        return row

    def _e_structural(self) -> List[float]:
        N = float(len(self.gb.node_type))
        E = float(len(self.gb.edges))
        mean = 2 * E / N if N else 0.0
        var = max(self.deg_sq / N - mean * mean, 0.0) if N else 0.0
        st = self.expo.stats()
        expo = []
        for k in _EXPO_KEYS:
            v = st[k]
            expo.append(math.log1p(v) if k.startswith('katz_down') else v)
        return ([N] + list(self.n_node_type) + [E] + list(self.n_edge_rel)
                + [mean, math.sqrt(var), float(self.indeg_max), float(self.outdeg_max),
                   self.deg_max_type[_NT['agent']], self.deg_max_type[_NT['tool']],
                   self.deg_max_type[_NT['artifact']], float(self.dep_depth_max),
                   float(self.dep_fanin_max), float(self.fanout_max)] + expo)

    def _e_temporal(self) -> List[float]:
        gm = _nan_div(self.gsum, self.gn)
        gsd = math.sqrt(max(self.gsq / self.gn - gm * gm, 0.0)) if self.gn else math.nan
        rate = self.n / self.elapsed if self.elapsed > 0 else math.nan
        per = []
        for k in range(len(TIME_TYPES)):
            per += [_nan_div(self.tg_sum[k], self.tg_n[k]), self.tg_max[k], self.tg_last[k]]
        since = [self.elapsed - t if not math.isnan(t) else math.nan for t in self.t_last_type]
        return [self.elapsed, gm, gsd, self.gmax, self.glast, rate] + per + since

    def _e_telemetry(self) -> List[float]:
        x = self.x
        n_res = self.n_type[_ET['tool_result']]
        cur = np.zeros(len(x.roles) + 1)
        a = self.cur_agent
        cur[x.roles.index(a) if a is not None else len(x.roles)] = 1.0
        per = []
        for k in range(len(TIME_TYPES)):
            per += [_nan_div(self.len_sum[k], self.len_n[k]), self.len_tmax[k], self.len_tlast[k]]
        return ([float(self.n)] + list(self.n_type) + list(self.n_tool)
                + [float(self.n_err), self.n_err / max(n_res, 1.0)] + list(self.n_role)
                + [float(len(self.per_agent)), float(max(self.per_agent.values(), default=0)),
                   float(self.per_agent.get(a, 0)) if a is not None else 0.0] + list(cur)
                + [self.sei_last, self.sei_max, self.len_total, self.len_total / self.n,
                   self.len_max, self.len_last] + per)

    def _e_roles(self) -> List[float]:
        return (list(self.hpair) + [float(len(self.seen_pairs)), float(self.n_recip)] + list(self.role_active)
                + [float(self.n_react), float(max(self.handoffs_per_role.values(), default=0)),
                   float(len(self.trans_pairs))] + list(self.trans_mode))

    def _e_artifacts(self) -> List[float]:
        return [float(self.reads), float(self.writes), float(len(self.read_count)), float(len(self.writers)),
                float(max(self.read_count.values(), default=0)), float(self.overwrites),
                float(self.overwrites_cross), float(self.reads_ext), float(self.reads_int),
                float(self.cross_reads), float(len(self.shared)), float(self.read_own), float(self.n_refs),
                float(len(self.tools_seen)), float(len(self.arts_seen))]

    def _e_content(self) -> np.ndarray:
        k = self.x.pca_dim
        out = np.full((len(POOL_TYPES), 3, k), math.nan)
        has = self.c_n > 0
        out[has, 0] = self.c_sum[has] / self.c_n[has, None]
        out[has, 1] = self.c_max[has]
        out[has, 2] = self.c_last[has]
        return out.reshape(-1)

    def _e_dependency(self) -> List[float]:
        return [float(self.d_edges), float(self.d_cross), float(self.d_h2t), float(self.d_fanin),
                float(self.d_fanin_tr), float(self.d_multi), float(self.d_max_up), float(self.d_last_up),
                float(self.d_max_sw), _nan_div(self.d_gap_sum, self.d_edges), self.d_gap_max,
                float(self.d_roots), self.d_edges / self.n]

    def _e_context(self) -> np.ndarray:
        return self.ctx_row

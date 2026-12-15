"""Shared per-event and per-entity input features for ALL neural forecasters
(R-GCN, DyGFormer, PropHunter/TGN).

Fairness contract: every graph model receives exactly the arrays produced here -- the same
categorical vocabularies, the same standardized telemetry scalars, the same content
embeddings -- and differs only in how it processes them (static relational message passing vs
temporal memory vs temporal-neighbourhood transformer).  Temporal scalars (relative time and
inter-event gaps) are given to every model, including the static R-GCN.

Every feature of event i is a function of events[0..i] only (``dt_prev`` uses event i-1;
``n_cross_actor_deps`` uses the actors of earlier events), so per-event rows are prefix-safe.
Vocabularies and standardization statistics are fitted on TRAINING executions only.

Ablation switches (capacity-preserving: ablated inputs are ZEROED, dimensions are kept):
  content_mode   'embed' | 'zero'          semantic content ablation
  telemetry_mode 'full'  | 'zero'          operational telemetry ablation (scalars)
  time_mode      'full'  | 'zero'          temporal-encoding ablation input (t_rel, dt -> 0)
  dependency_mode 'full' | 'zero'          dependency-record ablation input: the two scalars derived from
                                           ``depends_on`` (log_n_deps, n_cross_actor_deps) -> 0 (with the graph
                                           models' drop_dependency_edges this removes every dependency record)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..core.content import ContentEmbeddings, NullContent
from ..core.graph import NODE_TYPES, NTYPE_ID
from ..core.schema import EVENT_TYPES, ObservedExecution

UNK = 0


class Vocab:
    """String -> id with 0 reserved for unknown / unseen-in-training."""

    def __init__(self, min_count: int = 1):
        self.min_count = min_count
        self.itos: List[str] = ['<unk>']
        self.stoi: Dict[str, int] = {}

    def fit(self, tokens: Iterable[str]) -> 'Vocab':
        counts: Dict[str, int] = {}
        for t in tokens:
            counts[t] = counts.get(t, 0) + 1
        for t in sorted(k for k, c in counts.items() if c >= self.min_count):
            self.stoi[t] = len(self.itos)
            self.itos.append(t)
        return self

    def __call__(self, tok: Optional[str]) -> int:
        return self.stoi.get(tok, UNK) if tok is not None else UNK

    def __len__(self) -> int:
        return len(self.itos)

    def state(self) -> dict:
        return {'min_count': self.min_count, 'itos': self.itos}

    @classmethod
    def from_state(cls, s: dict) -> 'Vocab':
        v = cls(s['min_count'])
        v.itos = list(s['itos'])
        v.stoi = {t: i for i, t in enumerate(v.itos) if i > 0}
        return v


def artifact_kind(path: Optional[str]) -> Optional[str]:
    """Coarse, fixture-independent artifact descriptor: top directory + extension."""
    if not path:
        return None
    parts = path.split('/')
    top = parts[0] if len(parts) > 1 else '.'
    ext = ('.' + parts[-1].rsplit('.', 1)[1]) if '.' in parts[-1] else ''
    return f'{top}|{ext}'


SCALAR_NAMES = ('log_content_chars', 'tool_error', 'log_n_deps', 'n_cross_actor_deps',
                'log_stage_event_index', 'has_artifact', 'n_artifact_refs')
#: scalars derived from the runtime dependency records (``depends_on``)
DEPENDENCY_SCALARS = ('log_n_deps', 'n_cross_actor_deps')
TIME_NAMES = ('log_t_rel', 'log_dt_prev')


@dataclass
class EventArrays:
    """Per-event model inputs of one execution (all arrays have leading dim n_events)."""
    etype: np.ndarray        # int64  event type id (EVENT_TYPES index)
    role: np.ndarray         # int64  actor role vocab id
    tool: np.ndarray         # int64  tool vocab id
    artifact: np.ndarray     # int64  artifact-kind vocab id
    scalars: np.ndarray      # float32 [n, len(SCALAR_NAMES)] standardized telemetry
    time: np.ndarray         # float32 [n, len(TIME_NAMES)]  standardized time scalars
    content: np.ndarray      # float32 [n, content_dim]
    t_rel: np.ndarray        # float64 raw relative time (for temporal encodings)
    context: np.ndarray      # int64 [2] (task_family vocab id, topology vocab id)


class EventFeaturizer:
    def __init__(self, content: Optional[ContentEmbeddings] = None, content_mode: str = 'embed',
                 telemetry_mode: str = 'full', time_mode: str = 'full', min_count: int = 1,
                 dependency_mode: str = 'full'):
        self.content = content if content is not None else NullContent()
        self.content_mode = content_mode
        self.telemetry_mode = telemetry_mode
        self.time_mode = time_mode
        if dependency_mode not in ('full', 'zero'):
            raise ValueError(f'dependency_mode must be full | zero, got {dependency_mode!r}')
        self.dependency_mode = dependency_mode
        self.role = Vocab(min_count)
        self.tool = Vocab(min_count)
        self.artifact = Vocab(min_count)
        self.family = Vocab(1)
        self.topology = Vocab(1)
        self.mu = np.zeros(len(SCALAR_NAMES) + len(TIME_NAMES), np.float64)
        self.sd = np.ones(len(SCALAR_NAMES) + len(TIME_NAMES), np.float64)
        self.fitted = False

    # -------------------------------------------------------------- dims
    @property
    def content_dim(self) -> int:
        return int(self.content.dim)

    @property
    def n_event_types(self) -> int:
        return len(EVENT_TYPES)

    @property
    def n_node_types(self) -> int:
        return len(NODE_TYPES)

    # -------------------------------------------------------------- raw scalars
    @staticmethod
    def _raw_scalars(ex: ObservedExecution) -> np.ndarray:
        n = len(ex.events)
        out = np.zeros((n, len(SCALAR_NAMES) + len(TIME_NAMES)), np.float64)
        actors = [e.role for e in ex.events]
        prev_t = 0.0
        for i, e in enumerate(ex.events):
            cross = sum(1 for j in e.depends_on if actors[j] != e.role)
            out[i, :len(SCALAR_NAMES)] = (
                math.log1p(len(e.content)), float(e.tool_error), math.log1p(len(e.depends_on)), cross,
                math.log1p((e.stage_event_index or 0) + 1), float(e.artifact_path is not None),
                len(e.artifact_refs))
            out[i, len(SCALAR_NAMES):] = (math.log1p(max(e.t_rel, 0.0)), math.log1p(max(e.t_rel - prev_t, 0.0)))
            prev_t = e.t_rel
        return out

    # -------------------------------------------------------------- fit / transform
    def fit(self, train_executions: Sequence[ObservedExecution]) -> 'EventFeaturizer':
        evs = [e for ex in train_executions for e in ex.events]
        self.role.fit(e.role for e in evs)
        self.tool.fit(e.tool_name for e in evs if e.tool_name)
        self.artifact.fit(k for k in (artifact_kind(e.artifact_path) for e in evs) if k)
        self.family.fit(ex.context.get('task_family', '') for ex in train_executions)
        self.topology.fit(ex.context.get('topology', '') for ex in train_executions)
        raw = [self._raw_scalars(ex) for ex in train_executions if ex.events]
        if raw:
            R = np.concatenate(raw)
            self.mu = R.mean(0)
            self.sd = np.where(R.std(0) > 1e-8, R.std(0), 1.0)
        self.fitted = True
        return self

    def transform(self, ex: ObservedExecution) -> EventArrays:
        assert self.fitted, 'EventFeaturizer.fit(train) must be called first'
        n = len(ex.events)
        z = (self._raw_scalars(ex) - self.mu) / self.sd if n else np.zeros((0, len(self.mu)))
        sc = z[:, :len(SCALAR_NAMES)].astype(np.float32)
        tm = z[:, len(SCALAR_NAMES):].astype(np.float32)
        if self.telemetry_mode == 'zero':
            sc = np.zeros_like(sc)
        if self.dependency_mode == 'zero':
            sc = sc.copy()
            for name in DEPENDENCY_SCALARS:
                sc[:, SCALAR_NAMES.index(name)] = 0.0
        if self.time_mode == 'zero':
            tm = np.zeros_like(tm)
        if self.content_dim and self.content_mode == 'embed':
            C = np.asarray(self.content.event_matrix(ex), np.float32)
        else:
            C = np.zeros((n, self.content_dim), np.float32)
        t_rel = np.asarray([e.t_rel for e in ex.events], np.float64)
        if self.time_mode == 'zero':
            t_rel = np.zeros_like(t_rel)
        return EventArrays(
            etype=np.asarray([EVENT_TYPES.index(e.event_type) for e in ex.events], np.int64),
            role=np.asarray([self.role(e.role) for e in ex.events], np.int64),
            tool=np.asarray([self.tool(e.tool_name) for e in ex.events], np.int64),
            artifact=np.asarray([self.artifact(artifact_kind(e.artifact_path)) for e in ex.events], np.int64),
            scalars=sc, time=tm, content=C, t_rel=t_rel,
            context=np.asarray([self.family(ex.context.get('task_family', '')),
                                self.topology(ex.context.get('topology', ''))], np.int64))

    # -------------------------------------------------------------- entity nodes
    def entity_ids(self, node_keys: Sequence[Tuple]) -> Tuple[np.ndarray, np.ndarray]:
        """(node type id, entity vocab id) for prefix-graph node keys.  Event nodes get vocab id 0;
        their features come from :meth:`transform` rows."""
        nt = np.asarray([NTYPE_ID[k[0]] for k in node_keys], np.int64)
        vid = np.zeros(len(node_keys), np.int64)
        for i, k in enumerate(node_keys):
            if k[0] == 'agent':
                vid[i] = self.role(k[1])
            elif k[0] == 'tool':
                vid[i] = self.tool(k[1])
            elif k[0] == 'artifact':
                vid[i] = self.artifact(artifact_kind(k[1]))
        return nt, vid

    @property
    def n_entity_vocab(self) -> int:
        return max(len(self.role), len(self.tool), len(self.artifact))

    # -------------------------------------------------------------- persistence
    def state(self) -> dict:
        return {'content_mode': self.content_mode, 'telemetry_mode': self.telemetry_mode,
                'time_mode': self.time_mode, 'dependency_mode': self.dependency_mode, 'role': self.role.state(), 'tool': self.tool.state(),
                'artifact': self.artifact.state(), 'family': self.family.state(),
                'topology': self.topology.state(), 'mu': self.mu.tolist(), 'sd': self.sd.tolist(),
                'content_encoder_id': self.content.encoder_id, 'content_dim': self.content_dim}

    def load_state(self, s: dict) -> 'EventFeaturizer':
        self.content_mode, self.telemetry_mode, self.time_mode = s['content_mode'], s['telemetry_mode'], s['time_mode']
        self.dependency_mode = s.get('dependency_mode', 'full')
        self.role, self.tool, self.artifact = (Vocab.from_state(s['role']), Vocab.from_state(s['tool']),
                                               Vocab.from_state(s['artifact']))
        self.family, self.topology = Vocab.from_state(s['family']), Vocab.from_state(s['topology'])
        self.mu, self.sd = np.asarray(s['mu']), np.asarray(s['sd'])
        if s.get('content_dim', 0) != self.content_dim or (
                self.content_dim and s.get('content_encoder_id') != self.content.encoder_id):
            raise ValueError(f"content encoder mismatch: checkpoint {s.get('content_encoder_id')} "
                             f"vs runtime {self.content.encoder_id}")
        self.fitted = True
        return self

"""Flat instance table (numpy arrays) joining instances, scores, evaluation metadata and labels.

Evaluation may read ``EvalMeta`` and execution-level labels; models never do.  Execution-level
quantities live on the table's execution axis (``ex_*``), indexed by ``inst_ex``.  Prefix-position
fields (``handoff_index``, ``handoffs_seen``) come from the observed events (positions only) and
serve the landmark / position-stratified sensitivities (evaluation/landmark.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..core.checkpoints import handoff_cutoffs
from ..core.schema import EvalMeta, ForecastDataset

NAN = float('nan')


@dataclass
class InstanceTable:
    uid: np.ndarray            # object [n]
    cutoff: np.ndarray         # int [n]
    y: np.ndarray              # float {0,1} [n]
    score: np.ndarray          # float [n]
    w_bal: np.ndarray          # execution-balanced weights [n] (sum to 1 per execution)
    handoff: np.ndarray        # bool [n]
    population: np.ndarray     # object [n]
    events_to_onset: np.ndarray       # float [n], NaN for negatives
    checkpoints_to_onset: np.ndarray  # float [n]
    seconds_to_onset: np.ndarray      # float [n]
    inst_ex: np.ndarray        # int [n] -> execution index
    ex_uid: List[str]
    ex_meta: List[Optional[EvalMeta]]
    ex_group: np.ndarray       # object [m] bootstrap unit of each execution
    inst_group: np.ndarray     # int [n] -> index into ``groups``
    groups: List[str]
    handoff_index: np.ndarray  # int [n]: k >= 1 if the cutoff is the k-th handoff-checkpoint cutoff c_k of its
                               # execution (stream order, core.checkpoints.handoff_cutoffs), else 0
    handoffs_seen: np.ndarray  # int [n]: agent_handoff events at positions <= cutoff (observable at the cutoff)

    def __len__(self):
        return len(self.y)

    @property
    def n_exec(self) -> int:
        return len(self.ex_uid)

    def subset(self, mask: np.ndarray) -> 'InstanceTable':
        """Instances where ``mask``; execution-balanced weights are recomputed on the subset."""
        mask = np.asarray(mask, bool)
        ex_keep = np.unique(self.inst_ex[mask])
        remap = -np.ones(self.n_exec, np.int64)
        remap[ex_keep] = np.arange(len(ex_keep))
        inst_ex = remap[self.inst_ex[mask]]
        cnt = np.bincount(inst_ex, minlength=len(ex_keep)).astype(np.float64)
        ex_group = self.ex_group[ex_keep]
        groups = sorted(set(ex_group.tolist()))
        gi = {g: i for i, g in enumerate(groups)}
        return InstanceTable(
            uid=self.uid[mask], cutoff=self.cutoff[mask], y=self.y[mask], score=self.score[mask],
            w_bal=1.0 / cnt[inst_ex], handoff=self.handoff[mask], population=self.population[mask],
            events_to_onset=self.events_to_onset[mask], checkpoints_to_onset=self.checkpoints_to_onset[mask],
            seconds_to_onset=self.seconds_to_onset[mask], inst_ex=inst_ex,
            ex_uid=[self.ex_uid[i] for i in ex_keep], ex_meta=[self.ex_meta[i] for i in ex_keep],
            ex_group=ex_group, inst_group=np.asarray([gi[g] for g in ex_group[inst_ex]], np.int64), groups=groups,
            handoff_index=self.handoff_index[mask], handoffs_seen=self.handoffs_seen[mask])

    def meta_values(self, field: str) -> np.ndarray:
        """Per-instance value of an EvalMeta field (None or absent field -> 'NA')."""
        ex = np.asarray([('NA' if m is None or getattr(m, field, None) is None else str(getattr(m, field)))
                         for m in self.ex_meta], dtype=object)
        return ex[self.inst_ex]

    def ex_label(self) -> np.ndarray:
        """Execution label (0/1) on the execution axis (instances of one execution share it)."""
        y = np.zeros(self.n_exec)
        np.maximum.at(y, self.inst_ex, self.y)
        return y


def build_table(ds: ForecastDataset, scores: Mapping[str, Sequence[float]], unit: str = 'cluster',
                meta: Optional[Mapping[str, EvalMeta]] = None) -> InstanceTable:
    """Join ``ds.instances`` with ``scores`` (uid -> scores in ascending-cutoff order, the output of
    ``Forecaster.score``) or a mapping (uid, cutoff) -> score.  ``unit`` names the EvalMeta field
    used as bootstrap unit ('cluster', 'fixture_id', 'company')."""
    meta = meta if meta is not None else ds.meta
    cut = ds.cutoffs_by_uid()
    lookup: Dict[tuple, float] = {}
    for uid, cs in cut.items():
        if (uid, cs[0]) in scores:          # (uid, cutoff) -> score mapping
            for c in cs:
                lookup[(uid, c)] = float(scores[(uid, c)])
            continue
        sv = np.asarray(scores[uid], np.float64)
        if len(sv) != len(cs):
            raise ValueError(f'{uid}: {len(sv)} scores for {len(cs)} cutoffs')
        for c, v in zip(cs, sv):
            lookup[(uid, c)] = float(v)
    insts = list(ds.instances)
    ex_uid = sorted({i.uid for i in insts})
    ex_idx = {u: k for k, u in enumerate(ex_uid)}
    inst_ex = np.asarray([ex_idx[i.uid] for i in insts], np.int64)
    cnt = np.bincount(inst_ex, minlength=len(ex_uid)).astype(np.float64)
    ex_meta = [meta.get(u) if meta else None for u in ex_uid]
    hidx = np.zeros(len(insts), np.int64)
    hseen = np.zeros(len(insts), np.int64)
    pos_of: Dict[str, tuple] = {}
    for u in ex_uid:
        ex = ds.by_uid.get(u)
        ev = ex.events if ex is not None else ()
        hc = {c: k + 1 for k, c in enumerate(handoff_cutoffs(ev))}
        hp = np.asarray([j for j, e in enumerate(ev) if e.event_type == 'agent_handoff'], np.int64)
        pos_of[u] = (hc, hp)
    for j, i in enumerate(insts):
        hc, hp = pos_of[i.uid]
        hidx[j] = hc.get(i.cutoff, 0)
        hseen[j] = int(np.searchsorted(hp, i.cutoff, side='right'))
    field = {'cluster': 'cluster', 'fixture': 'fixture_id', 'fixture_id': 'fixture_id', 'company': 'company',
             'split_group': 'split_group', 'execution': 'uid'}.get(unit, unit)
    ex_group = np.asarray([(str(getattr(m, field)) if (m is not None and getattr(m, field, None) is not None) else u)
                           for u, m in zip(ex_uid, ex_meta)], dtype=object)
    groups = sorted(set(ex_group.tolist()))
    gi = {g: k for k, g in enumerate(groups)}
    f = lambda v: NAN if v is None else float(v)
    return InstanceTable(
        uid=np.asarray([i.uid for i in insts], dtype=object), cutoff=np.asarray([i.cutoff for i in insts], np.int64),
        y=np.asarray([i.y for i in insts], np.float64),
        score=np.asarray([lookup[(i.uid, i.cutoff)] for i in insts], np.float64),
        w_bal=1.0 / cnt[inst_ex], handoff=np.asarray([i.is_handoff_cutoff for i in insts], bool),
        population=np.asarray([i.population for i in insts], dtype=object),
        events_to_onset=np.asarray([f(i.events_to_onset) for i in insts], np.float64),
        checkpoints_to_onset=np.asarray([f(i.checkpoints_to_onset) for i in insts], np.float64),
        seconds_to_onset=np.asarray([f(i.seconds_to_onset) for i in insts], np.float64),
        inst_ex=inst_ex, ex_uid=ex_uid, ex_meta=ex_meta, ex_group=ex_group,
        inst_group=np.asarray([gi[g] for g in ex_group[inst_ex]], np.int64), groups=groups,
        handoff_index=hidx, handoffs_seen=hseen)

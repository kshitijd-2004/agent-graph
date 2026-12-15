"""Evaluation-only restrictions of a labelled split (approved N11, D-a, D-d, D8, D17c; 2026-12-14).

Every restriction keeps a SUBSET of the instances that the predictions already score (no retraining, no new
predictions), is defined by labels / metadata only (never by scores) and is recorded in the report.  Positive-only
restrictions shift the prefix-position distribution of the positives (positives end earlier), so their pooled
numbers must be read against the position control and the position-matched columns.

Specs (``scripts/evaluate.py --restrict SPEC``, repeatable; applied in order):

  evidence_free            alarm instances strictly before the alarmed checkpoint's scored evidence (labels/evidence.py)
  stage_start              alarm instances strictly before the alarmed role's stage starts (sensitivity)
  lead_events_ge:N         alarm instances with events_to_onset >= N (lead-time stratum)
  lead_checkpoints_ge:N    alarm instances with checkpoints_to_onset >= N
  unseen_company           executions whose company / repository group has no training or validation execution in the
                           manifest (D-d robustness; code review repositories are all shared, so this subset holds
                           FinQA and SciFact only -- stated in the record)
  e_half                   perturbed executions of the m2d EVALUATION half (calls-ledger ``half == 'E'``; D17c)
  exclude_heldout_benign   benign executions with repetition_index >= 3 removed (D8; operational scope)
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

from ..core.schema import ForecastDataset
from ..labels.instances import rebalance

SPECS = ('evidence_free', 'stage_start', 'lead_events_ge', 'lead_checkpoints_ge', 'unseen_company', 'e_half',
         'exclude_heldout_benign')


def _parse(spec: str) -> Tuple[str, Optional[int]]:
    name, _, arg = spec.partition(':')
    if name not in SPECS:
        raise ValueError(f'unknown restriction {spec!r}; expected one of {SPECS}')
    if name.startswith('lead_'):
        if not arg:
            raise ValueError(f'{name} needs a value, e.g. {name}:4')
        return name, int(arg)
    return name, None


def restrict(ds: ForecastDataset, labels: Mapping[str, object], spec: str, trval_companies: Optional[set] = None,
             calls_half: Optional[Mapping[str, str]] = None) -> Tuple[ForecastDataset, Dict[str, object]]:
    name, arg = _parse(spec)
    meta = ds.meta
    keep_ex = set(ds.by_uid)
    note = None
    if name == 'unseen_company':
        if trval_companies is None:
            raise ValueError('unseen_company needs the companies of the training and validation executions')
        keep_ex = {u for u in keep_ex if meta[u].company not in trval_companies}
        note = 'code review repositories are shared across splits: this subset holds FinQA / SciFact executions only'
    elif name == 'e_half':
        if calls_half is None:
            raise ValueError('e_half needs the calls ledger halves')
        keep_ex = {u for u in keep_ex if meta[u].condition == 'perturbed' and calls_half.get(meta[u].trace_id) == 'E'}
    elif name == 'exclude_heldout_benign':
        keep_ex = {u for u in keep_ex
                   if not (meta[u].condition == 'benign' and (meta[u].repetition_index or 0) >= 3)}
    insts = []
    removed_pos = 0
    for i in ds.instances:
        if i.uid not in keep_ex:
            continue
        if i.y == 1 and name in ('evidence_free', 'stage_start'):
            lab = labels.get(i.uid)
            if lab is None or lab.onset is None or i.cutoff >= lab.onset.boundary(name):
                removed_pos += 1
                continue
        if i.y == 1 and name == 'lead_events_ge' and (i.events_to_onset or 0) < arg:
            removed_pos += 1
            continue
        if i.y == 1 and name == 'lead_checkpoints_ge' and (i.checkpoints_to_onset or 0) < arg:
            removed_pos += 1
            continue
        insts.append(i)
    insts = rebalance(insts)
    kept = {i.uid for i in insts}
    out = ForecastDataset([e for e in ds.executions if e.uid in kept], insts,
                          {u: m for u, m in ds.meta.items() if u in kept}, f'{ds.name}|{spec}')
    rec = {'spec': spec, 'executions_before': len(ds.by_uid), 'executions_after': len(kept),
           'instances_before': len(ds.instances), 'instances_after': len(insts), 'positive_instances_removed': removed_pos,
           'alarmed_executions_after': len({i.uid for i in insts if i.y == 1}),
           'defined_by': 'labels / metadata only (no score is read)'}
    if note:
        rec['note'] = note
    return out, rec


def restrict_all(ds, labels, specs, trval_companies=None, calls_half=None):
    recs = []
    for sp in specs or ():
        ds, r = restrict(ds, labels, sp, trval_companies, calls_half)
        recs.append(r)
    return ds, recs


def calls_ledger_halves(path) -> Dict[str, str]:
    from ..labels.ledgers import iter_jsonl
    return {str(r['trace_id']): r.get('half') for r in iter_jsonl(path) if r.get('half') is not None}

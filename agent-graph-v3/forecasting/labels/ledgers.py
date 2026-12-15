"""Readers for the frozen measurement outputs (the ONLY label source) and normalized row records.

Formats (field names exactly as written by the frozen instruments)
------------------------------------------------------------------
calls ledger      ``m2d .../out/calls_ledger.jsonl.gz`` -- one row per PERTURBED logical trace id:
                  trace_id, call (positive|negative|unknown), category (calibrated_alarm |
                  no_alarm_complete_evidence | no_alarm_incomplete_evidence | unknown), flags
                  {incomplete_evidence, decision_relevant_missing_evidence, ...}, dims {dim: {call,
                  lo, hi, p_lo, p_hi, alpha_d, n_calibration, unattainable}}, unknown_reason,
                  references, reference_pair, half, campaign, family, lep, topology, mode,
                  threshold_m, wiring.
witness ledger    ``.../out/witness_ledger.jsonl.gz`` -- one row per ALARMED dimension of an
                  alarmed target: trace_id, dim, reported_localization (checkpoint key, e.g.
                  'handoff:analyst#1' or 'final'; may be null), first_abnormal_prefix,
                  first_coherent_contradiction, first_observed_discrepancy, magnitude_checkpoint,
                  n_scored_checkpoints, alpha_d, lo, witness_slots, magnitude_slots.
benign export     written by ``labels/export_benign_pseudotargets.py`` -- one row per benign
                  pseudo-target row of m2d (benign execution x template; plus held-out benign
                  rows): the calls-ledger fields plus exec_id, kind (benign|heldout), fixture,
                  cluster, template, template_key, rotation, designated_unit, designated_dims,
                  admissible, and ``witness``: the witness-ledger fields of every alarmed dim.
target templates  ``target_templates.jsonl.gz`` next to the benign export (same exporter) -- one row per
                  PRIMARY target row of the m2d frame: trace_id, family, topology, template_key
                  (frame STRUCTURE only; no call, score or flag).  Read only to build the cluster-local
                  weights of the template_matched benign policy (docs/LABELS.md sec. 4.2).
M3 rows           ``calibration_v3/out_v44/final/per_execution_v44.jsonl`` -- one row per perturbed
                  execution: trace_id, M3_selected {observed_class, matched_degraded_observed, ...},
                  measurement_availability {gradeable, lep_grade, n_gradeable_benign, ...}.  The
                  row also carries LEGACY M1 / M2 fields (V4.4 M2-O4) which are NEVER read here:
                  M2 labels come only from the m2d ledgers.

Readers stream (``limit`` stops early) so that smoke tests touch only a few hundred rows.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Tuple

CALLS = ('positive', 'negative', 'unknown')
CATEGORIES = ('calibrated_alarm', 'no_alarm_complete_evidence', 'no_alarm_incomplete_evidence', 'unknown')
DIMS = ('assertions', 'decisions', 'actions', 'outcomes')


def _open(path) -> io.TextIOBase:
    path = str(path)
    return gzip.open(path, 'rt') if path.endswith('.gz') else open(path, 'rt')


def iter_jsonl(path, limit: Optional[int] = None) -> Iterator[dict]:
    """Stream rows of a .jsonl / .jsonl.gz file; stop after ``limit`` rows."""
    with _open(path) as fh:
        for i, line in enumerate(fh):
            if limit is not None and i >= limit:
                return
            line = line.strip()
            if line:
                yield json.loads(line)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------ normalized rows
@dataclass(frozen=True)
class Localization:
    """Localization of one alarmed dimension (witness-ledger fields)."""
    dim: str
    reported: Optional[str]                 # reported_localization = first_abnormal_prefix
    first_coherent: Optional[str] = None
    first_observed: Optional[str] = None
    n_scored_checkpoints: Optional[int] = None


@dataclass(frozen=True)
class M2Row:
    """One M2 decision row: a perturbed target's call, or one benign pseudo-target row.

    For a perturbed execution there is exactly one row.  A benign execution has one row per
    checkpoint template under which it was scored (``template``), and is a designated
    calibration unit in some of them (``designated``).
    """
    trace_id: str
    kind: str                               # 'target' | 'benign' | 'heldout'
    call: str                               # positive | negative | unknown
    category: str
    incomplete: bool
    decision_relevant: bool
    localizations: Tuple[Localization, ...] = ()
    template: Optional[str] = None
    rotation: Optional[int] = None
    designated: bool = False
    unknown_reason: Optional[str] = None
    flags: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if self.call not in CALLS:
            raise ValueError(f'{self.trace_id}: unknown call {self.call!r}')
        if self.category not in CATEGORIES:
            raise ValueError(f'{self.trace_id}: unknown category {self.category!r}')
        expect = {'positive': ('calibrated_alarm',), 'unknown': ('unknown',),
                  'negative': ('no_alarm_complete_evidence', 'no_alarm_incomplete_evidence')}[self.call]
        if self.category not in expect:
            raise ValueError(f'{self.trace_id}: call {self.call} inconsistent with category {self.category}')


def _loc(w: Mapping) -> Localization:
    n = w.get('n_scored_checkpoints')
    return Localization(dim=str(w.get('dim')), reported=w.get('reported_localization'),
                        first_coherent=w.get('first_coherent_contradiction'),
                        first_observed=w.get('first_observed_discrepancy'),
                        n_scored_checkpoints=int(n) if isinstance(n, int) else None)


def _flags_of(row: Mapping) -> Tuple[bool, bool, dict]:
    f = dict(row.get('flags') or {})
    inc = bool(f.get('incomplete_evidence'))
    rel = bool(f.get('decision_relevant_missing_evidence'))
    if row.get('category') == 'no_alarm_incomplete_evidence':
        inc = True
    return inc, rel and inc, f


def target_row(call_row: Mapping, witness_rows: Optional[List[Mapping]] = None) -> M2Row:
    """Normalize one calls-ledger row (+ its witness-ledger rows)."""
    inc, rel, f = _flags_of(call_row)
    locs = tuple(sorted((_loc(w) for w in (witness_rows or [])), key=lambda l: l.dim))
    return M2Row(trace_id=str(call_row['trace_id']), kind='target', call=call_row['call'],
                 category=call_row['category'], incomplete=inc, decision_relevant=rel,
                 localizations=locs if call_row['call'] == 'positive' else (),
                 unknown_reason=call_row.get('unknown_reason'), flags=f)


def benign_row(row: Mapping) -> M2Row:
    """Normalize one benign-export row (witnesses embedded under ``witness``)."""
    inc, rel, f = _flags_of(row)
    locs = tuple(sorted((_loc(w) for w in (row.get('witness') or [])), key=lambda l: l.dim))
    rot = row.get('rotation')
    return M2Row(trace_id=str(row['trace_id']), kind=str(row.get('kind') or 'benign'), call=row['call'],
                 category=row['category'], incomplete=inc, decision_relevant=rel,
                 localizations=locs if row['call'] == 'positive' else (),
                 template=row.get('template') or row.get('template_key'),
                 rotation=int(rot) if isinstance(rot, int) else None,
                 designated=bool(row.get('designated_unit')),
                 unknown_reason=row.get('unknown_reason'), flags=f)


# ------------------------------------------------------------------------------ loaders
def load_calls(path, limit: Optional[int] = None, keep: Optional[set] = None) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for r in iter_jsonl(path, limit):
        tid = str(r['trace_id'])
        if keep is not None and tid not in keep:
            continue
        if tid in out:
            raise ValueError(f'duplicate trace_id in calls ledger: {tid}')
        out[tid] = r
    return out


def load_witness(path, limit: Optional[int] = None, keep: Optional[set] = None) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for r in iter_jsonl(path, limit):
        tid = str(r['trace_id'])
        if keep is not None and tid not in keep:
            continue
        out.setdefault(tid, []).append(r)
    return out


def target_rows(calls: Mapping[str, dict], witness: Mapping[str, List[dict]]) -> Dict[str, M2Row]:
    return {tid: target_row(r, witness.get(tid)) for tid, r in calls.items()}


def load_benign_export(path, limit: Optional[int] = None, keep: Optional[set] = None) -> Dict[str, List[M2Row]]:
    """trace_id -> benign pseudo-target rows (all templates)."""
    out: Dict[str, List[M2Row]] = {}
    for r in iter_jsonl(path, limit):
        row = benign_row(r)
        if keep is not None and row.trace_id not in keep:
            continue
        out.setdefault(row.trace_id, []).append(row)
    for v in out.values():
        v.sort(key=lambda x: (str(x.template), -1 if x.rotation is None else x.rotation))
    return out


def load_m3(path, limit: Optional[int] = None, keep: Optional[set] = None) -> Dict[str, dict]:
    """trace_id -> compact M3 record {observed_class, degraded, gradeable, lep_grade, n_gradeable_benign}.
    Legacy M1 / M2 fields of the per-execution file are dropped on read."""
    out: Dict[str, dict] = {}
    for r in iter_jsonl(path, limit):
        tid = str(r['trace_id'])
        if keep is not None and tid not in keep:
            continue
        m3 = r.get('M3_selected') or {}
        av = r.get('measurement_availability') or {}
        out[tid] = {'observed_class': m3.get('observed_class'),
                    'degraded': bool(m3.get('matched_degraded_observed')),
                    'gradeable': av.get('gradeable'),
                    'lep_grade': av.get('lep_grade'),
                    'n_gradeable_benign': av.get('n_gradeable_benign'),
                    'comparable': r.get('comparable')}
    return out


TARGET_TEMPLATES_NAME = 'target_templates.jsonl.gz'


def load_target_templates(path, limit: Optional[int] = None, keep: Optional[set] = None) -> Dict[str, str]:
    """trace_id -> frame template key of the PRIMARY target row (structure only).  Reads only the
    ``trace_id`` and ``template_key`` fields."""
    out: Dict[str, str] = {}
    for r in iter_jsonl(path, limit):
        tid = str(r['trace_id'])
        if keep is not None and tid not in keep:
            continue
        if tid in out:
            raise ValueError(f'duplicate trace_id in target templates: {tid}')
        out[tid] = str(r['template_key'])
    return out


def read_paths_manifest(paths: Mapping[str, Optional[str]]) -> Dict[str, dict]:
    """Provenance of label inputs: path, size and SHA-256 (recorded, never branched on)."""
    out = {}
    for k, p in paths.items():
        if not p:
            out[k] = None
            continue
        pp = Path(p)
        out[k] = {'path': str(pp), 'exists': pp.exists(),
                  'bytes': pp.stat().st_size if pp.exists() else None,
                  'sha256': sha256_file(pp) if pp.exists() else None}
    return out

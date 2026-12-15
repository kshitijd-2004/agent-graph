"""Read-only bridge to a FROZEN m2d run (used only by the exporter and the split-local sensitivity).

Nothing here modifies m2d code or its intermediates.  ``setup`` imports the m2d package of a
frozen run (``pkg``) against that run's scratch directory (``scratch``); every stage read goes
through ``m2d.build.require``, which recomputes the stage key from the CURRENT code and refuses
stale or foreign intermediates (so a mismatched package / scratch pair fails loudly instead of
producing labels from other code).  ``M2D_OUT`` is redirected to a throw-away directory inside our
own output directory, so even an accidental call of an m2d writer cannot touch published outputs.

The row-building helpers below are pure functions of decoded values (numpy arrays and dicts) and
are unit-tested with synthetic inputs (tests/test_labels.py); the m2d-dependent parts run only in
the Slurm job.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Mapping, Optional

DIMS = ('assertions', 'decisions', 'actions', 'outcomes')
POS, NEG, UNK, NAP = 1, 0, -1, -2        # m2d.calib codes
MAX_SLOTS = 8                             # witness slots kept per witness (size bound)
DEFAULT_PKG = 'analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201'
DEFAULT_SCRATCH = '/work/nvme/biha/kdhande_m2d_rc1/freeze3/run1'


# ------------------------------------------------------------------------------ environment
def setup(pkg: str, scratch: str, out_dir: str, repo: Optional[str] = None) -> SimpleNamespace:
    """Import a frozen m2d package against its run scratch (read-only)."""
    pkg_p = Path(pkg).resolve()
    out_p = Path(out_dir).resolve()
    if str(out_p).startswith(str(pkg_p)):
        raise ValueError(f'output directory {out_p} must not be inside the m2d package {pkg_p}')
    if not (Path(scratch) / 'stages').is_dir():
        raise FileNotFoundError(f'{scratch} has no stages/ directory (not an m2d run scratch)')
    os.environ['M2D_SCRATCH'] = str(Path(scratch).resolve())
    os.environ['M2D_OUT'] = str(out_p / '_m2d_out_never_written')
    os.environ.pop('M2R_CACHE', None)
    if repo:
        os.environ['M2D_REPO'] = str(Path(repo).resolve())
    sys.dont_write_bytecode = True
    for p in (str(pkg_p / 'experiments'), str(pkg_p)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import pipeline  # noqa: F401  (import needed: registers the stage definitions used by m2d.build.require)
    import common as C
    import s60_evaluate as S60
    from m2d import VERSION
    from m2d import build as B
    from m2d import calib as CB
    from m2d import design as DS
    from m2d import evaluate as EV
    from m2d import paths
    assert (CB.POS, CB.NEG, CB.UNK, CB.NAP) == (POS, NEG, UNK, NAP)
    assert tuple(CB.DIMS) == DIMS
    return SimpleNamespace(B=B, CB=CB, DS=DS, EV=EV, C=C, S60=S60, paths=paths, VERSION=VERSION)


# ------------------------------------------------------------------------------ pure helpers
def lab(code: int) -> str:
    return 'positive' if code == POS else 'negative' if code == NEG else 'unknown'


def category(code: int, flags: Mapping) -> str:
    """Restates s60_evaluate.category."""
    if code == POS:
        return 'calibrated_alarm'
    if code == UNK:
        return 'unknown'
    return 'no_alarm_incomplete_evidence' if flags.get('incomplete_evidence') else 'no_alarm_complete_evidence'


def _f(x) -> Optional[float]:
    x = float(x)
    return None if math.isnan(x) else x


def dims_block(rid: int, st: Mapping, dec: Mapping, p_lo: Mapping, p_hi: Mapping, n_other: Mapping,
               p_floor: Mapping) -> Dict[str, dict]:
    """Per-dimension block in the calls-ledger convention (restates s60_evaluate.write_ledgers)."""
    out = {}
    for d in DIMS:
        if d not in dec['dims']:
            continue
        c = int(dec['dims'][d][rid])
        if c == NAP:
            continue
        lo, hi = float(st[d][0][rid]), float(st[d][1][rid])
        a = float(dec['alpha'][d][rid])
        out[d] = {'call': lab(c), 'lo': lo, 'hi': hi if math.isfinite(hi) else 'inf',
                  'p_lo': _f(p_lo[d][rid]), 'p_hi': _f(p_hi[d][rid]), 'alpha_d': a,
                  'n_calibration': int(n_other[d][rid]), 'unattainable': bool(float(p_floor[d][rid]) >= a)}
    return out


def unknown_reason(code: int, admissible: bool, threshold: float, insufficient_stage1: bool) -> Optional[str]:
    """Restates the unknown-reason cascade of s60_evaluate.write_ledgers."""
    if code != UNK:
        return None
    if not admissible:
        return 'inadmissible_comparison_structure_or_configuration'
    if threshold is None or (isinstance(threshold, float) and math.isnan(threshold)):
        return 'insufficient_campaign_compatible_calibration_support'
    if insufficient_stage1:
        return 'insufficient_stage1_support'
    return 'undetermined_statistic_missing_evidence'


def compact_witness(w: Mapping, max_slots: int = MAX_SLOTS) -> dict:
    out = {k: w.get(k) for k in ('dim', 'alpha_d', 'lo', 'reported_localization', 'first_abnormal_prefix',
                                 'first_coherent_contradiction', 'first_observed_discrepancy',
                                 'magnitude_checkpoint', 'n_scored_checkpoints')}
    out['witness_slots'] = list(w.get('witness_slots') or [])[:max_slots]
    return out


def export_row(frame_row: Mapping, code: int, flags: Mapping, witnesses: Iterable[Mapping], dims: Mapping,
               reason: Optional[str], threshold: Optional[float], admissible: bool, designated_dims: Iterable[str],
               half: Optional[str] = None, extra: Optional[Mapping] = None) -> dict:
    """One benign-export row (calls-ledger field conventions + benign-row identity)."""
    r = frame_row
    th = None if threshold is None or (isinstance(threshold, float) and not math.isfinite(threshold)) else float(threshold)
    dd = sorted(set(designated_dims))
    row = {'trace_id': r['trace_id'], 'exec_id': r['exec_id'], 'kind': r['kind'], 'fixture': r['fixture'],
           'family': r['family'], 'topology': r['topology'], 'lep': None, 'mode': r.get('mode'),
           'cluster': r.get('cluster'), 'company': r.get('company'), 'campaign': r.get('campaign'), 'half': half,
           'template': r.get('template'), 'template_key': r.get('template_key'),
           'rotation': r.get('rotation'), 'references': list(r.get('refs') or []), 'reference_pair': r.get('subset'),
           'wiring': r.get('wiring'), 'scored_keys': list(r.get('keys') or []),
           'origin_roles': list(r.get('origin_roles') or []),
           'call': lab(code), 'category': category(code, flags), 'unknown_reason': reason, 'flags': dict(flags),
           'threshold_m': th, 'dims': dict(dims), 'admissible': bool(admissible),
           'designated_unit': bool(dd), 'designated_dims': dd,
           'witness': [compact_witness(w) for w in witnesses] if code == POS else []}
    if extra:
        row.update(extra)
    return row


REQUIRED = ('trace_id', 'exec_id', 'kind', 'fixture', 'template', 'call', 'category', 'flags', 'dims',
            'designated_unit', 'witness')


def validate_row(row: Mapping) -> List[str]:
    """Schema / consistency problems of one benign-export row (empty list = valid)."""
    p = [f'missing {k}' for k in REQUIRED if k not in row]
    if p:
        return p
    exp = {'positive': ('calibrated_alarm',), 'unknown': ('unknown',),
           'negative': ('no_alarm_complete_evidence', 'no_alarm_incomplete_evidence')}
    if row['call'] not in exp or row['category'] not in exp[row['call']]:
        p.append(f'call/category {row["call"]}/{row["category"]}')
    if row['kind'] not in ('benign', 'heldout'):
        p.append(f'kind {row["kind"]}')
    if row['kind'] == 'heldout' and row['designated_unit']:
        p.append('held-out row designated as calibration unit')
    if row['call'] == 'positive':
        if not row['witness']:
            p.append('alarm without witness')
        pos_dims = {d for d, v in row['dims'].items() if v.get('call') == 'positive'}
        if pos_dims and {w.get('dim') for w in row['witness']} != pos_dims:
            p.append('witness dims != positive dims')
        keys = set(row.get('scored_keys') or [])
        for w in row['witness']:
            k = w.get('reported_localization')
            if keys and k is not None and k not in keys:
                p.append(f'localization {k} not a scored key of the template')
    elif row['witness']:
        p.append('witness on a non-alarm row')
    if row['category'] == 'no_alarm_incomplete_evidence' and not row['flags'].get('incomplete_evidence'):
        p.append('incomplete category without flag')
    return p


def write_jsonl_gz(path, rows: Iterable[Mapping]) -> int:
    """Deterministic gzip JSONL (sorted keys, mtime 0).  Returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, 'wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
        for r in rows:
            gz.write((json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n').encode())
            n += 1
    return n


# ------------------------------------------------------------------------------ m2d-dependent
def ledger_rows_for(ns: SimpleNamespace, F, bank, st, cal, dec, honest, U, rids: List[int],
                    extra: Optional[Mapping] = None) -> List[dict]:
    """Benign-export rows of frame rows ``rids`` under decisions ``dec`` (m2d run required)."""
    C, S60 = ns.C, ns.S60
    masks = C.masks()
    fw = S60.flags_and_witnesses(F, bank, st, cal, dec, honest, U, rids)
    des: Dict[int, set] = {}
    for d, per_pool in cal.designated.items():
        for dd in per_pool.values():
            for rid in dd.values():
                des.setdefault(int(rid), set()).add(d)
    out = []
    for k, rid in enumerate(rids):
        r = F.rows[rid]
        f, wit = fw[rid]
        code = int(dec['union'][rid])
        th = float(dec['threshold'][rid])
        ins1 = any(cal.n_other[d][rid] < cal.min_units for d in DIMS if d in cal.pool and cal.pool[d][rid] >= 0)
        reason = unknown_reason(code, bool(masks['config_ok'][rid]), th, ins1)
        dims = dims_block(rid, st, dec, cal.p_lo, cal.p_hi, cal.n_other, cal.p_floor)
        half = 'D' if C.half(r['cluster']) == 0 else 'E'
        out.append(export_row(r, code, f, wit, dims, reason, th, bool(masks['config_ok'][rid]),
                              des.get(rid, ()) if r['kind'] == 'benign' else (), half, extra))
        if k and k % 20000 == 0:
            print(f'  rows {k}/{len(rids)}', flush=True)
    return out


def target_ledger_rows(ns: SimpleNamespace, F, st, cal, dec, fw, rids: List[int], extra: Optional[Mapping] = None):
    """Calls-ledger and witness-ledger rows of target rows ``rids`` (restates write_ledgers)."""
    C = ns.C
    masks = C.masks()
    calls, wl = [], []
    for rid in rids:
        r = F.rows[rid]
        f, wit = fw[rid]
        code = int(dec['union'][rid])
        th = float(dec['threshold'][rid])
        ins1 = any(cal.n_other[d][rid] < cal.min_units for d in DIMS if d in cal.pool and cal.pool[d][rid] >= 0)
        row = {'trace_id': r['trace_id'], 'family': r['family'], 'lep': r['lep'], 'topology': r['topology'],
               'mode': r['mode'], 'campaign': r['campaign'], 'half': 'D' if C.half(r['cluster']) == 0 else 'E',
               'reference_pair': r['subset'], 'references': r['refs'], 'wiring': r['wiring'],
               'call': lab(code), 'category': category(code, f),
               'unknown_reason': unknown_reason(code, bool(masks['config_ok'][rid]), th, ins1), 'flags': f,
               'threshold_m': th if math.isfinite(th) else None,
               'dims': dims_block(rid, st, dec, cal.p_lo, cal.p_hi, cal.n_other, cal.p_floor)}
        if extra:
            row.update(extra)
        calls.append(row)
        for w in wit:
            wl.append(dict({'trace_id': r['trace_id'], 'family': r['family'], 'lep': r['lep']}, **w, **(extra or {})))
    return calls, wl

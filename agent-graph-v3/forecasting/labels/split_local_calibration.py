"""SENSITIVITY VARIANT (not the authoritative labels): M2 calls recalibrated on benign calibration
units from inside a forecasting split only.

Motivation (docs/LABELS.md section 6): the frozen M2 p-values are leave-one-CLUSTER-out ranks
against the designated benign units of ALL other related-document clusters, and the joint OR
threshold m* is an order statistic over the same cross-cluster units.  A train-split execution's
label therefore depends on benign units of test-split clusters (and vice versa).  This script
recomputes the calls with the frozen statistic and the frozen calibration procedure, changing ONLY
which benign rows may be designated calibration units, through m2d's own ``unit_filter`` hook
(``m2d.design.decide`` -> ``m2d.calib.Calibrated(unit_filter=...)``):

  within_split   labels of split s are calibrated on units of split-s fixtures only
                 (manuscript: "a sensitivity analysis recalibrates labels within each split")
  train_units    labels of every split are calibrated on units of TRAIN fixtures only
                 (a deployed instrument calibrated once on development data)

Everything else is frozen: statistic (``design.rc1_stat``), weights, budget, stage-2 pooling
(campaign where identifiable -- now counted over the restricted units), LOCO, admissibility mask,
minimum support (39 units; smaller splits therefore produce more 'unknown' calls -- reported, not
tuned away).  The authoritative ledgers and m2d code are never modified; outputs go to a separate
directory in the calls-ledger / witness-ledger / benign-export formats with extra fields
``calibration_variant`` and ``calibration_units_split``.  Point the dataset builder at them with
config overrides (``labels.m2.calls_ledger=...`` etc.) to build the sensitivity dataset.

Requires a cluster-disjoint (strict / in-distribution / held-out-family) split manifest from
scripts/make_splits.py.  DO NOT RUN ON A LOGIN NODE (see forecasting/slurm/split_local_calibration.sbatch).
"""
from __future__ import annotations

import argparse
import collections
import json
import hashlib
import shutil
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from forecasting.labels import m2d_bridge as MB  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MODES = ('within_split', 'train_units')
SPLITS = ('train', 'val', 'test')


def unit_split_of(mode: str, split: str) -> str:
    if mode == 'within_split':
        return split
    if mode == 'train_units':
        return 'train'
    raise ValueError(mode)


def make_unit_filter(fixture_split, unit_split: str):
    """Benign rows eligible as calibration units: m2d's default rule (shape-matched references)
    restricted to fixtures of ``unit_split``."""
    def uf(b):
        return bool(b['refs_shape_matched']) and fixture_split.get(b['fixture']) == unit_split
    return uf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pkg', default=str(REPO / MB.DEFAULT_PKG))
    ap.add_argument('--scratch', default=os.environ.get('M2D_SCRATCH', MB.DEFAULT_SCRATCH))
    ap.add_argument('--repo', default=None)
    ap.add_argument('--split-manifest', required=True)
    ap.add_argument('--mode', choices=MODES, default='within_split')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--target-templates', required=True,
                    help='target_templates.jsonl.gz of the profile\'s benign export (structure only, unchanged by '
                         'calibration); copied next to the split-local benign export, without which the primary '
                         'template_matched policy would exclude every benign execution (audit 2026-12-13, splits F2)')
    a = ap.parse_args(argv)
    if os.environ.get('PYTHONHASHSEED') != '0':
        sys.exit('set PYTHONHASHSEED=0')
    if not os.environ.get('SLURM_JOB_ID') and not os.environ.get('FORECASTING_ALLOW_LOGIN_NODE'):
        sys.exit('refusing to run outside a Slurm job (heavy)')
    man = json.loads(Path(a.split_manifest).read_text())
    if not man.get('cluster_disjoint'):
        sys.exit('split manifest is not cluster-disjoint; split-local calibration is undefined for it')
    fsplit = man['fixture_split']
    t0 = time.time()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ns = MB.setup(a.pkg, a.scratch, str(out), a.repo)
    F = ns.EV.Frame('wiring')
    bank = ns.EV.load_bank('m2d')
    U = ns.C.units()
    st = ns.DS.rc1_stat(bank)
    honest = ns.DS.rc1_stat(bank, honest=True)
    calls, wits, benign = [], [], []
    decided = {}
    census = {}
    for s in SPLITS:
        us = unit_split_of(a.mode, s)
        if us not in decided:
            cc = dict(ns.DS.FINAL_CAL, unit_filter=make_unit_filter(fsplit, us))
            _, cal, dec = ns.C.decide(F, bank, 'rc1', st=st, cal_cfg=cc)
            decided[us] = (cal, dec)
            print(f'decided with {us} units: {len(cal.benign_units())} designated units', round(time.time() - t0), 's',
                  flush=True)
        cal, dec = decided[us]
        extra = {'calibration_variant': a.mode, 'calibration_units_split': us, 'split': s}
        T_s = [rid for rid in F.T if fsplit.get(F.rows[rid]['fixture']) == s]
        fw = ns.S60.flags_and_witnesses(F, bank, st, cal, dec, honest, U, T_s)
        c, w = MB.target_ledger_rows(ns, F, st, cal, dec, fw, T_s, extra)
        calls += c
        wits += w
        for tid in sorted(F.frame_ids - set(F.rid_of)):
            if fsplit.get(tid.split('.')[0]) == s:
                calls.append(dict({'trace_id': tid, 'call': 'unknown', 'category': 'unknown',
                                   'unknown_reason': 'no_early_reference_pair'}, **extra))
        B_s = [r['rid'] for r in F.rows if r['kind'] in ('benign', 'heldout') and fsplit.get(r['fixture']) == s]
        benign += MB.ledger_rows_for(ns, F, bank, st, cal, dec, honest, U, B_s, extra)
        census[s] = {'units_split': us, 'designated_units': int(len(cal.benign_units())),
                     'targets': dict(collections.Counter(r['call'] for r in c)),
                     'benign_rows': dict(collections.Counter(r['call'] for r in benign if r['split'] == s))}
    n1 = MB.write_jsonl_gz(out / 'calls_ledger.jsonl.gz', sorted(calls, key=lambda r: r['trace_id']))
    n2 = MB.write_jsonl_gz(out / 'witness_ledger.jsonl.gz', sorted(wits, key=lambda r: (r['trace_id'], r['dim'])))
    n3 = MB.write_jsonl_gz(out / 'benign_pseudotargets.jsonl.gz',
                           sorted(benign, key=lambda r: (r['trace_id'], str(r['template']), str(r['rotation']))))
    shutil.copyfile(a.target_templates, out / 'target_templates.jsonl.gz')
    (out / 'manifest.json').write_text(json.dumps({
        'kind': 'agentprop-split-local-m2-calibration (SENSITIVITY, not authoritative)', 'mode': a.mode,
        'split_manifest': str(Path(a.split_manifest).resolve()), 'split_setting': man.get('setting'),
        'split_manifest_sha256': hashlib.sha256(Path(a.split_manifest).read_bytes()).hexdigest(),
        'target_templates_source': str(Path(a.target_templates).resolve()),
        'split_seed': man.get('seed'), 'm2d_version_recorded_only': ns.VERSION, 'scratch': str(ns.paths.SCRATCH),
        'rows': {'calls': n1, 'witness': n2, 'benign': n3}, 'census': census,
        'seconds': round(time.time() - t0, 1)}, sort_keys=True, indent=1))
    print(json.dumps(census, indent=1), flush=True)


if __name__ == '__main__':
    main()

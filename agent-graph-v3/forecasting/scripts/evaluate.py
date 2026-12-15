"""Evaluate test predictions with per-scope thresholds chosen on validation predictions.

    python -m forecasting.scripts.evaluate --split-manifest M.json --val-pred val.npz --test-pred test.npz
        --out report.json [--task m2|m3] [--cache-dir DIR] [--config ...] [--profile P] [--set k=v ...]
        [--population P] [--eval-population P] [--level event|handoff] [--boundary B] [--benign-policy B]
        [--runtime runtime.json] [--compare-val-pred v2.npz --compare-test-pred t2.npz]
        [--reference-val-pred vr.npz --reference-test-pred tr.npz [--reference-name position_control]]
        [--landmark-k K] [--event-landmarks 4,8,16] [--position-bins 0,1,2,4,...] [--handoff-bins 0,1,2,...]
        [--landmark-n-min N] [--strata-n-min N] [--within-families lep_x_handoff_landmark,...] [--no-lep-oracle]

One run produces every block of docs/EVALUATION.md: the PRIMARY scope (headline; perturbed executions,
alarms vs complete-evidence negatives) and the OPERATIONAL scope (benign + perturbed), each with its own
validation threshold, incomplete-evidence sensitivities, strata, and the landmark / matched-opportunity /
position-stratified sensitivities.  Validation predictions are scored on the TRAINING population;
thresholds are chosen on the scope-matching subset of it.  The test population defaults to every
determinate M2 call (``evaluation.test_population``: all_determinate), from which the scopes are sliced.
``--compare-*`` adds paired cluster-bootstrap differences (method - comparison) per scope;
``--reference-*`` evaluates a reference method (the position-only control) under the same scopes and
sensitivities and adds paired differences (method - reference).  Output JSON is deterministic (sorted keys,
seeded bootstrap, no timestamps).

Within-LEP / joint evaluation (docs/EVALUATION.md sec. 9-11): ``primary.within_lep`` and the top-level
``headline_summary`` put pooled perturbed-only metrics next to within-LEP, position-matched and joint
LEP x position metrics for the method and (with ``--reference-*``) the position-only control, with paired
differences.  Unless ``--no-lep-oracle``, the training-split LEP alarm rates are read from the cache in the
same pass (training LABELS only; no training predictions) and the LEP score is reported as a PRIVILEGED
ORACLE DIAGNOSTIC CONTROL in blocks named ``lep_oracle_diagnostic`` -- never a method row or competitor.

Validation populations (D3) are recorded in ``validation_populations``: HPO selection, early stopping and
Platt scaling (from the predictions' meta), and the per-scope threshold populations (primary: perturbed
validation executions; operational: benign + perturbed validation executions).
"""
from __future__ import annotations

import argparse

import numpy as np
import json
import sys
from pathlib import Path
from typing import Mapping, Optional

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from forecasting.data import config as C  # noqa: E402
from forecasting.data.builder import cache_manifest, iter_cache, label_policy, make_dataset, split_datasets  # noqa: E402
from forecasting.evaluation import within as W  # noqa: E402
from forecasting.evaluation.landmark import LandmarkConfig  # noqa: E402
from forecasting.evaluation.predictions import load_predictions, restrict_to_predictions  # noqa: E402
from forecasting.evaluation.report import (DEFAULT_STRATA_N_MIN, STRATA_FIELDS, compare_scopes, evaluate,  # noqa: E402
                                           jsonable, reference_report, scope_thresholds, scopes_for)
from forecasting.labels.instances import SETS  # noqa: E402
from forecasting.labels.ledgers import sha256_file  # noqa: E402
from forecasting.labels.m2 import POPULATION_SETS  # noqa: E402

ORACLE_CHUNK = 2000


def _load_records(cache, man, task: str, pol: dict, bea: bool, oracle: bool, train_info: Optional[dict] = None):
    """(val + test records, LEP oracle record or None) in ONE pass over the cache.  Training records are
    used only for the oracle's training-split LEP alarm rates (labels; perturbed executions of the primary
    scope population) and are discarded chunk by chunk.  ``train_info`` (a dict) additionally collects, from the
    same pass, the training executions' companies (unseen-company subset) and (EvalMeta, alarmed) of the primary
    population (design-cell oracle diagnostic)."""
    asg = man['assignment']
    want = {u for u, s in asg.items() if s in ('val', 'test')}
    need_train = oracle or train_info is not None
    train = {u for u, s in asg.items() if s == 'train'} if need_train else set()
    sc = scopes_for(task)[0]
    opol = dict(pol, population=sc.population_set)
    recs, pairs, chunk = [], [], []
    if train_info is not None:
        train_info.setdefault('companies', set())
        train_info.setdefault('primary', [])

    def flush():
        if chunk:
            ds, labs = make_dataset(chunk, task, purpose='eval', benign_export_available=bea, **opol)
            pairs.extend(W.oracle_pairs(ds, sc.condition, SETS[sc.population_set]))
            if train_info is not None:
                for u, m in ds.meta.items():
                    lab = labs.get(u)
                    if lab is not None and getattr(lab, 'population', None) in ('alarm', 'neg_complete'):
                        train_info['primary'].append((m, lab.status == 'alarm'))
            chunk.clear()
    for rec in iter_cache(cache, want | train):
        if rec.ex.uid in want:
            recs.append(rec)
        else:
            if train_info is not None:
                train_info['companies'].add(rec.meta.company)
            if rec.meta.condition == sc.condition:
                chunk.append(rec)
                if len(chunk) >= ORACLE_CHUNK:
                    flush()
    flush()
    if not oracle:
        return recs, None
    if not pairs:
        return recs, {'available': False, 'reason': 'no training-split executions of the primary population in the cache'}
    return recs, W.lep_oracle_rates(pairs)


def _ints(s):
    return None if s in (None, '') else [int(x) for x in str(s).split(',') if x.strip()]


def _platt_parity(val_ds, vp, test_ds, tp, bins: int) -> dict:
    """ECE / Brier of the primary scope after ONE Platt map fitted on the method's perturbed-validation predictions
    (execution-balanced), applied to every method alike -- neural scores are otherwise uncalibrated sigmoid outputs
    and classical ones already Platt-scaled, so raw calibration is not comparable across classes (approved D-m,
    2026-12-14).  Monotone: rankings unchanged."""
    from forecasting.evaluation.metrics import brier, ece
    from forecasting.labels.instances import rebalance
    from forecasting.models.classical_common import Platt

    def arrays(ds, preds):
        insts = rebalance([i for i in ds.instances if ds.meta[i.uid].condition == 'perturbed'
                           and i.population in ('alarm', 'neg_complete') and (i.uid, i.cutoff) in preds])
        return (np.asarray([i.y for i in insts], float), np.asarray([preds[(i.uid, i.cutoff)] for i in insts], float),
                np.asarray([i.weight for i in insts], float))
    yv, sv, wv = arrays(val_ds, vp)
    yt, st, wt = arrays(test_ds, tp)
    if not len(yv) or not len(yt) or yv.min() == yv.max():
        return {'available': False}
    pl = Platt().fit(sv, yv, wv)
    cal = pl(st)
    return {'available': True, 'platt': pl.state(), 'population': 'primary scope, exec-balanced',
            'ece_raw': ece(yt, st, wt, bins), 'brier_raw': brier(yt, st, wt),
            'ece_platt_parity': ece(yt, cal, wt, bins), 'brier_platt_parity': brier(yt, cal, wt)}


def _primary_endpoint_block(val_ds, val_labels, test_ds, test_labels, scores, ref_scores, ref_name, ep_cfg: Mapping,
                            level: Optional[str], train_primary) -> dict:
    """The primary endpoint of ONE prediction file (single seed; the confirmatory multi-seed analysis is
    scripts/confirmatory.py), the reference control on the same rows, and the privileged DESIGN-CELL ORACLE
    diagnostic (training alarm rate of the execution's design cell: exactly 1/2 on the endpoint by construction;
    its within-LEP and pooled AUROC are the bar that design-level knowledge alone reaches)."""
    from forecasting.evaluation import endpoint as EP
    boundary = ep_cfg.get('boundary', EP.DEFAULT_BOUNDARY)
    k_max = int(ep_cfg.get('k_max', EP.K_MAX))
    try:
        if level is None:
            level = ep_cfg.get('level')
        if level is None:
            _, rec = EP.choose_level(val_ds, val_labels, k_max, boundary)
            level = rec['chosen']
        rows = EP.endpoint_rows(test_ds, test_labels, EP.level_fields(level), level, k_max, boundary)
    except ValueError as exc:
        return {'available': False, 'reason': str(exc)}
    out = {'available': True, 'level': level, 'boundary': boundary,
           'method': EP.endpoint_summary(rows, EP.scores_for(rows, scores))}
    if ref_scores is not None:
        out['reference'] = {'name': ref_name, **EP.endpoint_summary(rows, EP.scores_for(rows, ref_scores))}
    out['design_cell_oracle_diagnostic'] = EP.design_cell_oracle(train_primary, EP.level_fields(level), test_ds,
                                                                 test_labels)
    prow = EP.endpoint_rows(test_ds, test_labels, EP.level_fields(level), level, k_max, EP.PROSPECTIVE['boundary'],
                            anchor=EP.PROSPECTIVE['anchor'])
    out['prospective_landmark_sensitivity'] = {'definition': EP.PROSPECTIVE,
                                               'method': EP.endpoint_summary(prow, EP.scores_for(prow, scores))}
    if ref_scores is not None:
        out['prospective_landmark_sensitivity']['reference'] = EP.endpoint_summary(prow, EP.scores_for(prow, ref_scores))
    return out


def with_split_groups(recs, man: Mapping, unit: str):
    """Attach the manifest's split group to every record's EvalMeta when the bootstrap unit is ``split_group``
    (approved D-d 2026-12-14: resample the unit the split keeps together).  A manifest without ``fixture_group``
    (written before 2026-12-14) falls back to the related-document cluster, recorded."""
    import dataclasses
    if unit != 'split_group':
        return recs, {'unit': unit}
    fg = man.get('fixture_group')
    if not fg:
        out = [dataclasses.replace(r, meta=dataclasses.replace(r.meta, split_group=r.meta.cluster)) for r in recs]
        return out, {'unit': 'split_group', 'source': 'cluster (manifest has no fixture_group)'}
    out = []
    for r in recs:
        g = fg.get(r.meta.fixture_id)
        if g is None:
            raise SystemExit(f'fixture {r.meta.fixture_id} has no group in the manifest')
        out.append(dataclasses.replace(r, meta=dataclasses.replace(r.meta, split_group=g)))
    return out, {'unit': 'split_group', 'grouping': man.get('grouping'), 'source': 'manifest fixture_group'}


def main(argv=None):
    ap = argparse.ArgumentParser(description='evaluate forecaster predictions')
    ap.add_argument('--config', default=None)
    ap.add_argument('--profile', default=None)
    ap.add_argument('--set', action='append', default=[], dest='overrides')
    ap.add_argument('--cache-dir', default=None)
    ap.add_argument('--split-manifest', required=True)
    ap.add_argument('--task', choices=('m2', 'm3'), default='m2')
    ap.add_argument('--val-pred', required=True)
    ap.add_argument('--test-pred', required=True)
    ap.add_argument('--compare-val-pred', default=None)
    ap.add_argument('--compare-test-pred', default=None)
    ap.add_argument('--reference-val-pred', default=None, help='reference method (position-only control) validation predictions')
    ap.add_argument('--reference-test-pred', default=None)
    ap.add_argument('--reference-name', default=None)
    ap.add_argument('--runtime', default=None, help='JSON with train_seconds / per_event_latency_ms / peak_gpu_mem_bytes')
    ap.add_argument('--population', default=None, help='training population (validation predictions)')
    ap.add_argument('--eval-population', default=None,
                    help='test population (default: evaluation.test_population = all_determinate for M2)')
    ap.add_argument('--level', choices=('event', 'handoff'), default=None)
    ap.add_argument('--boundary', default=None)
    ap.add_argument('--benign-policy', default=None)
    ap.add_argument('--landmark-k', type=int, default=None, help='handoff landmarks k = 1..K')
    ap.add_argument('--event-landmarks', default=None, help='comma-separated event-index landmarks')
    ap.add_argument('--position-bins', default=None, help='comma-separated event-index bin edges (start at 0)')
    ap.add_argument('--handoff-bins', default=None, help='comma-separated handoffs-seen bin edges (start at 0)')
    ap.add_argument('--landmark-n-min', type=int, default=None, help='per-class executions for per-landmark / per-bin metrics')
    ap.add_argument('--strata-n-min', type=int, default=None,
                    help='per-class executions for stratum, within-LEP and joint-cell metrics (default 20)')
    ap.add_argument('--within-families', default=None,
                    help='comma-separated joint LEP x position families (default: all of '
                         + ','.join(W.JOINT_FAMILIES) + '); lep and handoff_landmark are always evaluated')
    ap.add_argument('--no-lep-oracle', action='store_true',
                    help='skip the LEP oracle diagnostic (privileged; needs the training split in the cache)')
    ap.add_argument('--restrict', action='append', default=[],
                    help='evaluation-only subset of the test split (evaluation/subsets.py), repeatable: evidence_free, '
                         'stage_start, lead_events_ge:N, lead_checkpoints_ge:N, unseen_company, e_half, '
                         'exclude_heldout_benign')
    ap.add_argument('--endpoint-level', default=None,
                    help='design-cell level of the primary-endpoint block (default: config, else chosen on validation)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if bool(a.compare_val_pred) != bool(a.compare_test_pred) or bool(a.reference_val_pred) != bool(a.reference_test_pred):
        ap.error('--compare-* and --reference-* need both the validation and the test predictions')
    cfg = C.load_config(a.config, a.profile, a.overrides)
    ev = C.get(cfg, 'evaluation') or {}
    cache = a.cache_dir or C.get(cfg, 'cache.dir')
    man = json.loads(Path(a.split_manifest).read_text())
    pol = label_policy(cfg, population=a.population, level=a.level, onset_boundary=a.boundary,
                       benign_policy=a.benign_policy)
    if a.task == 'm3':
        pol['population'] = 'm3'
    test_pop = a.eval_population or (ev.get('test_population', 'all_determinate') if a.task == 'm2' else None)
    cm = cache_manifest(cache)
    bea = cm.get('benign_export_available', False)
    train_info: dict = {}
    recs, oracle = _load_records(cache, man, a.task, pol, bea, not a.no_lep_oracle, train_info)
    recs, unit_record = with_split_groups(recs, man, ev.get('bootstrap_unit', 'cluster'))
    ds = split_datasets(recs, man, a.task, eval_population=test_pop, benign_export_available=bea, **pol)
    val_ds, val_labels = ds['val']
    test_ds, test_labels = ds['test']
    restriction = []
    if a.restrict:
        from forecasting.evaluation.subsets import calls_ledger_halves, restrict_all
        trval = set(train_info.get('companies', set())) | {m.company for m in val_ds.meta.values()}
        halves = (calls_ledger_halves(C.get(cfg, 'labels.m2.calls_ledger'))
                  if any(r.startswith('e_half') for r in a.restrict) else None)
        test_ds, restriction = restrict_all(test_ds, test_labels, a.restrict, trval, halves)
    rule, target = ev.get('threshold_rule', 'max_f1'), ev.get('target_alert_rate')
    common = dict(task=a.task, level=pol['level'], unit=ev.get('bootstrap_unit', 'cluster'),
                  n_boot=int(ev.get('n_boot', 2000)), seed=int(ev.get('seed', 20270301)))
    lm = LandmarkConfig.from_mapping(ev.get('landmarks'), handoff_k=a.landmark_k,
                                     event_positions=_ints(a.event_landmarks), position_bins=_ints(a.position_bins),
                                     handoff_bins=_ints(a.handoff_bins), min_executions=a.landmark_n_min)

    vp, vmeta = load_predictions(a.val_pred)
    tp, tmeta = load_predictions(a.test_pred)
    extra = {}
    if a.compare_val_pred:
        extra['compare'] = load_predictions(a.compare_val_pred) + load_predictions(a.compare_test_pred)
    if a.reference_val_pred:
        extra['reference'] = load_predictions(a.reference_val_pred) + load_predictions(a.reference_test_pred)
    required = POPULATION_SETS['primary'] if a.task == 'm2' else None      # M3: every test execution
    provenance = check_prediction_provenance(
        {'val': vmeta, 'test': tmeta, **{f'{k}_val': e[1] for k, e in extra.items()},
         **{f'{k}_test': e[3] for k, e in extra.items()}}, a.task, pol, sha256_file(a.split_manifest))
    test_ds, coverage = restrict_to_predictions(test_ds, [tp] + [e[2] for e in extra.values()], required)

    thr = scope_thresholds(val_ds, vp, a.task, rule, target)
    runtime = json.loads(Path(a.runtime).read_text()) if a.runtime else {}
    n_min = int(a.strata_n_min or ev.get('strata_min_executions', DEFAULT_STRATA_N_MIN))
    fams = tuple(a.within_families.split(',')) if a.within_families else W.ALL_FAMILIES
    unknown = sorted(set(fams) - set(W.ALL_FAMILIES))
    if unknown:
        ap.error(f'unknown --within-families {unknown}; choose from {list(W.ALL_FAMILIES)}')
    ref_name = None
    if 'reference' in extra:
        ref_name = a.reference_name or row_name(extra['reference'][3], 'reference')
    rep = evaluate(test_ds, tp, thresholds=thr, ece_bins=int(ev.get('ece_bins', 10)),
                   budgets=ev.get('alert_budgets', (0.01, 0.05, 0.1, 0.2)), runtime=runtime,
                   labels=test_labels if a.task == 'm2' else None,
                   strata_fields=tuple(ev.get('strata_fields', STRATA_FIELDS)), strata_n_min=n_min,
                   landmarks=lm, sensitivity_ci=bool(ev.get('sensitivity_ci', True)),
                   reference_scores=extra['reference'][2] if 'reference' in extra else None,
                   reference_name=ref_name or 'reference',
                   lep_oracle=oracle if (oracle and oracle.get('available', True)) else None,
                   within_families=fams, method_name=row_name(vmeta), **common)
    rep['prediction_provenance'] = provenance
    rep['bootstrap_unit_record'] = unit_record
    rep['restriction'] = restriction
    rep['calibration_platt_parity'] = _platt_parity(val_ds, vp, test_ds, tp, int(ev.get('ece_bins', 10)))
    if a.task == 'm2':
        rep['primary_endpoint'] = _primary_endpoint_block(
            val_ds, val_labels, test_ds, test_labels, tp, extra.get('reference', (None, None, None, None))[2],
            ref_name, ev.get('endpoint') or {}, a.endpoint_level, train_info.get('primary', []))
    rep['lep_oracle_availability'] = ({'evaluated': False, 'reason': '--no-lep-oracle'} if a.no_lep_oracle else
                                      {'evaluated': bool(oracle.get('available', True)),
                                       'reason': oracle.get('reason'), 'role': W.ORACLE_ROLE})
    rep['threshold_records'] = thr
    rep['validation_populations'] = _validation_populations(vmeta, thr)
    rep['policy'] = pol
    rep['test_population'] = test_pop
    rep['prediction_coverage'] = coverage
    rep['protocol'] = {k: vmeta.get(k) for k in ('selection_population', 'fit_val_population', 'train_condition')}
    rep['split'] = {k: man.get(k) for k in ('setting', 'held_out', 'variant', 'seed', 'grouping', 'cluster_disjoint')}
    rep['predictions_meta'] = {'val': vmeta, 'test': tmeta}
    rep['labels_census'] = _census(test_labels)
    rep['cache_inputs'] = cm.get('inputs')
    rep['versions_recorded_only'] = cm.get('versions_recorded_only')
    if 'compare' in extra:
        cvp, _, ctp, cmeta = extra['compare']
        cthr = scope_thresholds(val_ds, cvp, a.task, rule, target)
        rep['paired_comparison'] = {'comparison_meta': cmeta, 'thresholds_comparison': cthr,
                                    'method_minus_comparison': compare_scopes(
                                        test_ds, tp, ctp, thresholds_a=thr, thresholds_b=cthr, landmarks=lm,
                                        strata_n_min=n_min, **common)}
    if 'reference' in extra:
        rvp, _, rtp, rmeta = extra['reference']
        rthr = scope_thresholds(val_ds, rvp, a.task, rule, target)
        ref = reference_report(test_ds, rtp, thresholds=rthr, ece_bins=int(ev.get('ece_bins', 10)),
                               budgets=ev.get('alert_budgets', (0.01, 0.05, 0.1, 0.2)), landmarks=lm, **common)
        mmr = compare_scopes(test_ds, tp, rtp, thresholds_a=thr, thresholds_b=rthr, landmarks=lm, within_lep=False,
                             strata_n_min=n_min, **common)
        mmr['primary']['within_lep'] = 'see primary.within_lep.method_minus_reference (same draws)'
        ref.update({'name': ref_name, 'meta': rmeta, 'threshold_records': rthr, 'method_minus_reference': mmr})
        rep['reference'] = ref
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(jsonable(rep), sort_keys=True, indent=1))
    print(f'wrote {a.out}: thresholds ' + ', '.join(f'{k} {v["threshold"]:.4g}' for k, v in sorted(thr.items())))
    print('\n'.join(rep['headline_summary']['table']))


def row_name(meta: dict, default: str = 'method') -> str:
    """Report row name: the method CONFIG (xgboost vs xgboost_content, ...), plus ablation / seed.  The
    registry name alone collides across configs (audit 2026-12-13, fairness F9)."""
    name = str(meta.get('config_name') or meta.get('method') or default)
    if meta.get('ablation'):
        name += f"/{meta['ablation']}"
    if meta.get('seed') is not None:
        name += f"/seed{meta['seed']}"
    return name


def check_prediction_provenance(metas: dict, task: str, pol: dict, manifest_sha: str) -> dict:
    """Refuse predictions made under another task, split manifest or instance-defining label policy
    (boundary, instance end, level, population) than this evaluation; the benign policy and its selection
    seed may differ (evaluation-time relabelling).  Predictions written before 2026-12-13 carry no record:
    reported as unverified (audit 2026-12-13, fairness F10)."""
    from forecasting.scripts.train import INSTANCE_POLICY_KEYS
    out = {}
    for k, m in metas.items():
        if not m.get('label_policy') or not m.get('split_manifest_sha256'):
            out[k] = 'unverified (no provenance in the predictions)'
            continue
        bad = [f'task {m.get("task")} != {task}'] if m.get('task') not in (None, task) else []
        if m['split_manifest_sha256'] != manifest_sha:
            bad.append('split manifest differs')
        lp = m['label_policy']
        bad += [f'{x}: {lp.get(x)!r} != {pol.get(x)!r}' for x in INSTANCE_POLICY_KEYS
                if x != 'population' and lp.get(x) != pol.get(x)]
        if bad:
            raise SystemExit(f'{k} predictions were made under another setting: {bad}')
        out[k] = 'verified'
    return out


def _validation_populations(vmeta, thr) -> dict:
    """Which validation executions set what (D3), from the predictions' meta and the threshold records."""
    sel = vmeta.get('selection_population')
    fit_val = vmeta.get('fit_val_population')
    fit_eff = None if fit_val is None else (sel if fit_val == 'selection' else 'all')
    return {'hpo_selection': sel, 'fit_validation': fit_val,
            'early_stopping_and_platt_calibration': fit_eff,
            'calibration_note': 'Platt scaling and early stopping are fit once, inside fit, on the fit-validation '
                                'population; both scopes use the same calibrated scores, and each scope threshold '
                                'absorbs its own prevalence',
            'thresholds': {k: {kk: v.get(kk) for kk in ('validation_population', 'condition', 'population_set',
                                                        'populations', 'n_executions', 'by_condition', 'rule')}
                           for k, v in sorted(thr.items())}}


def _census(labels) -> dict:
    from collections import Counter
    c = Counter()
    for lab in labels.values():
        c[f'{getattr(lab, "status", None)}|{getattr(lab, "population", None)}|{getattr(lab, "reason", None)}'] += 1
    return dict(sorted(c.items()))


if __name__ == '__main__':
    main()

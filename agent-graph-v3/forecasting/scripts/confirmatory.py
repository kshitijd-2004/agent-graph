"""Confirmatory analysis of the PRIMARY ENDPOINT (docs/PREREGISTRATION.md sections 3-5; approved 2026-12-14).

    python -m forecasting.scripts.confirmatory --profile P --split-manifest M.json --split val|test \
        --method prophunter=RUN_DIR --method structural=RUN_DIR --method xgboost_content=RUN_DIR \
        --method gru=RUN_DIR --method dygformer=RUN_DIR [--method <diagnostic>=RUN_DIR ...] \
        --out DIR [--prereg PREREGISTRATION.json]

Every RUN_DIR is a scripts/train.py run directory: ``selected/{split}_pred.npz`` (seed 0) and
``seeds/seed<k>/{split}_pred.npz`` (refits).  For each method and seed it computes the pair-weighted design-cell x
handoff-landmark AUROC on the SAME rows (evaluation/endpoint.py; the level is the pre-registered one on test, the
validation-chosen one on val), then:

* per method: mean over seeds, seed SD, every seed's value, and a 95% interval from the TWO-LEVEL bootstrap
  (resampling units = split groups, shared across methods; training seeds resampled with replacement within each
  method) -- fixture-cluster AND training-seed uncertainty;
* confirmatory family: PropHunter minus each of the four primary baselines (structural, XGBoost, GRU, DyGFormer):
  difference of seed means, 95% interval, two-sided bootstrap p-value, Holm-adjusted p-values (FWER 0.05) and
  the adjusted decision -- effect sizes and intervals first, significance second;
* secondary (descriptive, unadjusted, labelled): PropHunter minus every diagnostic given (telemetry +/- time,
  Independent Cascade +/- position, enhanced position control, ...), the equal-weight-across-LEP sensitivity and
  the per-landmark values;
* ``--split val`` additionally evaluates the pre-registered SEED-ESCALATION rule (validation only).

Test-scoring guard: ``--split test`` requires ``--prereg`` (the hash-committed pre-registration record) whose
split-manifest, cache-manifest and code hashes match the inputs of this run, and refuses to run twice in one output
directory (``TEST_SCORED.json``): the test split is scored once, by one logged job.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from forecasting.evaluation import endpoint as EP  # noqa: E402

PRIMARY_METHOD = 'prophunter'
PRIMARY_BASELINES = ('structural', 'xgboost_content', 'gru', 'dygformer')
N_BOOT = 2000
BOOT_SEED = 20270301
ALPHA = 0.05
#: pre-registered seed-escalation rule (validation only; symmetric in the methods; never reads a difference):
#: if the standard error of the 5-seed mean endpoint (SD / sqrt(5)) of ANY primary learned method exceeds this,
#: five more seeds are added to EVERY primary learned method before the test split is scored
SEED_SE_MAX = 0.005
DETERMINISTIC = ('structural',)


def holm(pvals: Mapping[str, float], alpha: float = ALPHA) -> Dict[str, Dict[str, float]]:
    """Holm step-down adjusted p-values (monotone) and rejections at family-wise level ``alpha``."""
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: Dict[str, Dict[str, float]] = {}
    running = 0.0
    stop = False
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        reject = (not stop) and p <= alpha / (m - i)
        if not reject:
            stop = True
        out[k] = {'p': p, 'p_holm': adj, 'reject_at_fwer': bool(reject)}
    return out


def _pred_paths(run_dir: Path, split: str) -> List[Tuple[int, Path]]:
    out = [(0, run_dir / 'selected' / f'{split}_pred.npz')]
    sd = run_dir / 'seeds'
    if sd.is_dir():
        for p in sorted(sd.glob('seed*')):
            out.append((int(p.name[4:]), p / f'{split}_pred.npz'))
    missing = [str(p) for _, p in out if not p.exists()]
    if missing:
        raise SystemExit(f'missing predictions: {missing}')
    return out


def two_level_bootstrap(per_method_scores: Mapping[str, List[np.ndarray]], rows: EP.EndpointRows,
                        n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Point estimates (mean over seeds) and bootstrap replicates of every method's seed-mean endpoint.

    Replicate b: one multinomial draw of the resampling units (split groups), SHARED by all methods and seeds (paired
    comparisons on identical evaluation populations); for every method an independent draw of its seeds with
    replacement; the statistic is the mean over the drawn seeds of the pair-weighted AUROC under the unit weights."""
    pairs = EP.within_cell_pairs(rows)
    gidx, groups = EP.group_index(rows)
    rng = np.random.default_rng(seed)
    point = {m: float(np.mean([EP.pair_auroc(s, pairs) for s in ss])) for m, ss in per_method_scores.items()}
    reps = {m: np.empty(n_boot) for m in per_method_scores}
    G = len(groups)
    for b in range(n_boot):
        cnt = rng.multinomial(G, np.full(G, 1.0 / G)).astype(np.float64)
        w = cnt[gidx]
        for m, ss in per_method_scores.items():
            pick = rng.integers(0, len(ss), len(ss))
            reps[m][b] = np.mean([EP.pair_auroc(ss[i], pairs, w) for i in pick])
    return point, reps


def _ci(v: np.ndarray) -> List[float]:
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float('nan')] * 2


def compare(point, reps, a: str, b: str) -> Dict[str, object]:
    d = reps[a] - reps[b]
    d = d[np.isfinite(d)]
    p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else float('nan')
    return {'difference': point[a] - point[b], 'ci95': _ci(d), 'p_two_sided': p}


def escalation(per_seed: Mapping[str, List[float]], learned: Sequence[str]) -> Dict[str, object]:
    se = {m: float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float('nan')
          for m, v in per_seed.items() if m in learned}
    trig = [m for m, x in se.items() if np.isfinite(x) and x > SEED_SE_MAX]
    return {'rule': f'add 5 seeds to every primary learned method if any 5-seed SE > {SEED_SE_MAX} (validation)',
            'seed_standard_error': se, 'triggered_by': trig, 'add_seeds': bool(trig)}


def sha(p) -> Optional[str]:
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data-config', default=None)
    ap.add_argument('--profile', default=None)
    ap.add_argument('--cache-dir', default=None)
    ap.add_argument('--split-manifest', required=True)
    ap.add_argument('--split', choices=('val', 'test'), required=True)
    ap.add_argument('--method', action='append', default=[], help='name=RUN_DIR (repeat)')
    ap.add_argument('--primary-baselines', default=','.join(PRIMARY_BASELINES))
    ap.add_argument('--prereg', default=None, help='hash-committed pre-registration record (required for --split test)')
    ap.add_argument('--level', default=None, help='design-cell level (val only; test reads it from --prereg)')
    ap.add_argument('--n-boot', type=int, default=N_BOOT)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.split == 'test' and not a.prereg:          # checked before anything is read
        raise SystemExit('--split test needs --prereg (the hash-committed pre-registration record)')
    methods = dict(x.split('=', 1) for x in a.method)
    base = [b for b in a.primary_baselines.split(',') if b]
    if PRIMARY_METHOD not in methods or any(b not in methods for b in base):
        raise SystemExit(f'need --method for {PRIMARY_METHOD} and every primary baseline {base}')

    from forecasting.data import config as C
    from forecasting.data.builder import cache_manifest, label_policy, load_cache, split_datasets
    from forecasting.evaluation.predictions import load_predictions
    from forecasting.scripts.evaluate import with_split_groups
    from forecasting.scripts.train import code_hash
    cfg = C.load_config(a.data_config, a.profile)
    cache = a.cache_dir or C.get(cfg, 'cache.dir')
    man = json.loads(Path(a.split_manifest).read_text())
    ev = C.get(cfg, 'evaluation') or {}
    ep = ev.get('endpoint') or {}
    level = a.level
    prereg = None
    if a.split == 'test':
        if not a.prereg:
            raise SystemExit('--split test needs --prereg (the hash-committed pre-registration record)')
        prereg = json.loads(Path(a.prereg).read_text())
        checks = {'split_manifest_sha256': sha(a.split_manifest),
                  'cache_manifest_sha256': hashlib.sha256((Path(cache) / 'manifest.json').read_bytes()).hexdigest(),
                  'code_sha256': code_hash()}
        bad = {k: (prereg.get(k), v) for k, v in checks.items() if prereg.get(k) != v}
        if bad:
            raise SystemExit(f'the inputs differ from the pre-registration: {bad}')
        level = prereg['endpoint_level']
        lock = out / 'TEST_SCORED.json'
        if lock.exists():
            raise SystemExit(f'{lock} exists: the test split has already been scored in {out}')
    pol = label_policy(cfg)
    recs = load_cache(cache, list(man['assignment']))
    recs, unit_rec = with_split_groups(recs, man, ev.get('bootstrap_unit', 'split_group'))
    cm = cache_manifest(cache)
    ds = split_datasets(recs, man, 'm2', eval_population='primary',
                        benign_export_available=cm.get('benign_export_available', False), **pol)
    sds, slabels = ds[a.split]
    boundary = ep.get('boundary', EP.DEFAULT_BOUNDARY)
    k_max = int(ep.get('k_max', EP.K_MAX))
    if level is None:
        vds, vlabels = ds['val']
        _, lrec = EP.choose_level(vds, vlabels, k_max, boundary, unit='split_group')
        level = lrec['chosen']
    rows = EP.endpoint_rows(sds, slabels, EP.level_fields(level), level, k_max, boundary, unit='split_group')
    per_method: Dict[str, List[np.ndarray]] = {}
    per_seed: Dict[str, List[float]] = {}
    seeds_used: Dict[str, List[int]] = {}
    pairs = EP.within_cell_pairs(rows)
    for name, rd in methods.items():
        ss, vals, ids = [], [], []
        for k, p in _pred_paths(Path(rd), a.split):
            smap, meta = load_predictions(p)
            if meta.get('split_manifest_sha256') not in (None, sha(a.split_manifest)):
                raise SystemExit(f'{p} was made on another split manifest')
            s = EP.scores_for(rows, smap)
            ss.append(s)
            vals.append(EP.pair_auroc(s, pairs))
            ids.append(k)
        per_method[name], per_seed[name], seeds_used[name] = ss, vals, ids
    point, reps = two_level_bootstrap(per_method, rows, a.n_boot)
    res: Dict[str, object] = {
        'endpoint': EP.ENDPOINT_ID, 'split': a.split, 'level': level, 'fields': list(EP.level_fields(level)),
        'boundary': boundary, 'k_max': k_max, 'n_boot': a.n_boot, 'bootstrap_seed': BOOT_SEED,
        'bootstrap_unit': unit_rec, 'rows_digest': rows.digest(), 'coverage': EP.coverage(rows, pairs),
        'methods': {m: {'mean_over_seeds': point[m], 'ci95_two_level': _ci(reps[m]), 'per_seed': dict(zip(seeds_used[m], per_seed[m])),
                        'seed_sd': float(np.std(per_seed[m], ddof=1)) if len(per_seed[m]) > 1 else None,
                        'n_seeds': len(per_seed[m]),
                        'summary_seed0': EP.endpoint_summary(rows, per_method[m][0])}
                    for m in methods}}
    conf = {b: compare(point, reps, PRIMARY_METHOD, b) for b in base}
    hol = holm({b: c['p_two_sided'] for b, c in conf.items()})
    for b in base:
        conf[b].update(hol[b])
    res['confirmatory'] = {'family': [f'{PRIMARY_METHOD} - {b}' for b in base], 'alpha_fwer': ALPHA,
                           'correction': 'Holm', 'comparisons': conf}
    res['secondary_unadjusted'] = {b: compare(point, reps, PRIMARY_METHOD, b)
                                   for b in methods if b not in base and b != PRIMARY_METHOD}
    # PROSPECTIVELY IDENTIFIABLE LANDMARK SENSITIVITY (pre-registered, secondary, unadjusted): event-anchored
    # landmarks, standard at-risk set, no hindsight evidence exclusion -- same predictions, same bootstrap
    prow = EP.endpoint_rows(sds, slabels, EP.level_fields(level), level, k_max, EP.PROSPECTIVE['boundary'],
                            unit='split_group', anchor=EP.PROSPECTIVE['anchor'])
    pscores = {m: [EP.scores_for(prow, load_predictions(p)[0]) for _, p in _pred_paths(Path(rd), a.split)]
               for m, rd in methods.items()}
    ppoint, preps = two_level_bootstrap(pscores, prow, a.n_boot)
    res['prospective_landmark_sensitivity'] = {
        'definition': EP.PROSPECTIVE, 'coverage': EP.coverage(prow, EP.within_cell_pairs(prow)),
        'methods': {m: {'mean_over_seeds': ppoint[m], 'ci95_two_level': _ci(preps[m])} for m in methods},
        'differences': {b: compare(ppoint, preps, PRIMARY_METHOD, b) for b in methods if b != PRIMARY_METHOD}}
    if a.split == 'val':
        learned = [m for m in [PRIMARY_METHOD] + base if m not in DETERMINISTIC]
        res['seed_escalation'] = escalation(per_seed, learned)
    res['inputs'] = {'split_manifest': a.split_manifest, 'split_manifest_sha256': sha(a.split_manifest),
                     'cache_dir': cache, 'code_sha256': code_hash(), 'prereg': a.prereg,
                     'prereg_sha256': sha(a.prereg) if a.prereg else None, 'methods': methods}
    out.mkdir(parents=True, exist_ok=True)
    name = f'confirmatory_{a.split}.json'
    (out / name).write_text(json.dumps(res, indent=1, sort_keys=True, default=float))
    if a.split == 'test':
        (out / 'TEST_SCORED.json').write_text(json.dumps({'scored_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                                                          'result_sha256': sha(out / name),
                                                          'prereg_sha256': sha(a.prereg)}, indent=1))
    print(json.dumps({'confirmatory': res['confirmatory'], 'methods': {m: {k: v for k, v in r.items() if k != 'summary_seed0'}
                                                                        for m, r in res['methods'].items()}},
                     indent=1, default=float))
    return 0


if __name__ == '__main__':
    sys.exit(main())

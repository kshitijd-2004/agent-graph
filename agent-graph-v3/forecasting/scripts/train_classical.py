"""Train a classical baseline (structural / independent_cascade / telemetry_xgb / xgboost) under the
shared HPO protocol and write validation / test predictions for ``scripts/evaluate.py``.

    python -m forecasting.scripts.train_classical --method-config forecasting/configs/xgboost.yaml \
        --split-manifest M.json --out-dir DIR [--config data.yaml] [--profile P] [--set k=v ...]
        [--task m2|m3] [--population P] [--level event|handoff] [--boundary B] [--benign-policy B]
        [--content-config content.yaml] [--n-trials N] [--ablations all|name,name] [--cache-dir DIR]

Protocol (training/hpo.py): seeded random search over the config's ``hpo.space`` with
``hpo.n_trials`` trials (the same for every method), each fit on TRAIN only, selected by
execution-balanced validation AUPRC; test predictions are written once, for the selected trial.
Ablations (config ``ablations``) are overrides applied at the selected trial and refit on train.
Content-aware configurations need ``--content-config`` (a YAML with a ``content:`` block for
``features.encoders.build_content``); every content-aware method must be given the SAME block.

Login-node policy: this script trains on the full split; run it through Slurm, not on a login node.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from forecasting.core.schema import ForecastDataset  # noqa: E402
from forecasting.models import base as B  # noqa: E402
from forecasting.models import independent_cascade, structural, telemetry_xgb, xgboost_model  # noqa: E402,F401
from forecasting.models.classical_common import (load_method_config, merge_trial, run_shared_hpo,  # noqa: E402
                                                 write_json)

CLASSICAL = ('structural', 'independent_cascade', 'telemetry_xgb', 'xgboost')


def _predict(model, ds: ForecastDataset):
    cuts = ds.cutoffs_by_uid()
    return {u: model.score_execution(ds.by_uid[u], cs) for u, cs in cuts.items()}, cuts


def train_and_predict(method_config: str, train: ForecastDataset, val: ForecastDataset,
                      test: Optional[ForecastDataset], out_dir, content=None, n_trials: Optional[int] = None,
                      ablations: Sequence[str] = ()) -> Dict[str, Any]:
    """HPO + selected model + predictions (+ ablations at the selected trial).  Returns a summary."""
    from forecasting.evaluation.predictions import save_predictions
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    method, flat, abl = load_method_config(method_config)
    if method not in CLASSICAL:
        raise ValueError(f'{method} is not a classical baseline')
    cls = B.REGISTRY[method]
    t0 = time.time()
    best, log = run_shared_hpo(cls, flat, train, val, content, n_trials=n_trials)
    write_json(out / 'trials.json', log)
    best.save(out / 'model')
    meta = {'method': method, 'config': best.config, 'fit_report': getattr(best, 'fit_report', None),
            'uses_content': bool(getattr(best, 'uses_content', False)), 'hpo_seconds': time.time() - t0}
    for name, ds in (('val', val), ('test', test)):
        if ds is not None:
            sc, cuts = _predict(best, ds)
            save_predictions(out / f'{name}_pred.npz', sc, cuts, meta)
    summary = {'method': method, 'selected_trial': best.config.get('hpo_trial'), 'n_trials': len(log),
               'val_eb_auprc': [t['val_eb_auprc'] for t in log]}
    names = list(abl) if list(ablations) == ['all'] else [a for a in ablations if a]
    for a in names:
        cfg = merge_trial(best.config, abl[a])
        cfg['ablation'] = a
        m = cls(cfg, content)
        rep = m.fit(train.model_view(), val.model_view())
        d = out / 'ablations' / a
        m.save(d / 'model')
        am = dict(meta, config=cfg, fit_report=rep, ablation=a)
        for name, ds in (('val', val), ('test', test)):
            if ds is not None:
                sc, cuts = _predict(m, ds)
                save_predictions(d / f'{name}_pred.npz', sc, cuts, am)
        summary.setdefault('ablations', {})[a] = rep.get('val_eb_auprc')
    write_json(out / 'summary.json', summary)
    return summary


def main(argv=None):
    # Retired as a CLI (audit 2026-12-13, splits F4): it selects, early-stops and Platt-scales on the FULL
    # benign + perturbed validation set (not D3) and predicts the training population on test.  Every
    # method, classical included, is trained by scripts/train.py (slurm/launch.sh).
    if not os.environ.get('FORECASTING_ALLOW_LEGACY_TRAIN_CLASSICAL'):
        sys.exit('scripts/train_classical.py is retired (not the D3 protocol); use '
                 'python -m forecasting.scripts.train --config forecasting/configs/<method>.yaml ...')
    from forecasting.data import config as C
    from forecasting.data.builder import cache_manifest, label_policy, load_cache, split_datasets
    ap = argparse.ArgumentParser(description='train a classical baseline')
    ap.add_argument('--method-config', required=True)
    ap.add_argument('--split-manifest', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--config', default=None)
    ap.add_argument('--profile', default=None)
    ap.add_argument('--set', action='append', default=[], dest='overrides')
    ap.add_argument('--cache-dir', default=None)
    ap.add_argument('--task', choices=('m2', 'm3'), default='m2')
    ap.add_argument('--population', default=None)
    ap.add_argument('--eval-population', default=None)
    ap.add_argument('--level', choices=('event', 'handoff'), default=None)
    ap.add_argument('--boundary', default=None)
    ap.add_argument('--benign-policy', default=None)
    ap.add_argument('--content-config', default=None)
    ap.add_argument('--n-trials', type=int, default=None)
    ap.add_argument('--ablations', default='', help="'all' or comma-separated ablation names")
    a = ap.parse_args(argv)
    cfg = C.load_config(a.config, a.profile, a.overrides)
    cache = a.cache_dir or C.get(cfg, 'cache.dir')
    man = json.loads(Path(a.split_manifest).read_text())
    pol = label_policy(cfg, population=a.population, level=a.level, onset_boundary=a.boundary,
                       benign_policy=a.benign_policy)
    if a.task == 'm3':
        pol['population'] = 'm3'
    recs = load_cache(cache, list(man['assignment']))
    cm = cache_manifest(cache)
    ds = split_datasets(recs, man, a.task, eval_population=a.eval_population,
                        benign_export_available=cm.get('benign_export_available', False), **pol)
    content = None
    if a.content_config:
        import yaml
        from forecasting.features.encoders import build_content
        content = build_content((yaml.safe_load(Path(a.content_config).read_text()) or {}).get('content'))
    abl = ['all'] if a.ablations == 'all' else [x for x in a.ablations.split(',') if x]
    s = train_and_predict(a.method_config, ds['train'][0], ds['val'][0], ds['test'][0], a.out_dir, content,
                          a.n_trials, abl)
    print(json.dumps(s, indent=1, default=str))


if __name__ == '__main__':
    main()

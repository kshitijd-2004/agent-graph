"""Observable-LEP classifier diagnostic (approved D-b, 2026-12-14; PRIVILEGED diagnostic, never a method).

How well can the perturbation type (LEP) be read from what a forecaster observes?  A multi-class XGBoost is trained on
TRAINING perturbed executions to predict the LEP from the prefix features of `features/prefix_features.py` at each
handoff landmark k (k = 1..4; the primary endpoint's prediction times), content-free and content-aware feature sets
separately, and scored on VALIDATION executions only (the test split is never read).  Reported: accuracy, macro
one-vs-rest AUROC and the confusion matrix per landmark and feature set.  The LEP labels are privileged; the output
says how much of the LEP a model COULD infer -- the reason the primary endpoint conditions on design cells.

    python -m forecasting.scripts.observable_lep --profile final --split-manifest M.json \
        --content-config forecasting/configs/content/qwen3_cached.yaml --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

K_MAX = 4
CONTENT_FREE = ['structural', 'temporal', 'telemetry', 'roles', 'artifacts', 'dependency', 'context']


def rows_at_landmarks(ds, k_max: int = K_MAX) -> Dict[int, List[tuple]]:
    from forecasting.core.checkpoints import handoff_cutoffs, instance_end
    out: Dict[int, List[tuple]] = {k: [] for k in range(1, k_max + 1)}
    for u, ex in sorted(ds.by_uid.items()):
        m = ds.meta[u]
        if m.condition != 'perturbed' or not m.lep:
            continue
        end = instance_end(ex.events, 'final_issue')
        for k, c in enumerate(handoff_cutoffs(ex.events)[:k_max], 1):
            if c >= end:
                break
            out[k].append((u, int(c), m.lep))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--profile', required=True)
    ap.add_argument('--data-config', default=None)
    ap.add_argument('--cache-dir', default=None)
    ap.add_argument('--split-manifest', required=True)
    ap.add_argument('--content-config', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-jobs', type=int, default=4)
    a = ap.parse_args(argv)
    import xgboost as xgb
    import yaml
    from forecasting.data import config as C
    from forecasting.data.builder import load_cache
    from forecasting.evaluation.metrics import auroc
    from forecasting.features.prefix_features import PrefixFeatureExtractor
    cfg = C.load_config(a.data_config, a.profile)
    cache = a.cache_dir or C.get(cfg, 'cache.dir')
    man = json.loads(Path(a.split_manifest).read_text())
    keep = {u for u, s in man['assignment'].items() if s in ('train', 'val')}           # never the test split
    recs = load_cache(cache, keep)
    from forecasting.core.schema import ForecastDataset
    by = {'train': [], 'val': []}
    for r in recs:
        by[man['assignment'][r.ex.uid]].append(r)
    ds = {s: ForecastDataset([r.ex for r in rs], [], {r.ex.uid: r.meta for r in rs}) for s, rs in by.items()}
    content = None
    if a.content_config:
        from forecasting.features.encoders import build_content
        content = build_content((yaml.safe_load(Path(a.content_config).read_text()) or {}).get('content'))
    rows = {s: rows_at_landmarks(d) for s, d in ds.items()}
    leps = sorted({r[2] for k in rows['train'] for r in rows['train'][k]})
    res: Dict = {'role': 'PRIVILEGED DIAGNOSTIC: perturbation identity readable from observables; never a method',
                 'split_scored': 'val', 'leps': leps, 'by_feature_set': {}}
    sets = {'content_free': CONTENT_FREE}
    if content is not None:
        sets['content_aware'] = CONTENT_FREE + ['content']
    for name, groups in sets.items():
        tr_ex = ds['train'].executions
        cut_of: Dict[str, List[int]] = {}
        for k_rows in rows['train'].values():
            for u, c, _ in k_rows:
                cut_of.setdefault(u, []).append(c)
        ext = PrefixFeatureExtractor.from_config({'groups': groups, 'pca_dim': 8}).fit(
            tr_ex, {u: sorted(cut_of.get(u, [0])) for u in ds['train'].by_uid}, content if 'content' in groups else None)
        out_k = {}
        feats: Dict[str, Dict[tuple, np.ndarray]] = {}
        for split in ('train', 'val'):
            per_uid: Dict[str, List[tuple]] = {}
            for k_, rs in rows[split].items():
                for u, c, lep in rs:
                    per_uid.setdefault(u, []).append((k_, c))
            f: Dict[tuple, np.ndarray] = {}
            for u, kc in per_uid.items():                # one pass over each execution's prefix
                X = ext.transform(ds[split].by_uid[u], [c for _, c in kc], content if 'content' in groups else None)
                for (k_, _), x in zip(kc, X):
                    f[(u, k_)] = x
            feats[split] = f
        for k in range(1, K_MAX + 1):
            def mat(split):
                X = [feats[split][(u, k)] for u, c, lep in rows[split][k]]
                y = [leps.index(lep) for u, c, lep in rows[split][k]]
                return np.asarray(X, np.float32), np.asarray(y)
            Xtr, ytr = mat('train')
            Xva, yva = mat('val')
            if len(set(ytr.tolist())) < 2 or not len(yva):
                out_k[k] = {'available': False}
                continue
            b = xgb.train({'objective': 'multi:softprob', 'num_class': len(leps), 'max_depth': 6, 'eta': 0.1,
                           'nthread': a.n_jobs, 'seed': 0, 'verbosity': 0}, xgb.DMatrix(Xtr, label=ytr, missing=np.nan),
                          num_boost_round=200)
            P = b.predict(xgb.DMatrix(Xva, missing=np.nan))
            acc = float((P.argmax(1) == yva).mean())
            aucs = [auroc((yva == j).astype(float), P[:, j]) for j in range(len(leps)) if 0 < (yva == j).sum() < len(yva)]
            conf = np.zeros((len(leps), len(leps)), int)
            for t, p in zip(yva, P.argmax(1)):
                conf[t, p] += 1
            out_k[k] = {'n_train': int(len(ytr)), 'n_val': int(len(yva)), 'accuracy': acc,
                        'chance_accuracy': float(np.bincount(yva).max() / len(yva)),
                        'macro_ovr_auroc': float(np.mean(aucs)) if aucs else None, 'confusion_val': conf.tolist()}
        res['by_feature_set'][name] = out_k
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'observable_lep.json').write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps({n: {k: {x: v.get(x) for x in ('accuracy', 'chance_accuracy', 'macro_ovr_auroc')}
                          for k, v in d.items()} for n, d in res['by_feature_set'].items()}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())

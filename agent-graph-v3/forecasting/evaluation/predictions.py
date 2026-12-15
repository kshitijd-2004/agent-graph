"""Prediction files exchanged between trainers and the evaluation CLI.

Format: ``.npz`` with three aligned arrays -- ``uid`` (str), ``cutoff`` (int64), ``score`` (float64)
-- one entry per prediction instance, plus an optional ``meta`` JSON string (method name, config
hash, fit report).  Scores are probabilities of a future alarm (M2) or degradation (M3) given the
prefix ending at ``cutoff``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import numpy as np


def save_predictions(path, scores: Mapping, cutoffs: Optional[Mapping[str, list]] = None,
                     meta: Optional[Mapping] = None) -> None:
    """``scores``: uid -> array aligned with ``cutoffs[uid]`` (ascending), or (uid, cutoff) -> score."""
    uids, cuts, vals = [], [], []
    for k, v in scores.items():
        if isinstance(k, tuple):
            uids.append(k[0])
            cuts.append(int(k[1]))
            vals.append(float(v))
        else:
            cs = cutoffs[k]
            v = np.asarray(v, np.float64)
            if len(v) != len(cs):
                raise ValueError(f'{k}: {len(v)} scores for {len(cs)} cutoffs')
            uids += [k] * len(cs)
            cuts += [int(c) for c in cs]
            vals += v.tolist()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, uid=np.asarray(uids, dtype=str), cutoff=np.asarray(cuts, np.int64),
                        score=np.asarray(vals, np.float64), meta=np.asarray(json.dumps(dict(meta or {}), sort_keys=True)))


def load_predictions(path) -> Tuple[Dict[Tuple[str, int], float], dict]:
    z = np.load(path, allow_pickle=False)
    out = {(str(u), int(c)): float(s) for u, c, s in zip(z['uid'], z['cutoff'], z['score'])}
    meta = json.loads(str(z['meta'])) if 'meta' in z.files else {}
    if len(out) != len(z['uid']):
        raise ValueError(f'{path}: duplicate (uid, cutoff) predictions')
    return out, meta


def restrict_to_predictions(ds, preds_list, required_populations=()) -> Tuple[object, dict]:
    """Restrict ``ds`` to executions predicted at EVERY cutoff by every mapping in ``preds_list``
    ((uid, cutoff) -> score).  An execution predicted at only some of its cutoffs is an error; so is a
    missing execution whose instances belong to ``required_populations`` (the scopes' complete-evidence
    populations must be fully scored).  Returns (dataset, coverage record)."""
    from collections import Counter
    from ..core.schema import ForecastDataset
    cut = ds.cutoffs_by_uid()
    pop = {}
    for i in ds.instances:
        pop.setdefault(i.uid, i.population)
    missing = set()
    for preds in preds_list:
        have: Dict[str, set] = {}
        for (u, c) in preds:
            have.setdefault(u, set()).add(c)
        for u, cs in cut.items():
            if u not in have:
                missing.add(u)
            elif not set(cs) <= have[u]:
                raise ValueError(f'{u}: predictions for only some of its {len(cs)} cutoffs')
    # required_populations=None: every execution is required (M3; audit 2026-12-13, fairness F10)
    bad = sorted(u for u in missing if required_populations is None or pop[u] in set(required_populations))
    if bad:
        raise ValueError(f'{len(bad)} executions of required populations have no predictions, e.g. {bad[:3]}; '
                         'write test predictions on the evaluation population (scripts/train.py --eval-population)')
    rec = {'n_executions_evaluated': len(cut) - len(missing), 'n_executions_without_predictions': len(missing),
           'without_predictions_by_population': dict(sorted(Counter(pop[u] for u in missing).items()))}
    if not missing:
        return ds, rec
    keep = [i for i in ds.instances if i.uid not in missing]
    return ForecastDataset([e for e in ds.executions if e.uid not in missing], keep,
                           {u: m for u, m in ds.meta.items() if u not in missing}, ds.name), rec

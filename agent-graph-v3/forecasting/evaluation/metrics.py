"""Instance-level metrics with optional instance weights (see docs/EVALUATION.md).

Every function accepts weights ``w`` (default 1).  Two weightings are reported throughout:
  prefix-level        w = 1 per instance (each prefix counts once)
  execution-balanced  w = 1 / #instances of the execution (each execution counts once)
Bootstrap replicates multiply either weighting by cluster multiplicities.

Conventions (tested against scikit-learn and hand-computed examples)
  auroc        trapezoidal ROC area = P(s+ > s-) + 0.5 P(s+ = s-)  (sklearn roc_auc_score)
  auprc        step-wise average precision, ties grouped (sklearn average_precision_score),
               reported with the class prevalence it must be read against
  thresholded  an alert is ``s >= threshold``; precision, recall, F1, alert rate (all instances),
               false-alert rate (negative instances)
  ece          fixed equal-width bins on [0, 1] (default 10); bin of s = min(floor(s * n), n - 1);
               ECE = sum_b W_b / W * |mean_w(y | b) - mean_w(s | b)|
  brier        weighted mean of (s - y)^2
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..training.hpo import weighted_average_precision

NAN = float('nan')


def _arr(y, s, w=None):
    y = np.asarray(y, np.float64).ravel()
    s = np.asarray(s, np.float64).ravel()
    w = np.ones_like(y) if w is None else np.asarray(w, np.float64).ravel()
    if not (len(y) == len(s) == len(w)):
        raise ValueError(f'length mismatch y={len(y)} s={len(s)} w={len(w)}')
    if len(y) and not np.isin(y, (0.0, 1.0)).all():
        raise ValueError('labels must be 0/1')
    if np.isnan(s).any():
        raise ValueError('NaN scores')
    return y, s, w


def prevalence(y, w=None) -> float:
    y, _, w = _arr(y, np.zeros(len(np.ravel(y))), w)
    tot = w.sum()
    return float((w * y).sum() / tot) if tot > 0 else NAN


def auroc(y, s, w=None) -> float:
    y, s, w = _arr(y, s, w)
    P = float((w * y).sum())
    N = float((w * (1 - y)).sum())
    if P <= 0 or N <= 0:
        return NAN
    order = np.argsort(-s, kind='mergesort')
    s, y, w = s[order], y[order], w[order]
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]       # end of each tie group
    cp = np.cumsum(w * y)[last]
    cn = np.cumsum(w * (1 - y))[last]
    pos_g = cp - np.r_[0.0, cp[:-1]]
    neg_g = cn - np.r_[0.0, cn[:-1]]
    tp_before = np.r_[0.0, cp[:-1]]
    return float(np.sum(neg_g * (tp_before + 0.5 * pos_g)) / (P * N))


def auprc(y, s, w=None) -> float:
    y, s, w = _arr(y, s, w)
    return weighted_average_precision(y, s, w)


def threshold_metrics(y, s, threshold: float, w=None) -> Dict[str, float]:
    y, s, w = _arr(y, s, w)
    pred = s >= threshold
    tp = float((w * y * pred).sum())
    fp = float((w * (1 - y) * pred).sum())
    P = float((w * y).sum())
    N = float((w * (1 - y)).sum())
    fn = P - tp
    prec = tp / (tp + fp) if tp + fp > 0 else NAN
    rec = tp / P if P > 0 else NAN
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else NAN
    tot = P + N
    return {'threshold': float(threshold), 'precision': prec, 'recall': rec, 'f1': f1,
            'alert_rate': float((w * pred).sum() / tot) if tot > 0 else NAN,
            'false_alert_rate': fp / N if N > 0 else NAN}


def alert_recall_curve(y, s, w=None, max_points: Optional[int] = 200) -> Dict[str, List[float]]:
    """Alert rate (over all instances), false-alert rate (over negatives), recall and precision at
    every distinct threshold (descending), optionally thinned to ``max_points`` (always keeping the
    end points)."""
    y, s, w = _arr(y, s, w)
    order = np.argsort(-s, kind='mergesort')
    s, y, w = s[order], y[order], w[order]
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1] if len(s) else np.array([], int)
    tp = np.cumsum(w * y)[last]
    fp = np.cumsum(w * (1 - y))[last]
    P, N = (float(tp[-1]), float(fp[-1])) if len(last) else (0.0, 0.0)     # cumulative ends: recall ends at 1 exactly
    tot = P + N
    thr = s[last]
    idx = np.arange(len(last))
    if max_points and len(idx) > max_points:
        idx = np.unique(np.r_[np.linspace(0, len(idx) - 1, max_points).round().astype(int)])
    with np.errstate(invalid='ignore', divide='ignore'):
        return {'threshold': thr[idx].tolist(),
                'alert_rate': ((tp + fp) / tot)[idx].tolist() if tot > 0 else [],
                'false_alert_rate': (fp / N)[idx].tolist() if N > 0 else [NAN] * len(idx),
                'recall': (tp / P)[idx].tolist() if P > 0 else [NAN] * len(idx),
                'precision': (tp / np.maximum(tp + fp, 1e-300))[idx].tolist()}


def recall_at_alert_rate(y, s, rates: Sequence[float], w=None, on: str = 'all') -> Dict[str, float]:
    """Highest recall achievable while the alert rate (``on='all'``) or false-alert rate
    (``on='negatives'``) stays <= each budget."""
    c = alert_recall_curve(y, s, w, max_points=None)
    key = 'alert_rate' if on == 'all' else 'false_alert_rate'
    out = {}
    for r in rates:
        ok = [rc for a, rc in zip(c[key], c['recall']) if a <= r + 1e-12]
        out[f'{r:g}'] = max(ok) if ok else 0.0
    return out


def ece(y, s, w=None, n_bins: int = 10) -> float:
    y, s, w = _arr(y, s, w)
    W = w.sum()
    if W <= 0:
        return NAN
    if (s < 0).any() or (s > 1).any():
        raise ValueError('ECE needs scores in [0, 1]')
    b = np.minimum((s * n_bins).astype(int), n_bins - 1)
    tot = 0.0
    for k in range(n_bins):
        m = b == k
        wk = w[m].sum()
        if wk > 0:
            tot += wk / W * abs(float((w[m] * y[m]).sum() / wk) - float((w[m] * s[m]).sum() / wk))
    return float(tot)


def brier(y, s, w=None) -> float:
    y, s, w = _arr(y, s, w)
    W = w.sum()
    return float((w * (s - y) ** 2).sum() / W) if W > 0 else NAN


class Ranker:
    """Scores sorted once; AUROC / AUPRC for any weight vector in O(n) (bootstrap replicates).
    Results equal :func:`auroc` / :func:`auprc` for the same weights (tested)."""

    def __init__(self, y, s):
        y, s, _ = _arr(y, s)
        self.order = np.argsort(-s, kind='mergesort')
        ss = s[self.order]
        self.y = y[self.order]
        self.last = np.r_[np.where(np.diff(ss) != 0)[0], len(ss) - 1] if len(ss) else np.array([], int)

    def _groups(self, w):
        w = np.asarray(w, np.float64)[self.order]
        cp = np.cumsum(w * self.y)[self.last]
        cn = np.cumsum(w * (1 - self.y))[self.last]
        return cp, cn

    def auroc(self, w) -> float:
        cp, cn = self._groups(w)
        if not len(cp):
            return NAN
        P, N = cp[-1], cn[-1]
        if P <= 0 or N <= 0:
            return NAN
        pos_g = cp - np.r_[0.0, cp[:-1]]
        neg_g = cn - np.r_[0.0, cn[:-1]]
        return float(np.sum(neg_g * (np.r_[0.0, cp[:-1]] + 0.5 * pos_g)) / (P * N))

    def auprc(self, w) -> float:
        cp, cn = self._groups(w)
        if not len(cp) or cp[-1] <= 0:
            return NAN
        prec = cp / np.maximum(cp + cn, 1e-300)
        rec = cp / cp[-1]
        return float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))


def ranking_metrics(y, s, w=None) -> Dict[str, float]:
    return {'auroc': auroc(y, s, w), 'auprc': auprc(y, s, w), 'prevalence': prevalence(y, w)}


#: default horizon bins over events_to_onset (inclusive lower, exclusive upper)
HORIZON_BINS = ((1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, math.inf))


def by_horizon(y, s, horizon, w=None, bins=HORIZON_BINS, threshold: Optional[float] = None) -> List[dict]:
    """Positives binned by lead (``horizon`` = events_to_onset; NaN for negatives) against ALL
    negatives: AUROC, AUPRC (+ prevalence) and recall at ``threshold`` per bin."""
    y, s, w = _arr(y, s, w)
    h = np.asarray(horizon, np.float64)
    neg = y == 0
    out = []
    for lo, hi in bins:
        pos = (y == 1) & (h >= lo) & (h < hi)
        m = pos | neg
        row = {'bin': [lo, None if math.isinf(hi) else hi], 'n_pos': int(pos.sum()),
               'w_pos': float(w[pos].sum())}
        if pos.any():
            row.update(ranking_metrics(y[m], s[m], w[m]))
            if threshold is not None:
                row['recall_at_threshold'] = float((w[pos] * (s[pos] >= threshold)).sum() / w[pos].sum())
        out.append(row)
    return out


def simulated_chance_auprc(n_pos: int, n_neg: int, n_sim: int = 1000, seed: int = 20270301) -> float:
    """Expected AUPRC of a random (continuous, tie-free) score with ``n_pos`` positives and ``n_neg`` negatives,
    by simulation (approved D-m, 2026-12-14): in small cells it exceeds the prevalence (about 0.542 vs 0.500 at
    20 / 20), so the prevalence is an optimistic chance level there.  Deterministic (fixed simulation seed)."""
    n_pos, n_neg = int(n_pos), int(n_neg)
    if n_pos <= 0:
        return float('nan')
    rng = np.random.default_rng(seed + 7919 * n_pos + n_neg)
    y = np.r_[np.ones(n_pos), np.zeros(n_neg)]
    vals = np.empty(n_sim)
    for k in range(n_sim):
        order = rng.permutation(len(y))
        yy = y[order]
        tp = np.cumsum(yy)
        prec = tp / np.arange(1, len(yy) + 1)
        vals[k] = float((prec * yy).sum() / n_pos)
    return float(vals.mean())

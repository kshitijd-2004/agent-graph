"""Execution-level early warning and lead time.

For a decision threshold th (chosen on validation), an execution x with eligible instances T(x):
  alerted(x)        exists t in T(x) with score_t >= th      (repeated alerts count ONCE)
  first alert t*(x) min {t in T(x) : score_t >= th}
For alarmed executions T(x) contains only prefixes strictly before the onset boundary, so
  early-warning recall   = #alarmed executions alerted / #alarmed executions
  false-alert rate       = #negative executions alerted / #negative executions
  lead time at t*        events b - t*, handoff checkpoints #{u : t* < c(u) <= c(ell)}, seconds
                         t_rel(b) - t_rel(t*)  (the instance's lead-time fields at t*)
  execution AUROC        AUROC of max_t score_t against the execution label (threshold-free)
Execution weights ``ex_w`` (default 1) carry bootstrap multiplicities.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .metrics import auroc, auprc
from .table import InstanceTable

NAN = float('nan')


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    m = (w > 0) & ~np.isnan(x)
    if not m.any():
        return NAN
    x, w = x[m], w[m]
    o = np.argsort(x, kind='mergesort')
    x, w = x[o], w[o]
    c = np.cumsum(w) / w.sum()
    return float(x[min(np.searchsorted(c, q - 1e-12), len(x) - 1)])


def per_execution(tab: InstanceTable, threshold: float) -> Dict[str, np.ndarray]:
    m = tab.n_exec
    y_ex = np.full(m, -1.0)
    np.maximum.at(y_ex, tab.inst_ex, tab.y)
    y_min = np.full(m, 2.0)
    np.minimum.at(y_min, tab.inst_ex, tab.y)
    if (y_ex != y_min).any():
        raise ValueError('an execution has instances with different labels')
    alert = tab.score >= threshold
    first = np.full(m, np.iinfo(np.int64).max)
    np.minimum.at(first, tab.inst_ex[alert], tab.cutoff[alert])
    alerted = first < np.iinfo(np.int64).max
    at_first = alert & (tab.cutoff == first[tab.inst_ex])
    lead_e = np.full(m, NAN)
    lead_c = np.full(m, NAN)
    lead_s = np.full(m, NAN)
    lead_e[tab.inst_ex[at_first]] = tab.events_to_onset[at_first]
    lead_c[tab.inst_ex[at_first]] = tab.checkpoints_to_onset[at_first]
    lead_s[tab.inst_ex[at_first]] = tab.seconds_to_onset[at_first]
    smax = np.full(m, -np.inf)
    np.maximum.at(smax, tab.inst_ex, tab.score)
    return {'y': y_ex, 'alerted': alerted, 'first_alert': np.where(alerted, first, -1), 'max_score': smax,
            'lead_events': lead_e, 'lead_checkpoints': lead_c, 'lead_seconds': lead_s}


def execution_level(tab: InstanceTable, threshold: float, ex_w: Optional[np.ndarray] = None,
                    pe: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, float]:
    pe = pe or per_execution(tab, threshold)
    w = np.ones(tab.n_exec) if ex_w is None else np.asarray(ex_w, np.float64)
    y, a = pe['y'], pe['alerted']
    P, N = float((w * y).sum()), float((w * (1 - y)).sum())
    out = {'n_alarmed_executions': float((w * y).sum()), 'n_negative_executions': N,
           'early_warning_recall': float((w * y * a).sum() / P) if P > 0 else NAN,
           'false_alert_rate': float((w * (1 - y) * a).sum() / N) if N > 0 else NAN,
           'exec_auroc_max_score': auroc(y, np.clip(pe['max_score'], -1e300, 1e300), w) if P > 0 and N > 0 else NAN,
           'exec_auprc_max_score': auprc(y, np.clip(pe['max_score'], -1e300, 1e300), w) if P > 0 else NAN}
    warned = (y == 1) & a
    ww = w * warned
    for k, v in (('events', pe['lead_events']), ('checkpoints', pe['lead_checkpoints']), ('seconds', pe['lead_seconds'])):
        if ww.sum() > 0:
            vv = np.nan_to_num(v)
            out[f'lead_{k}_mean'] = float((ww * vv).sum() / ww.sum())
            out[f'lead_{k}_median'] = weighted_quantile(v, ww, 0.5)
            out[f'lead_{k}_p25'] = weighted_quantile(v, ww, 0.25)
            out[f'lead_{k}_p75'] = weighted_quantile(v, ww, 0.75)
        else:
            out[f'lead_{k}_mean'] = out[f'lead_{k}_median'] = out[f'lead_{k}_p25'] = out[f'lead_{k}_p75'] = NAN
    return out

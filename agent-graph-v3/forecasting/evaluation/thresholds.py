"""Vectorized decision-threshold selection with the SAME semantics as ``training/hpo.py::choose_threshold``.

``hpo.choose_threshold`` evaluates every distinct score with a full pass over the data (O(n_unique * n));
on event-level validation sets with continuous scores that is quadratic.  This O(n log n) version uses
cumulative sums over the sorted scores and the same rules, tie-breaking and execution-balanced weights;
``tests/test_metrics.py`` checks equality with ``hpo.choose_threshold`` on random, tied and degenerate inputs.

rule 'max_f1'      smallest threshold attaining the maximal execution-balanced F1
rule 'alert_rate'  smallest threshold of the top run of thresholds whose execution-balanced alert rate on
                   validation NEGATIVES is <= target (max score + 1e-12 when even the top one exceeds it)
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..training.hpo import execution_balanced_weights


def choose_threshold_fast(y: Sequence[int], scores: Sequence[float], uids: Sequence[str], rule: str = 'max_f1',
                          target_alert_rate: Optional[float] = None) -> float:
    y = np.asarray(y, np.float64)
    s = np.asarray(scores, np.float64)
    w = execution_balanced_weights(uids)
    cand = np.unique(s)                                   # ascending
    order = np.argsort(s, kind='mergesort')
    ss = s[order]
    first = np.searchsorted(ss, cand, 'left')             # instances with s >= c are order[first:]
    cy = np.r_[0.0, np.cumsum((w * y)[order])]
    cn = np.r_[0.0, np.cumsum((w * (1 - y))[order])]
    tp = cy[-1] - cy[first]
    fp = cn[-1] - cn[first]
    if rule == 'alert_rate':
        assert target_alert_rate is not None
        rate = fp / max(cn[-1], 1e-300)
        bad = np.nonzero(rate[::-1] > target_alert_rate)[0]
        k = bad[0] if len(bad) else len(cand)
        return float(cand.max()) + 1e-12 if k == 0 else float(cand[::-1][k - 1])
    pos = cy[-1]
    f = 2 * tp / np.maximum(2 * tp + fp + (pos - tp), 1e-300)
    return float(cand[int(np.argmax(f))])

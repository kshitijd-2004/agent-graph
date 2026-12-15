"""PRIMARY ENDPOINT (approved N1, 2026-12-14; specified in docs/PREREGISTRATION.md section 3).

    Pair-weighted AUROC within (design cell x handoff landmark), k <= 4, primary scope, M2, evidence-free.

Rows.  One row per (execution, handoff landmark k) of the PRIMARY SCOPE (perturbed executions; alarms vs
complete-evidence negatives; benign executions never enter -- they belong to the operational scope):
``c_k(x)`` = the k-th handoff-checkpoint cutoff of ``x`` (stream order), k = 1..K (K = 4).  The row exists iff
``c_k(x) < E(x)`` (instance end) and, for an alarm, ``c_k(x) < min(issue(l), t2)`` -- the ``evidence_free``
boundary (labels/evidence.py): the prefix contains neither any act of the alarmed checkpoint nor any version of the
files the instrument scores at it (nor the alarmed role's own earlier draft of them).  Row score = the method's
event-level score at cutoff ``c_k(x)`` (handoff cutoffs are event-level instances: no separate model).

Cells.  ``design cell`` = the values of :data:`LEVELS` [level] fields of ``EvalMeta`` (perturbation identity,
propagation mode, task family, topology, collection campaign, CW wiring at the full level), crossed with k.

Statistic.  ``AUROC = sum_c sum_{a in A_c, b in B_c} w_a w_b [s_a > s_b + 1/2 (s_a = s_b)] / sum_c P_c N_c`` over every
cell with at least one alarmed and one negative row (pairs pooled; a cell with one class contributes no pair).  It is
the probability that an alarmed execution outranks a negative execution of the same design cell at the same
landmark.  Row weights are 1 (bootstrap: the multiplicity of the row's resampling unit).  Every quantity a method
could exploit without execution-specific information -- perturbation type, task family, topology, propagation mode,
campaign, wiring and the number of handoffs so far -- is constant within a cell, so its contribution is exactly
1/2 (tested).  Residual event-position differences within a landmark, telemetry and timing are answered by the paired
comparisons with the enhanced position control and the telemetry diagnostics on the same rows.

Sparse cells.  A deterministic ladder of cell definitions (:data:`LEVELS`), chosen ONCE from validation label counts
before any training (:func:`choose_level`, thresholds :data:`SUPPORT`), never from scores; the level chosen on the
primary validation split is pre-registered and used unchanged on test.

Sensitivities (reported, never selected on): equal weight across LEPs (mean of the per-LEP pooled statistic), per
landmark k, the ``checkpoint_issue`` boundary (evidence rows kept), coverage.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.checkpoints import handoff_cutoffs, instance_end

ENDPOINT_ID = 'design_cell_x_handoff_landmark_auroc_v1'
K_MAX = 4
#: design-cell ladder (first level meeting SUPPORT on the validation split is used)
LEVELS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ('L0', ('lep', 'propagation_mode', 'task_family', 'topology', 'campaign', 'wiring')),
    ('L1', ('lep', 'propagation_mode', 'task_family', 'topology')),
    ('L2', ('lep', 'task_family', 'topology')),
    ('L3', ('lep',)),
)
#: minimum support of a level on the validation split (pre-registered)
SUPPORT = {'min_pairs': 5000, 'min_alarmed_covered': 200, 'min_alarmed_covered_share': 0.90}
PRIMARY_POPULATIONS = ('alarm', 'neg_complete')
DEFAULT_BOUNDARY = 'evidence_free'
#: landmark anchor: 'cutoff' = c_k, the handoff extended over its contiguous routing transitions (primary; whether t
#: is that cutoff is known only once event t+1 arrives); 'event' = the k-th agent_handoff event itself (identifiable
#: when it is observed, no lookahead)
ANCHORS = ('cutoff', 'event')
#: PROSPECTIVELY IDENTIFIABLE LANDMARK SENSITIVITY (approved 2026-12-14): rows a deployed monitor could identify at
#: prediction time, by ONE rule for alarmed and negative executions -- the k-th handoff event, at risk iff the alarming
#: checkpoint has not been issued yet (standard landmark at-risk set) -- with NO hindsight exclusion (the primary's
#: evidence-free rule needs the future alarm's evidence surface).  It keeps rows whose prefix already shows the scored
#: evidence, so it measures deployment-time ranking including recognition of observable divergence.
PROSPECTIVE = {'anchor': 'event', 'boundary': 'checkpoint_issue'}


@dataclass
class EndpointRows:
    uid: np.ndarray          # object [n]
    cutoff: np.ndarray       # int64  [n]
    k: np.ndarray            # int64  [n]
    y: np.ndarray            # float64 [n]
    cell: np.ndarray         # object [n]  design cell | k
    lep: np.ndarray          # object [n]
    group: np.ndarray        # object [n]  resampling unit (split group)
    level: str = ''
    fields: Tuple[str, ...] = ()
    boundary: str = DEFAULT_BOUNDARY
    census: Dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.uid)

    def keys(self) -> List[Tuple[str, int]]:
        return list(zip(self.uid.tolist(), self.cutoff.tolist()))

    def cutoffs_by_uid(self) -> Dict[str, List[int]]:
        out: Dict[str, List[int]] = {}
        for u, c in zip(self.uid.tolist(), self.cutoff.tolist()):
            out.setdefault(u, []).append(int(c))
        return {u: sorted(set(cs)) for u, cs in sorted(out.items())}

    def digest(self) -> str:
        h = hashlib.sha256()
        for t in zip(self.uid.tolist(), self.cutoff.tolist(), self.y.tolist(), self.cell.tolist()):
            h.update(repr(t).encode())
        return h.hexdigest()


def _cell_value(meta, f: str) -> str:
    v = getattr(meta, f, None)
    return 'NA' if v is None else str(v)


def landmark_positions(events, anchor: str = 'cutoff') -> List[int]:
    """Positions of the handoff landmarks k = 1, 2, ... in stream order under ``anchor`` (:data:`ANCHORS`)."""
    if anchor == 'cutoff':
        return list(handoff_cutoffs(events))
    if anchor == 'event':
        from ..core.checkpoints import checkpoints
        return [c.pos for c in checkpoints(events) if not c.is_final]
    raise ValueError(f'unknown landmark anchor {anchor!r}; expected one of {ANCHORS}')


def endpoint_rows(ds, labels: Mapping[str, object], fields: Sequence[str], level: str = '', k_max: int = K_MAX,
                  boundary: str = DEFAULT_BOUNDARY, unit: str = 'split_group', anchor: str = 'cutoff') -> EndpointRows:
    """Rows of the primary endpoint for one labelled split (``ds`` with EvalMeta, ``labels`` uid -> M2Label).
    ``anchor`` / ``boundary`` = ('event', 'checkpoint_issue') gives the prospectively identifiable sensitivity."""
    U, C, K, Y, CELL, LEP, G = [], [], [], [], [], [], []
    census: Dict[str, int] = {'executions_in_scope': 0, 'alarmed_in_scope': 0, 'alarmed_with_rows': 0,
                              'negative_in_scope': 0, 'negative_with_rows': 0, 'rows': 0,
                              'alarm_rows_removed_by_evidence': 0}
    meta = ds.meta
    for uid in sorted(ds.by_uid):
        m = meta.get(uid)
        lab = labels.get(uid)
        if m is None or lab is None or m.condition != 'perturbed' or getattr(lab, 'population', None) not in PRIMARY_POPULATIONS:
            continue
        ev = ds.by_uid[uid].events
        end = instance_end(ev, 'final_issue')
        alarm = lab.status == 'alarm'
        census['executions_in_scope'] += 1
        census['alarmed_in_scope' if alarm else 'negative_in_scope'] += 1
        bound = end
        default_bound = end
        if alarm:
            bound = min(end, lab.onset.boundary(boundary))
            default_bound = min(end, lab.onset.boundary('checkpoint_issue'))
        cell = '|'.join(_cell_value(m, f) for f in fields)
        g = getattr(m, unit, None) if unit != 'execution' else uid
        g = uid if g is None else str(g)
        n_rows = 0
        for k, c in enumerate(landmark_positions(ev, anchor)[:k_max], 1):
            if c >= default_bound:
                break
            if c >= bound:
                census['alarm_rows_removed_by_evidence'] += 1
                continue
            U.append(uid), C.append(int(c)), K.append(k), Y.append(1.0 if alarm else 0.0)
            CELL.append(f'{cell}|k{k}'), LEP.append(_cell_value(m, 'lep')), G.append(g)
            n_rows += 1
        if n_rows:
            census['alarmed_with_rows' if alarm else 'negative_with_rows'] += 1
        census['rows'] += n_rows
    census['anchor'] = anchor
    return EndpointRows(np.asarray(U, dtype=object), np.asarray(C, np.int64), np.asarray(K, np.int64),
                        np.asarray(Y, np.float64), np.asarray(CELL, dtype=object), np.asarray(LEP, dtype=object),
                        np.asarray(G, dtype=object), level, tuple(fields), boundary, census)


# ------------------------------------------------------------------------------------------ pairs and AUROC
@dataclass
class Pairs:
    ia: np.ndarray           # alarm row index
    ib: np.ndarray           # negative row index
    cell_of_pair: np.ndarray  # int cell index
    cells: List[str]


def within_cell_pairs(rows: EndpointRows, mask: Optional[np.ndarray] = None) -> Pairs:
    idx = np.arange(len(rows)) if mask is None else np.flatnonzero(mask)
    by: Dict[str, Tuple[List[int], List[int]]] = {}
    for i in idx:
        a, b = by.setdefault(rows.cell[i], ([], []))
        (a if rows.y[i] == 1 else b).append(int(i))
    IA, IB, CP, cells = [], [], [], []
    for c in sorted(by):
        a, b = by[c]
        if not a or not b:
            continue
        ci = len(cells)
        cells.append(c)
        IA.append(np.repeat(np.asarray(a, np.int64), len(b)))
        IB.append(np.tile(np.asarray(b, np.int64), len(a)))
        CP.append(np.full(len(a) * len(b), ci, np.int64))
    cat = lambda L: np.concatenate(L) if L else np.zeros(0, np.int64)  # noqa: E731
    return Pairs(cat(IA), cat(IB), cat(CP), cells)


def pair_auroc(scores: np.ndarray, pairs: Pairs, w: Optional[np.ndarray] = None) -> float:
    """Pair-weighted within-cell AUROC of row scores (``w``: row weights, e.g. bootstrap multiplicities)."""
    if len(pairs.ia) == 0:
        return float('nan')
    sa, sb = scores[pairs.ia], scores[pairs.ib]
    h = (sa > sb) + 0.5 * (sa == sb)
    if w is None:
        return float(h.mean())
    ww = w[pairs.ia] * w[pairs.ib]
    den = ww.sum()
    return float((ww * h).sum() / den) if den > 0 else float('nan')


def scores_for(rows: EndpointRows, score_map: Mapping[Tuple[str, int], float]) -> np.ndarray:
    missing = [k for k in rows.keys() if k not in score_map]
    if missing:
        raise KeyError(f'{len(missing)} endpoint rows have no score, e.g. {missing[:3]}')
    return np.asarray([float(score_map[k]) for k in rows.keys()], np.float64)


def coverage(rows: EndpointRows, pairs: Pairs, n_min: int = 20) -> Dict[str, object]:
    in_pair = np.zeros(len(rows), bool)
    in_pair[pairs.ia] = True
    in_pair[pairs.ib] = True
    al_rows = rows.y == 1
    al_ex = set(rows.uid[al_rows].tolist())
    al_cov = set(rows.uid[al_rows & in_pair].tolist())
    ng_ex = set(rows.uid[~al_rows].tolist())
    ng_cov = set(rows.uid[(~al_rows) & in_pair].tolist())
    cells = sorted(set(rows.cell.tolist()))
    cnt = {c: [0, 0] for c in cells}
    for c, y in zip(rows.cell.tolist(), rows.y.tolist()):
        cnt[c][int(y)] += 1
    return {'n_rows': int(len(rows)), 'n_cells': len(cells), 'n_cells_both_classes': len(pairs.cells),
            'n_cells_min_support': sum(1 for a in cnt.values() if a[0] >= n_min and a[1] >= n_min),
            'n_pairs': int(len(pairs.ia)), 'rows_in_both_class_cells_share': float(in_pair.mean()) if len(rows) else None,
            'alarmed_executions_with_rows': len(al_ex), 'alarmed_executions_covered': len(al_cov),
            'alarmed_covered_share': (len(al_cov) / len(al_ex)) if al_ex else None,
            'negative_executions_with_rows': len(ng_ex), 'negative_executions_covered': len(ng_cov),
            'census': dict(rows.census)}


def support_ok(cov: Mapping[str, object], support: Mapping[str, float] = SUPPORT) -> bool:
    return (cov['n_pairs'] >= support['min_pairs'] and cov['alarmed_executions_covered'] >= support['min_alarmed_covered']
            and (cov['alarmed_covered_share'] or 0.0) >= support['min_alarmed_covered_share'])


def choose_level(ds, labels, k_max: int = K_MAX, boundary: str = DEFAULT_BOUNDARY, unit: str = 'split_group',
                 support: Mapping[str, float] = SUPPORT) -> Tuple[EndpointRows, Dict[str, object]]:
    """The first level of :data:`LEVELS` whose VALIDATION rows meet ``support`` (label counts only; no score is
    read).  Returns (rows at that level, record of every level tried).  If none qualifies, the last level is used
    and the record says so."""
    tried = []
    rows = None
    for name, fields in LEVELS:
        rows = endpoint_rows(ds, labels, fields, name, k_max, boundary, unit)
        cov = coverage(rows, within_cell_pairs(rows))
        ok = support_ok(cov, support)
        tried.append({'level': name, 'fields': list(fields), 'support_ok': ok,
                      **{k: cov[k] for k in ('n_pairs', 'alarmed_executions_covered', 'alarmed_covered_share',
                                             'n_cells', 'n_cells_both_classes')}})
        if ok:
            return rows, {'chosen': name, 'fields': list(fields), 'support': dict(support), 'tried': tried,
                          'rows_digest': rows.digest(), 'endpoint': ENDPOINT_ID, 'boundary': boundary, 'k_max': k_max}
    return rows, {'chosen': LEVELS[-1][0], 'fields': list(LEVELS[-1][1]), 'support': dict(support), 'tried': tried,
                  'rows_digest': rows.digest(), 'endpoint': ENDPOINT_ID, 'boundary': boundary, 'k_max': k_max,
                  'warning': 'no level met the support thresholds; the coarsest level is used'}


def level_fields(level: str) -> Tuple[str, ...]:
    for name, f in LEVELS:
        if name == level:
            return f
    raise ValueError(f'unknown endpoint level {level!r}; expected one of {[n for n, _ in LEVELS]}')


# ------------------------------------------------------------------------------------------ summary statistics
def endpoint_summary(rows: EndpointRows, scores: np.ndarray, n_min: int = 20) -> Dict[str, object]:
    """Point estimate, per-landmark and per-LEP values, equal-weight-across-LEP sensitivity, coverage."""
    pairs = within_cell_pairs(rows)
    out: Dict[str, object] = {'endpoint': ENDPOINT_ID, 'level': rows.level, 'fields': list(rows.fields),
                              'boundary': rows.boundary, 'auroc': pair_auroc(scores, pairs),
                              'coverage': coverage(rows, pairs, n_min)}
    per_k = {}
    for k in sorted(set(rows.k.tolist())):
        p = within_cell_pairs(rows, rows.k == k)
        per_k[int(k)] = {'auroc': pair_auroc(scores, p), 'n_pairs': int(len(p.ia))}
    out['per_landmark'] = per_k
    per_lep = {}
    for lep in sorted(set(rows.lep.tolist())):
        p = within_cell_pairs(rows, rows.lep == lep)
        al = len(set(rows.uid[(rows.lep == lep) & (rows.y == 1)].tolist()))
        per_lep[lep] = {'auroc': pair_auroc(scores, p), 'n_pairs': int(len(p.ia)), 'alarmed_executions': al,
                        'meets_min_support': al >= n_min}
    out['per_lep'] = per_lep
    elig = [v['auroc'] for v in per_lep.values() if v['meets_min_support'] and v['n_pairs'] > 0]
    out['equal_weight_across_leps'] = float(np.mean(elig)) if elig else float('nan')
    return out


def group_index(rows: EndpointRows) -> Tuple[np.ndarray, List[str]]:
    groups = sorted(set(rows.group.tolist()))
    gi = {g: i for i, g in enumerate(groups)}
    return np.asarray([gi[g] for g in rows.group.tolist()], np.int64), groups


# ------------------------------------------------------------------------------------------ design-cell oracle
ORACLE_ROLE = ('PRIVILEGED ORACLE DIAGNOSTIC: the training-split alarm rate of the execution\'s design cell (reads '
               'perturbation identity and design metadata no forecaster may read); never a method row, never tuned')


def design_cell_oracle(train_primary, fields: Sequence[str], test_ds, test_labels) -> Dict[str, object]:
    """Execution-level pooled and within-LEP AUROC of the design-cell training rate on the primary-scope test
    executions (smoothing: one pseudo-execution at the overall training rate, as the LEP oracle).  On the primary
    endpoint it is exactly 1/2 (constant within every cell)."""
    from ..evaluation.metrics import auroc
    if not train_primary:
        return {'available': False, 'reason': 'no training records collected'}
    p0 = float(np.mean([a for _, a in train_primary]))
    cnt: Dict[str, List[float]] = {}
    for m, a in train_primary:
        c = cnt.setdefault('|'.join(_cell_value(m, f) for f in fields), [0.0, 0.0])
        c[0] += 1
        c[1] += float(a)
    rate = {k: (v[1] + p0) / (v[0] + 1) for k, v in cnt.items()}
    ys, ss, leps = [], [], []
    for u, m in test_ds.meta.items():
        lab = test_labels.get(u)
        if m.condition != 'perturbed' or lab is None or getattr(lab, 'population', None) not in PRIMARY_POPULATIONS:
            continue
        ys.append(float(lab.status == 'alarm'))
        ss.append(rate.get('|'.join(_cell_value(m, f) for f in fields), p0))
        leps.append(_cell_value(m, 'lep'))
    y, s, lp = np.asarray(ys), np.asarray(ss), np.asarray(leps, dtype=object)
    num = den = 0.0
    for l in sorted(set(leps)):
        k = lp == l
        P, N = float(y[k].sum()), float((1 - y[k]).sum())
        if P and N:
            num += P * N * auroc(y[k], s[k])
            den += P * N
    return {'role': ORACLE_ROLE, 'fields': list(fields), 'n_train_cells': len(cnt), 'n_test_executions': len(ys),
            'pooled_auroc': auroc(y, s) if len(set(ys)) == 2 else float('nan'),
            'within_lep_auroc': num / den if den else float('nan'), 'primary_endpoint_value': 0.5}

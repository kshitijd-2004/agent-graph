"""Within-LEP and joint (LEP x prefix-position) evaluation, the headline summary, and the LEP oracle
diagnostic (docs/EVALUATION.md, sec. 9-11).

Why.  Inside the perturbed-only primary scope the alarm rate differs strongly by perturbation type
(LEP), and prefix position is confounded with the label by onset truncation (landmark.py).  A score
that only recognises the LEP, or only reads the prefix position, gains pooled skill without
forecasting anything about the execution.  This module measures ranking skill among executions of the
SAME LEP (requirement 2) and, where feasible, of the same LEP AND the same prefix position
(requirement 4).

Cells and weights.  A *family* partitions evaluation rows into cells:

  lep                        rows = instances; cell = LEP.  exec_balanced: w = 1/n_x (scope table);
                             prefix: w = 1.
  lep_x_handoff_landmark     rows = the instance at the k-th handoff cutoff c_k(x) of every execution at
                             risk at k (landmark.py sec. 6.2); cell = (LEP, k), k = 1..K.  One row per
                             at-risk execution and landmark (w = 1).
  lep_x_event_landmark       the same with event landmarks m (event level only): identical prefix length.
  lep_x_event_index_bin      rows = instances; cell = (LEP, event-index bin); exec_balanced
                             w = 1/#(instances of x in the cell); prefix w = 1.
  lep_x_handoffs_seen_bin    the same with handoffs-seen bins.
  lep_x_matched_opportunity  rows = executions at risk at handoff landmark k with score
                             m_k(x) = max_{t <= c_k(x)} s_t(x) (landmark.py sec. 6.4); cell = (LEP, k).
  handoff_landmark           position-only reference family (no LEP): cell = k; reproduces
                             position_sensitivity.handoff_landmarks.stratified (docs sec. 6.2) exactly.

Per cell c, with W the row weights (times cluster multiplicities in a bootstrap replicate):
  P_c = sum of W over alarm rows, N_c = sum of W over negative rows  (exec_balanced / landmark rows:
        P_c, N_c = alarmed / negative EXECUTIONS of the cell at the point estimate)
  AUROC_c, AUPRC_c the weighted AUROC / AUPRC of the cell, pi_c = P_c / (P_c + N_c) its prevalence.
  A cell is ELIGIBLE iff it has >= n_min alarmed AND >= n_min negative executions (D9 default 20 / 20;
  fixed at the point estimate and reused by every bootstrap replicate).
Pooled within-cell statistics over the eligible cells E (every LEP-based family):
  auroc_pairs            = sum_{c in E} P_c N_c AUROC_c / sum_{c in E} P_c N_c
                         = P(alarm row outranks negative row | both drawn from the same eligible cell),
                           pairs uniform over within-cell (alarm, negative) pairs (ties count 1/2)
  auroc_equal            = mean_{c in E} AUROC_c                    (each eligible cell weighs 1)
  auprc_positives        = sum_{c in E} P_c AUPRC_c / sum_{c in E} P_c
                         = mean over alarm weight of the precision at that alarm's rank when it competes
                           only with rows of its own cell; read against
  chance_auprc_positives = sum_{c in E} P_c pi_c / sum_{c in E} P_c  (its value for a random score)
  coverage               eligible / all cells; alarmed and negative executions with a row in an eligible
                         cell / all with a row in the family; sum_{c in E} P_c N_c / sum_c P_c N_c (share of
                         within-cell pairs); rows.
The position-only family pools auroc_pairs over every cell with P_c, N_c > 0 (docs sec. 6.2) and uses the
landmark n_min (``LandmarkConfig.min_executions``) for its equal-weight mean.

Uncertainty: the scope table's cluster bootstrap with the report's unit, seed and number of replicates --
the SAME draws as the scope's event-level CIs (``cluster_counts(len(tab.groups), n_boot, seed)``).
Method, reference (position-only control) and oracle are evaluated on the same draws; paired differences
method - reference come from those shared draws.

LEP oracle diagnostic.  score(x, t) = training-split alarm rate of LEP(x) (smoothed by ORACLE_SMOOTHING
pseudo-executions at the overall training rate).  It reads EvalMeta.lep, which no forecasting model may
see: it is a PRIVILEGED ORACLE DIAGNOSTIC CONTROL, reported only in blocks named
``lep_oracle_diagnostic``, never as a method row, never in paired comparisons, never selected or tuned.
It is constant within an LEP, so every within-LEP and joint statistic is exactly 0.5 (all within-cell
pairs tie); its pooled AUROC shows how much pooled skill perturbation identity alone yields.
"""
from __future__ import annotations

import dataclasses
import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import metrics as M
from .bootstrap import DEFAULT_N_BOOT, DEFAULT_SEED, _ci, _ex_group_index, cluster_counts
from .landmark import (LandmarkConfig, _bin_label, _bin_of, _Strata, _within_bin_exec_weights,
                       matched_opportunity_rows)
from .table import InstanceTable

NAN = float('nan')
FIELD = 'lep'
#: joint (LEP x prefix-position) families; ``HEADLINE_JOINT`` is the joint column of the headline
JOINT_FAMILIES = ('lep_x_handoff_landmark', 'lep_x_event_landmark', 'lep_x_event_index_bin',
                  'lep_x_handoffs_seen_bin', 'lep_x_matched_opportunity')
LEP_FAMILIES = ('lep',) + JOINT_FAMILIES
POSITION_FAMILY = 'handoff_landmark'
ALL_FAMILIES = LEP_FAMILIES + (POSITION_FAMILY,)
HEADLINE_JOINT = 'lep_x_handoff_landmark'
#: pseudo-executions at the overall training rate (fixed; the oracle is never tuned)
ORACLE_SMOOTHING = 1.0
ORACLE_KEY = 'lep_oracle_diagnostic'
ORACLE_ROLE = ('PRIVILEGED ORACLE DIAGNOSTIC CONTROL -- not a forecasting method. Scores each execution by the '
               'training-split alarm rate of its LEP (EvalMeta.lep). LEP identity is prohibited from every '
               'forecasting model (docs/LEAKAGE_AUDIT.md); this score is never a method row, never compared '
               'with a method as a competitor, never selected or tuned. It is constant within an LEP, so every '
               'within-LEP and joint statistic equals 0.5 by construction; its pooled AUROC is the skill that '
               'perturbation identity alone yields.')

FAMILY_DEFINITIONS = {
    'lep': 'cell = LEP; rows = instances; exec_balanced w = 1/n_x, prefix w = 1',
    'lep_x_handoff_landmark': 'cell = (LEP, handoff landmark k); one row per execution at risk at k: '
                              'score at the k-th handoff cutoff c_k(x)',
    'lep_x_event_landmark': 'cell = (LEP, event landmark m); one row per execution at risk at m: score at cutoff m '
                            '(identical prefix length; event level only)',
    'lep_x_event_index_bin': 'cell = (LEP, event-index bin); rows = instances; exec_balanced w = 1/#(instances of x '
                             'in the cell), prefix w = 1',
    'lep_x_handoffs_seen_bin': 'cell = (LEP, handoffs-seen bin); rows = instances; weights as for event-index bins',
    'lep_x_matched_opportunity': 'cell = (LEP, handoff landmark k); one row per execution at risk at k: '
                                 'm_k(x) = max_{t <= c_k(x)} s_t(x) (same number of opportunities)',
    'handoff_landmark': 'position-only reference (no LEP): cell = handoff landmark k; equals '
                        'position_sensitivity.handoff_landmarks.stratified (pairs over every landmark with both '
                        'classes)',
}

#: headline columns: (column, statistic key, description)
HEADLINE_COLUMNS = (
    ('pooled_auroc', 'pooled.auroc', 'AUROC over the whole primary scope (perturbed only), exec-balanced'),
    ('pooled_auprc', 'pooled.auprc', 'AUPRC over the whole primary scope, exec-balanced; chance = pooled prevalence'),
    ('within_lep_auroc', 'lep.auroc_pairs', 'pair-weighted within-LEP AUROC over eligible LEPs (sec. 9)'),
    ('within_lep_auroc_equal', 'lep.auroc_equal', 'equal-weight mean of per-LEP AUROC over eligible LEPs'),
    ('within_lep_auprc', 'lep.auprc_positives', 'positives-weighted within-LEP AUPRC over eligible LEPs; '
                                                'chance = lep.chance_auprc_positives'),
    ('position_matched_auroc', 'handoff_landmark.auroc_pairs', 'handoff-landmark AUROC (position matched, '
                                                               'no LEP; sec. 6.2)'),
    ('joint_lep_x_handoff_landmark_auroc', 'lep_x_handoff_landmark.auroc_pairs',
     'pair-weighted AUROC within (LEP, handoff landmark) cells (sec. 10)'),
    ('joint_lep_x_event_landmark_auroc', 'lep_x_event_landmark.auroc_pairs',
     'pair-weighted AUROC within (LEP, event landmark) cells (event level only)'),
)
CHANCE_COLUMNS = (('pooled_prevalence', 'pooled.prevalence'),
                  ('within_lep_chance_auprc', 'lep.chance_auprc_positives'))


# ----------------------------------------------------------------------------------------- pooling
def pool(per: Mapping[int, tuple], pair_keys: Sequence[int], equal_keys: Sequence[int]) -> Dict[str, float]:
    """Pair-weighted and equal-weight pooling of per-cell (P, N, AUROC, AUPRC, pi) records (module doc)."""
    num = den = npr = dp = cp = 0.0
    n_pairs = 0
    for k in pair_keys:
        if k not in per:
            continue
        P, N, a, p, pi = per[k]
        if P > 0 and N > 0 and not math.isnan(a):
            num += P * N * a
            den += P * N
            npr += P * p
            dp += P
            cp += P * pi
            n_pairs += 1
    eq = [per[k] for k in equal_keys if k in per and per[k][0] > 0 and per[k][1] > 0 and not math.isnan(per[k][2])]
    mean = lambda v: float(np.mean(v)) if v else NAN
    return {'auroc_pairs': num / den if den > 0 else NAN, 'auprc_positives': npr / dp if dp > 0 else NAN,
            'chance_auprc_positives': cp / dp if dp > 0 else NAN, 'pairs': den, 'n_cells_pairs': n_pairs,
            'auroc_equal': mean([e[2] for e in eq]), 'auprc_equal': mean([e[3] for e in eq]),
            'chance_auprc_equal': mean([e[4] for e in eq]), 'n_cells_equal': len(eq)}


def pool_eligible(per: Mapping[int, tuple], eligible: Sequence[int]) -> Dict[str, float]:
    """The approved within-stratum aggregation: pair-weighted and equal-weight over eligible cells only."""
    return pool(per, eligible, eligible)


def coverage(st: _Strata, per: Mapping[int, tuple], eligible: Sequence[int]) -> dict:
    """Share of cells, executions, within-cell pairs and rows covered by the eligible cells."""
    el = set(int(k) for k in eligible)
    in_e = np.isin(st.key, sorted(el)) if el else np.zeros(len(st.key), bool)
    pos, neg = st.y == 1, st.y == 0

    def share(a, b):
        return {'total': int(b), 'in_eligible_cells': int(a), 'share': (a / b) if b else NAN}
    pairs_all = sum(P * N for P, N, *_ in per.values())
    pairs_el = sum(per[k][0] * per[k][1] for k in el if k in per)
    return {'n_cells': len(st.keys),
            'n_cells_with_both_classes': sum(1 for P, N, *_ in per.values() if P > 0 and N > 0),
            'n_cells_eligible': len(el),
            'alarmed_executions': share(len(np.unique(st.ex[pos & in_e])), len(np.unique(st.ex[pos]))),
            'negative_executions': share(len(np.unique(st.ex[neg & in_e])), len(np.unique(st.ex[neg]))),
            'pairs': {'total': float(pairs_all), 'in_eligible_cells': float(pairs_el),
                      'share': pairs_el / pairs_all if pairs_all > 0 else NAN},
            'rows': share(int(in_e.sum()), len(st.key))}


# ----------------------------------------------------------------------------------------- families
@dataclass
class _Family:
    name: str
    unit: str                     # 'instance' (rows index instances) | 'execution' (rows index executions)
    rows: np.ndarray
    st: _Strata
    w_eb: np.ndarray              # exec_balanced base weights, aligned with rows
    w_pf: Optional[np.ndarray]    # prefix base weights (instance-row families with several rows per execution)
    labels: Dict[int, dict]
    eligible: List[int]
    pooling: str                  # 'eligible' | 'pairs_all_cells'

    def mult(self, mi: np.ndarray, me: np.ndarray) -> np.ndarray:
        return mi[self.rows] if self.unit == 'instance' else me[self.rows]

    def pooled(self, per: Mapping[int, tuple]) -> Dict[str, float]:
        if self.pooling == 'eligible':
            return pool_eligible(per, self.eligible)
        return pool(per, self.st.keys, self.eligible)


def lep_codes(tab: InstanceTable) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """(per-instance LEP code, sorted LEP values, per-execution LEP code); None -> 'NA'."""
    ex_vals = ['NA' if m is None or getattr(m, FIELD, None) is None else str(getattr(m, FIELD)) for m in tab.ex_meta]
    levels = sorted(set(ex_vals))
    idx = {v: i for i, v in enumerate(levels)}
    ex_code = np.asarray([idx[v] for v in ex_vals], np.int64)
    return (ex_code[tab.inst_ex] if len(tab) else np.zeros(0, np.int64)), levels, ex_code


def _families(tab: InstanceTable, cfg: LandmarkConfig, level: str, n_min: int,
              names: Sequence[str]) -> Dict[str, _Family]:
    lep_i, levels, lep_x = lep_codes(tab)
    n = len(tab)
    ones = np.ones(n)
    out: Dict[str, _Family] = {}

    def add(name, unit, rows, y, s, key, ex, w_eb, w_pf, label_of, pooling='eligible', n_min_=n_min):
        st = _Strata(y, s, key, ex)
        out[name] = _Family(name, unit, rows, st, w_eb, w_pf, {k: label_of(k) for k in st.keys},
                            st.eligible(n_min_), pooling)

    allrows = np.arange(n)
    if 'lep' in names:
        add('lep', 'instance', allrows, tab.y, tab.score, lep_i, tab.inst_ex, tab.w_bal, ones,
            lambda k: {'lep': levels[k]})
    K = cfg.handoff_k
    hrows = np.nonzero((tab.handoff_index >= 1) & (tab.handoff_index <= K))[0]
    hk = tab.handoff_index[hrows].astype(np.int64)
    one_h = np.ones(len(hrows))
    if POSITION_FAMILY in names:
        add(POSITION_FAMILY, 'instance', hrows, tab.y[hrows], tab.score[hrows], hk, tab.inst_ex[hrows], one_h, None,
            lambda k: {'landmark': int(k)}, pooling='pairs_all_cells', n_min_=cfg.min_executions)
    if 'lep_x_handoff_landmark' in names:
        add('lep_x_handoff_landmark', 'instance', hrows, tab.y[hrows], tab.score[hrows], lep_i[hrows] * (K + 1) + hk,
            tab.inst_ex[hrows], one_h, None, lambda k: {'lep': levels[k // (K + 1)], 'landmark': int(k % (K + 1))})
    if 'lep_x_event_landmark' in names and level == 'event':
        pos = np.asarray(cfg.event_positions, np.int64)
        erows = np.nonzero(np.isin(tab.cutoff, pos))[0]
        ek = np.searchsorted(pos, tab.cutoff[erows])
        npos = len(pos)
        add('lep_x_event_landmark', 'instance', erows, tab.y[erows], tab.score[erows], lep_i[erows] * npos + ek,
            tab.inst_ex[erows], np.ones(len(erows)), None,
            lambda k: {'lep': levels[k // npos], 'landmark': int(pos[k % npos])})
    for name, vals, edges in (('lep_x_event_index_bin', tab.cutoff, cfg.position_bins),
                              ('lep_x_handoffs_seen_bin', tab.handoffs_seen, cfg.handoff_bins)):
        if name not in names:
            continue
        b = _bin_of(vals, edges)
        nb = len(edges)
        key = np.where(b >= 0, lep_i * nb + b, -1)
        add(name, 'instance', allrows, tab.y, tab.score, key, tab.inst_ex,
            _within_bin_exec_weights(tab.inst_ex, key, tab.n_exec), ones,
            lambda k, edges=edges, nb=nb: {'lep': levels[k // nb], 'bin': _bin_label(edges, k % nb)})
    if 'lep_x_matched_opportunity' in names:
        mex, mk, ms, _ = matched_opportunity_rows(tab, hrows, hk)
        y_ex = tab.ex_label() if n else np.zeros(0)
        add('lep_x_matched_opportunity', 'execution', mex, y_ex[mex], ms, lep_x[mex] * (K + 1) + mk, mex,
            np.ones(len(mex)), None, lambda k: {'lep': levels[k // (K + 1)], 'landmark': int(k % (K + 1))})
    return out


class WithinEvaluator:
    """Families of one scope table and one score vector; ``stats(mi, me)`` -> summary statistics."""

    def __init__(self, tab: InstanceTable, cfg: LandmarkConfig, level: str, n_min: int,
                 families: Sequence[str] = ALL_FAMILIES):
        self.tab, self.cfg, self.level, self.n_min = tab, cfg, level, n_min
        self.fam = _families(tab, cfg, level, n_min, families)
        self.rk = M.Ranker(tab.y, tab.score)

    def stats(self, mi: np.ndarray, me: np.ndarray) -> Dict[str, float]:
        w = self.tab.w_bal * mi
        tot = w.sum()
        out = {'pooled.auroc': self.rk.auroc(w), 'pooled.auprc': self.rk.auprc(w),
               'pooled.prevalence': float((w * self.tab.y).sum() / tot) if tot > 0 else NAN}
        for name, f in self.fam.items():
            per = f.st.per_stratum(f.w_eb * f.mult(mi, me))
            a = f.pooled(per)
            for k in ('auroc_pairs', 'auroc_equal', 'auprc_positives', 'chance_auprc_positives'):
                out[f'{name}.{k}'] = a[k]
            if name == 'lep':
                for k in f.eligible:
                    out[f'lep.cell[{f.labels[k]["lep"]}].auroc'] = per[k][2]
        return out

    def family_block(self, name: str) -> dict:
        f = self.fam[name]
        per = f.st.per_stratum(f.w_eb)
        per_pf = f.st.per_stratum(f.w_pf) if f.w_pf is not None else None
        el = set(f.eligible)
        cells = []
        for k in f.st.keys:
            na, nn, nr = f.st.exec_counts(k)
            r = {'cell': f.labels[k], 'n_rows': nr, 'n_alarmed_executions': na, 'n_negative_executions': nn,
                 'eligible': k in el}
            if k in el:
                P, N, a, p, pi = per[k]
                r.update({'auroc': a, 'auprc': p, 'prevalence': pi, 'pairs': P * N})
                if per_pf is not None:
                    r['prefix'] = {'auroc': per_pf[k][2], 'auprc': per_pf[k][3], 'prevalence': per_pf[k][4]}
            cells.append(r)
        out = {'definition': FAMILY_DEFINITIONS[name], 'unit': f.unit,
               'pooling': ('eligible cells only' if f.pooling == 'eligible'
                           else 'auroc_pairs over every cell with both classes; equal-weight over eligible cells'),
               'n_min': self.n_min if f.pooling == 'eligible' else self.cfg.min_executions,
               'cells': cells, 'coverage': coverage(f.st, per, f.eligible), 'exec_balanced': f.pooled(per)}
        if per_pf is not None:
            out['prefix'] = f.pooled(per_pf)
        return out


def _same_instances(a: InstanceTable, b: InstanceTable) -> bool:
    return len(a) == len(b) and bool((a.uid == b.uid).all() and (a.cutoff == b.cutoff).all())


def _boot_record(vals: np.ndarray, est: float, n_units: int, level: float = 0.95) -> dict:
    return {'estimate': float(est), 'ci': _ci(vals, level), 'n_boot': int(len(vals)),
            'n_defined': int((~np.isnan(vals)).sum()), 'level': level, 'unit_count': n_units}


def _paired_record(a0: float, b0: float, d: np.ndarray, level: float = 0.95) -> dict:
    dd = d[~np.isnan(d)]
    return {'a': float(a0), 'b': float(b0), 'difference': float(a0 - b0), 'ci': _ci(d, level),
            'p_two_sided': float(min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))) if len(dd) else NAN,
            'n_boot': int(len(d)), 'n_defined': int(len(dd)), 'level': level}


def run_bootstrap(evs: Mapping[str, WithinEvaluator], tab: InstanceTable, n_boot: int, seed: int,
                  pairs: Sequence[Tuple[str, str]] = ()) -> Tuple[Dict[str, Dict[str, dict]], Dict[str, Dict[str, dict]]]:
    """One pass over the scope table's cluster draws: CIs of every evaluator's statistics and paired
    differences (a - b) for ``pairs`` (shared draws)."""
    counts = cluster_counts(len(tab.groups), n_boot, seed)
    ex_gi = _ex_group_index(tab)
    one_i, one_e = np.ones(len(tab)), np.ones(tab.n_exec)
    est = {k: e.stats(one_i, one_e) for k, e in evs.items()}
    vals = {k: {s: np.full(len(counts), np.nan) for s in est[k]} for k in evs}
    for r, c in enumerate(counts):
        mi, me = c[tab.inst_group].astype(np.float64), c[ex_gi].astype(np.float64)
        for k, e in evs.items():
            sv = e.stats(mi, me)
            for s in vals[k]:
                vals[k][s][r] = sv[s]
    ci = {k: {s: _boot_record(vals[k][s], est[k][s], len(tab.groups)) for s in sorted(est[k])} for k in evs}
    diffs = {}
    for a, b in pairs:
        common = sorted(set(est[a]) & set(est[b]))
        diffs[f'{a}_minus_{b}'] = {s: _paired_record(est[a][s], est[b][s], vals[a][s] - vals[b][s]) for s in common}
    return ci, diffs


# ----------------------------------------------------------------------------------------- oracle
def lep_oracle_rates(pairs: Iterable[Tuple[Optional[str], int]], smoothing: float = ORACLE_SMOOTHING) -> dict:
    """Oracle record from TRAINING executions: ``pairs`` = (LEP, execution label) of training-split
    executions of the scope population (perturbed alarms vs complete-evidence negatives).  Rate of LEP
    s = (alarms_s + smoothing * p0) / (n_s + smoothing), p0 the overall training rate."""
    n, a = Counter(), Counter()
    for lep, y in pairs:
        k = 'NA' if lep is None else str(lep)
        n[k] += 1
        a[k] += int(y)
    tot = sum(n.values())
    p0 = sum(a.values()) / tot if tot else NAN
    return {'role': ORACLE_ROLE, 'privileged_input': 'EvalMeta.lep', 'source': 'training split',
            'smoothing_pseudo_executions': smoothing, 'n_train_executions': tot, 'overall_rate': p0,
            'train_strata': {k: {'n': n[k], 'alarms': a[k], 'rate': (a[k] + smoothing * p0) / (n[k] + smoothing)}
                             for k in sorted(n)}}


def oracle_pairs(ds, condition: str = 'perturbed', populations: Optional[Iterable[str]] = None
                 ) -> List[Tuple[Optional[str], int]]:
    """(LEP, execution label) of the executions of a labelled ForecastDataset (with EvalMeta) whose
    condition matches and whose instances belong to ``populations`` (e.g. labels.instances.SETS['primary'])."""
    pops = set(populations) if populations is not None else None
    y: Dict[str, int] = {}
    for i in ds.instances:
        if pops is not None and i.population not in pops:
            continue
        y[i.uid] = max(y.get(i.uid, 0), int(i.y))
    out = []
    for u in sorted(y):
        m = ds.meta.get(u)
        if m is None or (condition != 'all' and m.condition != condition):
            continue
        out.append((m.lep, y[u]))
    return out


def lep_oracle_table(tab: InstanceTable, record: Mapping) -> InstanceTable:
    """The scope table with the oracle score (unseen LEPs: the overall training rate)."""
    rates = {k: v['rate'] for k, v in (record.get('train_strata') or {}).items()}
    p0 = record.get('overall_rate')
    p0 = 0.0 if p0 is None or (isinstance(p0, float) and math.isnan(p0)) else float(p0)
    lep_i, levels, _ = lep_codes(tab)
    per_level = np.asarray([rates.get(v, p0) for v in levels], np.float64)
    return dataclasses.replace(tab, score=per_level[lep_i] if len(tab) else np.zeros(0))


# ----------------------------------------------------------------------------------------- report
def _evaluator_summary(ev: WithinEvaluator, names: Sequence[str]) -> dict:
    return {'families': {n: {'exec_balanced': ev.family_block(n)['exec_balanced']} for n in names if n in ev.fam}}


def within_lep_block(tab: InstanceTable, cfg: LandmarkConfig, *, level: str = 'event', n_min: int = 20,
                     n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED, with_ci: bool = True,
                     reference_tab: Optional[InstanceTable] = None, reference_name: str = 'reference',
                     oracle_record: Optional[Mapping] = None,
                     families: Sequence[str] = ALL_FAMILIES) -> dict:
    """Within-LEP and joint LEP x position block of the primary scope (module docstring), for the method,
    the reference (position-only control) and the LEP oracle diagnostic, with paired differences
    method - reference on the scope's cluster-bootstrap draws."""
    fams = [f for f in ALL_FAMILIES if f in set(families) | {'lep', POSITION_FAMILY}]
    out: dict = {'field': FIELD, 'level': level, 'n_min_alarmed_executions': n_min,
                 'n_min_negative_executions': n_min, 'families_evaluated': fams,
                 'bootstrap': {'n_boot': n_boot if with_ci else 0, 'seed': seed,
                               'draws': 'cluster draws of the primary scope table: identical to its event-level CIs'},
                 'n_instances': int(len(tab)), 'n_executions': int(tab.n_exec)}
    if len(tab) == 0:
        return out
    evs = {'method': WithinEvaluator(tab, cfg, level, n_min, fams)}
    out['families'] = {n: evs['method'].family_block(n) for n in fams if n in evs['method'].fam}
    if level != 'event' and 'lep_x_event_landmark' in fams:
        out['families']['lep_x_event_landmark'] = {'skipped': 'event landmarks need every cutoff (event level)'}
    pairs = []
    if reference_tab is not None:
        if not _same_instances(tab, reference_tab):
            raise ValueError('reference predictions must cover the same instances')
        evs['reference'] = WithinEvaluator(reference_tab, cfg, level, n_min, fams)
        pairs.append(('method', 'reference'))
    if oracle_record is not None:
        evs['oracle'] = WithinEvaluator(lep_oracle_table(tab, oracle_record), cfg, level, n_min, fams)
    point = {k: e.stats(np.ones(len(tab)), np.ones(tab.n_exec)) for k, e in evs.items()}
    if with_ci:
        ci, diffs = run_bootstrap(evs, tab, n_boot, seed, pairs)
    else:
        ci = {k: {s: {'estimate': v} for s, v in p.items()} for k, p in point.items()}
        diffs = {f'{a}_minus_{b}': {s: {'a': point[a][s], 'b': point[b][s], 'difference': point[a][s] - point[b][s]}
                                    for s in sorted(set(point[a]) & set(point[b]))} for a, b in pairs}
    out['ci'] = ci['method']
    if reference_tab is not None:
        out['reference'] = dict(_evaluator_summary(evs['reference'], fams), name=reference_name, ci=ci['reference'])
        out['method_minus_reference'] = diffs['method_minus_reference']
    if oracle_record is not None:
        out[ORACLE_KEY] = dict(_evaluator_summary(evs['oracle'], fams), role=ORACLE_ROLE,
                               record={k: v for k, v in oracle_record.items() if k != 'role'}, ci=ci['oracle'])
    return out


def _cell(ci: Mapping, key: str) -> dict:
    r = ci.get(key)
    if r is None:
        return {'estimate': None, 'ci': None}
    return {'estimate': r.get('estimate'), 'ci': r.get('ci')}


def headline_summary(block: Mapping, *, method_name: str = 'method', reference_name: Optional[str] = None,
                     level: str = 'event') -> dict:
    """Pooled perturbed-only and within-LEP / position-matched / joint metrics side by side (primary scope,
    exec-balanced), for the method and the position-only control, with paired differences method - control.
    The LEP oracle diagnostic is a separate block, never a row."""
    cols = [c for c in HEADLINE_COLUMNS if level == 'event' or c[0] != 'joint_lep_x_event_landmark_auroc']
    if reference_name is not None and reference_name == method_name:
        reference_name = f'{reference_name}_reference'
    rows = {method_name: {c: _cell(block.get('ci', {}), k) for c, k, _ in cols}}
    chance = {method_name: {c: _cell(block.get('ci', {}), k)['estimate'] for c, k in CHANCE_COLUMNS}}
    out = {'scope': 'primary', 'weighting': 'exec_balanced', 'level': level,
           'definition': 'docs/EVALUATION.md sec. 9-11; columns: ' + '; '.join(f'{c} = {d}' for c, _, d in cols),
           'columns': [c for c, _, _ in cols], 'statistic_keys': {c: k for c, k, _ in cols},
           'n_min_alarmed_executions': block.get('n_min_alarmed_executions'),
           'n_min_negative_executions': block.get('n_min_negative_executions'),
           'rows': rows, 'chance': chance, 'row_roles': {method_name: 'evaluated forecasting method'}}
    fams = block.get('families') or {}
    out['coverage'] = {n: fams[n]['coverage'] for n in ('lep', HEADLINE_JOINT, 'lep_x_event_landmark')
                       if n in fams and 'coverage' in fams[n]}
    if reference_name is not None and 'reference' in block:
        rows[reference_name] = {c: _cell(block['reference'].get('ci', {}), k) for c, k, _ in cols}
        chance[reference_name] = {c: _cell(block['reference'].get('ci', {}), k)['estimate'] for c, k in CHANCE_COLUMNS}
        out['row_roles'][reference_name] = 'position-only control (reference, not a competing method)'
        d = block.get('method_minus_reference') or {}
        out['differences'] = {f'{method_name}_minus_{reference_name}': {
            c: {kk: d[k].get(kk) for kk in ('difference', 'ci', 'p_two_sided')} if k in d else None for c, k, _ in cols}}
    if ORACLE_KEY in block:
        out[ORACLE_KEY] = {'role': ORACLE_ROLE,
                           'values': {c: _cell(block[ORACLE_KEY].get('ci', {}), k) for c, k, _ in cols}}
    out['table'] = render_table(out)
    return out


def _fmt(v: Optional[Mapping]) -> str:
    if not v or v.get('estimate') is None:
        return '-'
    ci = v.get('ci')
    if ci and ci[0] is not None and ci[1] is not None and not (isinstance(ci[0], float) and math.isnan(ci[0])):
        return f"{v['estimate']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    return f"{v['estimate']:.3f}"


def _fmt_d(v: Optional[Mapping]) -> str:
    if not v or v.get('difference') is None:
        return '-'
    ci = v.get('ci') or [None, None]
    if ci[0] is None or (isinstance(ci[0], float) and math.isnan(ci[0])):
        return f"{v['difference']:+.3f}"
    return f"{v['difference']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def render_table(h: Mapping) -> List[str]:
    """Plain-text headline table (one line per column statistic)."""
    names = list(h['rows'])
    dkey = next(iter(h.get('differences') or {}), None)
    hdr = ['statistic'] + names + ([dkey] if dkey else []) + ([f'{ORACLE_KEY} (NOT a method)'] if ORACLE_KEY in h else [])
    lines = []
    for c in h['columns']:
        r = [c] + [_fmt(h['rows'][n].get(c)) for n in names]
        if dkey:
            r.append(_fmt_d((h['differences'][dkey] or {}).get(c)))
        if ORACLE_KEY in h:
            r.append(_fmt(h[ORACLE_KEY]['values'].get(c)))
        lines.append(r)
    width = [max(len(str(x[i])) for x in [hdr] + lines) for i in range(len(hdr))]
    fmt = lambda r: '  '.join(str(x).ljust(w) for x, w in zip(r, width)).rstrip()
    out = [fmt(hdr), fmt(['-' * w for w in width])] + [fmt(r) for r in lines]
    for n in names:
        ch = h['chance'].get(n) or {}
        out.append(f"chance ({n}): pooled prevalence {ch.get('pooled_prevalence')}, "
                   f"within-LEP AUPRC chance {ch.get('within_lep_chance_auprc')}")
    cov = (h.get('coverage') or {})
    for n, cv in cov.items():
        out.append(f"coverage {n}: {cv['n_cells_eligible']}/{cv['n_cells']} cells eligible, "
                   f"pairs share {cv['pairs']['share']}, alarmed executions share {cv['alarmed_executions']['share']}, "
                   f"negative executions share {cv['negative_executions']['share']}")
    return out

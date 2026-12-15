"""Landmark, matched-opportunity and position-stratified sensitivity evaluations (docs/EVALUATION.md, sec. 6).

Why they exist.  Prediction instances are prefixes.  An alarmed execution contributes only cutoffs
t < min(E(x), b(x)) (b = onset boundary), a negative one every t < E(x).  Positives are therefore
truncated at onset, and in BOTH weightings the positive instance mass sits at earlier positions than the
negative mass; a score that only decreases with prefix position (the position-only control) earns pooled
ranking skill without forecasting anything.  At the execution level, negatives have more cutoffs, i.e.
more opportunities to cross a threshold or to attain a high maximum score.

Every quantity below is computed from the SAME per-instance predictions (no retraining): event-level
instances contain every eligible cutoff of an execution, so the instance at any landmark that precedes
the execution's bound is already scored.

Definitions (x an execution of the evaluated scope, s_t(x) its score at cutoff t, y(x) its label)
  handoff landmark k    L_k(x) = c_k(x), the cutoff of the k-th handoff checkpoint of x in stream order
                        (core.checkpoints.handoff_cutoffs), k = 1..K.  x is AT RISK at k iff (x, c_k(x)) is an
                        evaluated instance, i.e. c_k(x) exists, c_k(x) < E(x), and for an alarm c_k(x) < b(x),
                        the onset boundary of the active label policy.  One row per at-risk execution:
                        score s_{c_k(x)}(x), label y(x).
  event landmark m      L(x) = m for every x; at risk iff (x, m) is an evaluated instance.  (Event level only.)
  per-landmark metrics  AUROC, AUPRC, prevalence, recall / false-alert rate at the scope threshold, reported
                        when the landmark has >= n_min alarmed and >= n_min negative at-risk executions
                        (counts always).
  stratified average    with P_k, N_k the (weighted) alarmed / negative totals of stratum k:
                          auroc_pairs     = sum_k P_k N_k AUROC_k / sum_k P_k N_k   (strata with P_k, N_k > 0)
                                          = P(alarm outranks negative | both drawn at the SAME stratum,
                                            pairs uniform over within-stratum pairs)
                          auprc_positives = sum_k P_k AUPRC_k / sum_k P_k            (strata with P_k, N_k > 0)
                          chance_auprc_positives = sum_k P_k pi_k / sum_k P_k        (its chance level)
                          auroc_equal, auprc_equal, chance_auprc_equal: unweighted means over strata meeting
                                          the n_min rule (fixed at the point estimate for bootstrap replicates)
  matched opportunity   at landmark L: m_L(x) = max_{t <= L(x)} s_t(x).  Every at-risk execution has exactly the
                        cutoffs 0..L(x) (handoff level: its first k handoff cutoffs), so alarms and negatives get
                        the same number of opportunities (event landmarks: L(x)+1 cutoffs; handoff landmarks: k
                        handoffs).  Execution AUROC / AUPRC of m_L, early-warning recall and false-alert rate
                        (m_L >= threshold); next to it, the opportunity-UNMATCHED execution AUROC of max over all
                        eligible cutoffs on the same at-risk executions.
  position-stratified   instances binned by event index t, or by handoffs seen h(t) = #agent_handoff events at
                        positions <= t; bins [e_i, e_{i+1}) and [e_last, inf).  'exec_balanced': each execution
                        weighs 1 / #(its instances in the bin); 'prefix': each instance 1.  Averaged as above with
                        P_b, N_b the weighted class totals of bin b.  Between-bin position signal is removed;
                        within-bin position signal remains unless bins are exact (width 1).
  opportunities         per execution, by label: evaluated instances, handoff-cutoff instances; at-risk counts per
                        handoff landmark; the mean cutoff of each class under both weightings.
  position probe        the parameter-free scores -t and -h(t) evaluated pooled and under the sensitivities: how much
                        pooled skill prefix position alone yields on this scope (no fitting, fixed sign).

Uncertainty: the scope's cluster bootstrap (same unit and seed convention as evaluation/bootstrap.py); all
landmark rows of an execution move with its cluster.  Paired differences use shared draws.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import metrics as M
from .bootstrap import DEFAULT_N_BOOT, DEFAULT_SEED, _ci, _ex_group_index, bootstrap_many, cluster_counts
from .table import InstanceTable

NAN = float('nan')


@dataclass(frozen=True)
class LandmarkConfig:
    """Landmark / position-bin settings (``configs/data.yaml`` ``evaluation.landmarks``; CLI flags)."""
    handoff_k: int = 6
    event_positions: Tuple[int, ...] = (4, 8, 16, 32, 64)
    position_bins: Tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32, 64, 128)
    handoff_bins: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 8)
    min_executions: int = 20          # per class, for per-stratum metrics and the equal-weight averages
    probe: bool = True                # evaluate the parameter-free position probe

    @classmethod
    def from_mapping(cls, m: Optional[Mapping] = None, **override) -> 'LandmarkConfig':
        d = {k: v for k, v in dict(m or {}).items() if k in {f.name for f in dataclasses.fields(cls)}}
        d.update({k: v for k, v in override.items() if v is not None})
        for k in ('event_positions', 'position_bins', 'handoff_bins'):
            if k in d:
                d[k] = tuple(sorted({int(v) for v in d[k]}))
        for k in ('handoff_k', 'min_executions'):
            if k in d:
                d[k] = int(d[k])
        cfg = cls(**d)
        if cfg.handoff_k < 1 or cfg.min_executions < 1:
            raise ValueError(f'invalid landmark config {cfg}')
        if not cfg.position_bins or not cfg.handoff_bins or cfg.position_bins[0] > 0 or cfg.handoff_bins[0] > 0:
            raise ValueError('position / handoff bin edges must start at 0')
        return cfg

    def to_dict(self) -> dict:
        return {f.name: (list(v) if isinstance(v, tuple) else v)
                for f, v in ((f, getattr(self, f.name)) for f in dataclasses.fields(self))}


# ----------------------------------------------------------------------------------------- engine
class _Strata:
    """Rows partitioned by an integer stratum key (< 0: ignored); one Ranker per stratum, so weighted
    AUROC / AUPRC of every stratum costs O(rows) per bootstrap replicate."""

    def __init__(self, y: np.ndarray, s: np.ndarray, key: np.ndarray, ex: np.ndarray):
        self.y, self.s, self.key, self.ex = y, s, key, ex
        self.keys = sorted(int(k) for k in np.unique(key[key >= 0]))
        self.idx = {k: np.nonzero(key == k)[0] for k in self.keys}
        self.rk = {k: M.Ranker(y[i], s[i]) for k, i in self.idx.items()}

    def exec_counts(self, k: int) -> Tuple[int, int, int]:
        i = self.idx[k]
        ya = self.y[i] == 1
        return int(len(np.unique(self.ex[i][ya]))), int(len(np.unique(self.ex[i][~ya]))), int(len(i))

    def per_stratum(self, w: np.ndarray) -> Dict[int, Tuple[float, float, float, float, float]]:
        out = {}
        for k, i in self.idx.items():
            wi = w[i]
            yi = self.y[i]
            P, N = float((wi * yi).sum()), float((wi * (1 - yi)).sum())
            pi = P / (P + N) if P + N > 0 else NAN
            out[k] = (P, N, self.rk[k].auroc(wi), self.rk[k].auprc(wi), pi)
        return out

    def eligible(self, n_min: int) -> List[int]:
        return [k for k in self.keys if min(self.exec_counts(k)[:2]) >= n_min]


def _average(per: Mapping[int, tuple], equal_keys: Sequence[int]) -> Dict[str, float]:
    na = da = npr = dp = cp = 0.0
    n_pairs = 0
    for P, N, a, p, pi in per.values():
        if P > 0 and N > 0 and not math.isnan(a):
            na += P * N * a
            da += P * N
            npr += P * p
            dp += P
            cp += P * pi
            n_pairs += 1
    eq = [per[k] for k in equal_keys if k in per and per[k][0] > 0 and per[k][1] > 0]
    mean = lambda v: float(np.mean(v)) if v else NAN
    return {'auroc_pairs': na / da if da > 0 else NAN, 'auprc_positives': npr / dp if dp > 0 else NAN,
            'chance_auprc_positives': cp / dp if dp > 0 else NAN, 'n_strata_pairs': n_pairs,
            'auroc_equal': mean([e[2] for e in eq]), 'auprc_equal': mean([e[3] for e in eq]),
            'chance_auprc_equal': mean([e[4] for e in eq]), 'n_strata_equal': len(eq)}


def _bin_of(values: np.ndarray, edges: Sequence[int]) -> np.ndarray:
    return np.searchsorted(np.asarray(edges, np.float64), np.asarray(values, np.float64), side='right') - 1


def _bin_label(edges: Sequence[int], b: int) -> list:
    return [int(edges[b]), int(edges[b + 1]) if b + 1 < len(edges) else None]


def matched_opportunity_rows(tab: InstanceTable, rows: np.ndarray, keys: np.ndarray
                             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Execution rows of the matched-opportunity construction.  ``rows`` index landmark instances
    (one per at-risk execution and landmark), ``keys`` their landmark.  For every landmark k and
    every execution x at risk at k: (execution index x, k, m_k(x) = max_{t <= c_k(x)} s_t(x),
    max over ALL eligible cutoffs of x), sorted by landmark, then execution."""
    n_ex = tab.n_exec
    smax_all = np.full(n_ex, -np.inf)
    np.maximum.at(smax_all, tab.inst_ex, tab.score)
    mex, mk, ms, mall = [], [], [], []
    for k in sorted(int(v) for v in np.unique(keys)):
        r = rows[keys == k]
        ck = np.full(n_ex, -1, np.int64)
        ck[tab.inst_ex[r]] = tab.cutoff[r]
        lim = ck[tab.inst_ex]
        elig = (lim >= 0) & (tab.cutoff <= lim)
        smax = np.full(n_ex, -np.inf)
        np.maximum.at(smax, tab.inst_ex[elig], tab.score[elig])
        exk = np.sort(tab.inst_ex[r])
        mex.append(exk)
        mk.append(np.full(len(exk), k, np.int64))
        ms.append(smax[exk])
        mall.append(smax_all[exk])
    cat = lambda v, dt: np.concatenate(v) if v else np.zeros(0, dt)
    return (cat(mex, np.int64), cat(mk, np.int64), np.clip(cat(ms, np.float64), -1e300, 1e300),
            np.clip(cat(mall, np.float64), -1e300, 1e300))


def _within_bin_exec_weights(inst_ex: np.ndarray, key: np.ndarray, n_exec: int) -> np.ndarray:
    """1 / #(instances of the same execution in the same stratum) (0 for unkeyed rows)."""
    w = np.zeros(len(key))
    m = key >= 0
    code = key[m].astype(np.int64) * max(n_exec, 1) + inst_ex[m]
    _, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
    w[m] = 1.0 / cnt[inv]
    return w


# ----------------------------------------------------------------------------------------- prepared
class _Prepared:
    """Landmark rows, matched-opportunity rows and position bins of one scope table and one score vector."""

    def __init__(self, tab: InstanceTable, cfg: LandmarkConfig, level: str = 'event'):
        self.tab, self.cfg, self.level = tab, cfg, level
        n_ex = tab.n_exec
        self.y_ex = tab.ex_label()
        self.lm: Dict[str, dict] = {}
        fams = [('handoff_landmarks', np.where((tab.handoff_index >= 1) & (tab.handoff_index <= cfg.handoff_k),
                                               tab.handoff_index, -1))]
        if level == 'event':
            fams.append(('event_landmarks', np.where(np.isin(tab.cutoff, np.asarray(cfg.event_positions, np.int64)),
                                                     tab.cutoff, -1)))
        for name, key in fams:
            rows = np.nonzero(key >= 0)[0]
            st = _Strata(tab.y[rows], tab.score[rows], key[rows], tab.inst_ex[rows])
            # matched opportunity: max score over the execution's cutoffs <= its landmark cutoff
            mex_, mk_, ms_, mall_ = matched_opportunity_rows(tab, rows, key[rows])
            my_ = self.y_ex[mex_]
            mt = _Strata(my_, ms_, mk_, mex_)
            mt_all = _Strata(my_, mall_, mk_, mex_)
            self.lm[name] = {'rows': rows, 'st': st, 'eq': st.eligible(cfg.min_executions),
                             'm_ex': mex_, 'mt': mt, 'mt_all': mt_all, 'm_score': ms_,
                             'm_eq': mt.eligible(cfg.min_executions)}
        self.pos: Dict[str, dict] = {}
        for name, vals, edges in (('event_index', tab.cutoff, cfg.position_bins),
                                  ('handoffs_seen', tab.handoffs_seen, cfg.handoff_bins)):
            key = _bin_of(vals, edges)
            st = _Strata(tab.y, tab.score, key, tab.inst_ex)
            self.pos[name] = {'edges': tuple(edges), 'key': key, 'st': st,
                              'w_eb': _within_bin_exec_weights(tab.inst_ex, key, n_ex),
                              'eq': st.eligible(cfg.min_executions)}

    # summary statistics used for CIs and paired comparisons
    def stats(self, mi: np.ndarray, me: np.ndarray) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for name, d in self.lm.items():
            a = _average(d['st'].per_stratum(mi[d['rows']]), d['eq'])
            out[f'{name}.auroc_pairs'] = a['auroc_pairs']
            out[f'{name}.auprc_positives'] = a['auprc_positives']
            out[f'{name}.auroc_equal'] = a['auroc_equal']
            b = _average(d['mt'].per_stratum(me[d['m_ex']]), d['m_eq'])
            out[f'{name}.matched_opportunity.exec_auroc_pairs'] = b['auroc_pairs']
        for name, d in self.pos.items():
            a = _average(d['st'].per_stratum(d['w_eb'] * mi), d['eq'])
            out[f'position_stratified.{name}.exec_balanced.auroc_pairs'] = a['auroc_pairs']
            out[f'position_stratified.{name}.exec_balanced.auprc_positives'] = a['auprc_positives']
        return out


# ----------------------------------------------------------------------------------------- report
def _landmark_block(p: _Prepared, name: str, threshold: float) -> dict:
    d = p.lm[name]
    tab, st, rows, n_min = p.tab, d['st'], d['rows'], p.cfg.min_executions
    ones = np.ones(len(rows))
    per = st.per_stratum(ones)
    s_rows = tab.score[rows]
    out_rows = []
    for k in st.keys:
        na, nn, nr = st.exec_counts(k)
        r = {'landmark': k, 'n_alarmed_executions': na, 'n_negative_executions': nn,
             'meets_min_sample': bool(na >= n_min and nn >= n_min)}
        if r['meets_min_sample']:
            i = st.idx[k]
            yk, sk = st.y[i], s_rows[i]
            tm = M.threshold_metrics(yk, sk, threshold)
            r.update({'auroc': per[k][2], 'auprc': per[k][3], 'prevalence': per[k][4],
                      'chance_auprc_simulated': M.simulated_chance_auprc(na, nn, 200),
                      'recall_at_threshold': tm['recall'], 'false_alert_rate_at_threshold': tm['false_alert_rate']})
        out_rows.append(r)
    mt, mt_all = d['mt'], d['mt_all']
    mper = mt.per_stratum(np.ones(len(d['m_ex'])))
    aper = mt_all.per_stratum(np.ones(len(d['m_ex'])))
    m_rows = []
    for k in mt.keys:
        na, nn, _ = mt.exec_counts(k)
        r = {'landmark': k, 'n_alarmed_executions': na, 'n_negative_executions': nn,
             'meets_min_sample': bool(na >= n_min and nn >= n_min)}
        if r['meets_min_sample']:
            i = mt.idx[k]
            alert = d['m_score'][i] >= threshold
            yk = mt.y[i]
            r.update({'exec_auroc_max_upto_landmark': mper[k][2], 'exec_auprc_max_upto_landmark': mper[k][3],
                      'prevalence': mper[k][4], 'chance_auprc_simulated': M.simulated_chance_auprc(na, nn, 200),
                      'early_warning_recall_upto_landmark': float(alert[yk == 1].mean()) if (yk == 1).any() else NAN,
                      'false_alert_rate_upto_landmark': float(alert[yk == 0].mean()) if (yk == 0).any() else NAN,
                      'exec_auroc_max_all_cutoffs_same_executions': aper[k][2]})
        m_rows.append(r)
    return {'per_landmark': out_rows, 'stratified': _average(per, d['eq']),
            'matched_opportunity': {'per_landmark': m_rows, 'stratified': _average(mper, d['m_eq']),
                                    'stratified_unmatched_max_all_cutoffs': _average(aper, d['m_eq'])}}


def _position_block(p: _Prepared, name: str) -> dict:
    d = p.pos[name]
    st, edges, n_min = d['st'], d['edges'], p.cfg.min_executions
    per_eb = st.per_stratum(d['w_eb'])
    per_pf = st.per_stratum(np.ones(len(p.tab)))
    rows = []
    for b in st.keys:
        na, nn, nr = st.exec_counts(b)
        r = {'bin': _bin_label(edges, b), 'n_instances': nr, 'n_alarmed_executions': na, 'n_negative_executions': nn,
             'meets_min_sample': bool(na >= n_min and nn >= n_min)}
        if r['meets_min_sample']:
            r['exec_balanced'] = {'auroc': per_eb[b][2], 'auprc': per_eb[b][3], 'prevalence': per_eb[b][4]}
            r['prefix'] = {'auroc': per_pf[b][2], 'auprc': per_pf[b][3], 'prevalence': per_pf[b][4]}
        rows.append(r)
    return {'edges': list(edges), 'per_bin': rows, 'exec_balanced': _average(per_eb, d['eq']),
            'prefix': _average(per_pf, d['eq'])}


def _summary(x: np.ndarray) -> dict:
    if not len(x):
        return {'n': 0}
    q = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {'n': int(len(x)), 'mean': float(x.mean()), 'p10': float(q[0]), 'p25': float(q[1]), 'median': float(q[2]),
            'p75': float(q[3]), 'p90': float(q[4]), 'max': float(x.max())}


def opportunities(tab: InstanceTable, cfg: LandmarkConfig) -> dict:
    """Unequal prediction opportunities: per-execution eligible instances by label, at-risk counts per handoff
    landmark, and the mean cutoff of each class under both weightings (the truncation signature)."""
    y_ex = tab.ex_label()
    n_inst = np.bincount(tab.inst_ex, minlength=tab.n_exec).astype(np.float64)
    n_hand = np.bincount(tab.inst_ex, weights=tab.handoff.astype(np.float64), minlength=tab.n_exec)
    out = {}
    for lab, v in (('alarm', 1), ('negative', 0)):
        m = y_ex == v
        im = tab.y == v
        out[lab] = {'n_executions': int(m.sum()), 'eligible_instances_per_execution': _summary(n_inst[m]),
                    'eligible_handoff_cutoffs_per_execution': _summary(n_hand[m]),
                    'mean_cutoff_prefix_weighting': float(tab.cutoff[im].mean()) if im.any() else NAN,
                    'mean_cutoff_exec_balanced_weighting':
                        float((tab.w_bal[im] * tab.cutoff[im]).sum() / tab.w_bal[im].sum()) if im.any() else NAN}
    risk = []
    for k in range(1, cfg.handoff_k + 1):
        r = tab.handoff_index == k
        exk = tab.inst_ex[r]
        risk.append({'landmark': k, 'alarm': int((y_ex[exk] == 1).sum()), 'negative': int((y_ex[exk] == 0).sum())})
    out['at_risk_by_handoff_landmark'] = risk
    return out


def position_sensitivity(tab: InstanceTable, threshold: float, cfg: Optional[LandmarkConfig] = None, *,
                         n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED, with_ci: bool = True,
                         level: str = 'event') -> dict:
    """All prefix-position sensitivities of one scope table (see the module docstring)."""
    cfg = cfg or LandmarkConfig()
    out: dict = {'config': cfg.to_dict(), 'level': level, 'threshold': threshold,
                 'n_instances': int(len(tab)), 'n_executions': int(tab.n_exec)}
    if len(tab) == 0:
        return out
    p = _Prepared(tab, cfg, level)
    for name in p.lm:
        out[name] = _landmark_block(p, name, threshold)
    if level != 'event':
        out['event_landmarks'] = {'skipped': 'event landmarks need every cutoff (event-level instances)'}
    out['position_stratified'] = {name: _position_block(p, name) for name in p.pos}
    out['opportunities'] = opportunities(tab, cfg)
    if with_ci:
        counts = cluster_counts(len(tab.groups), n_boot, seed)
        out['ci'] = bootstrap_many(tab, p.stats, counts=counts)
    if cfg.probe:
        out['position_probe'] = position_probe(tab, cfg, level)
    return out


def position_probe(tab: InstanceTable, cfg: LandmarkConfig, level: str = 'event') -> dict:
    """Parameter-free position scores (-t, -h(t)): pooled vs position-matched metrics, point estimates."""
    out = {}
    for name, sc in (('neg_event_index', -tab.cutoff.astype(np.float64)),
                     ('neg_handoffs_seen', -tab.handoffs_seen.astype(np.float64))):
        t2 = dataclasses.replace(tab, score=sc)
        p = _Prepared(t2, cfg, level)
        st = p.stats(np.ones(len(t2)), np.ones(t2.n_exec))
        out[name] = {'pooled': {'prefix': M.ranking_metrics(t2.y, sc), 'exec_balanced': M.ranking_metrics(t2.y, sc, t2.w_bal)},
                     'sensitivities': st}
    return out


def compare_position_sensitivity(ta: InstanceTable, tb: InstanceTable, cfg: Optional[LandmarkConfig] = None, *,
                                 n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED, level: str = 'event',
                                 ci_level: float = 0.95) -> dict:
    """Paired cluster bootstrap of (A - B) for every summary statistic of :meth:`_Prepared.stats`; ``ta`` and
    ``tb`` hold the same instances with the two methods' scores."""
    cfg = cfg or LandmarkConfig()
    if len(ta) != len(tb) or not ((ta.uid == tb.uid).all() and (ta.cutoff == tb.cutoff).all()):
        raise ValueError('paired landmark comparison needs identical instances')
    if len(ta) == 0:
        return {}
    pa, pb = _Prepared(ta, cfg, level), _Prepared(tb, cfg, level)
    counts = cluster_counts(len(ta.groups), n_boot, seed)
    ex_gi = _ex_group_index(ta)
    one_i, one_e = np.ones(len(ta)), np.ones(ta.n_exec)
    a0, b0 = pa.stats(one_i, one_e), pb.stats(one_i, one_e)
    d = {k: np.full(len(counts), np.nan) for k in a0}
    for r, c in enumerate(counts):
        mi, me = c[ta.inst_group].astype(np.float64), c[ex_gi].astype(np.float64)
        sa, sb = pa.stats(mi, me), pb.stats(mi, me)
        for k in d:
            d[k][r] = sa[k] - sb[k]
    out = {}
    for k in a0:
        dd = d[k][~np.isnan(d[k])]
        out[k] = {'a': a0[k], 'b': b0[k], 'difference': a0[k] - b0[k], 'ci': _ci(d[k], ci_level),
                  'p_two_sided': float(min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))) if len(dd) else NAN,
                  'n_boot': int(len(counts)), 'n_defined': int(len(dd)), 'level': ci_level}
    return out

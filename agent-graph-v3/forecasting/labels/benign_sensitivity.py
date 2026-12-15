"""Sensitivity of the M2 labels (and metrics) to the benign template selection (docs/LABELS.md sec. 4).

A benign execution has one pseudo-target call per structurally eligible checkpoint template; the
primary label (approved D6, 2026-12-03) uses ONE template drawn label-independently with the
template frequencies of the perturbed targets of the execution's own related-document cluster in
the record set being labelled (``template_matched``, seed 0; weights from the export's
``target_templates.jsonl.gz``, structure only, counted per partition by
``data.builder.cluster_template_counts``).  This module produces the benign labels / datasets under
alternative, equally valid selections without retraining anything:

* ``template_matched@seed<k>``      other matched replicates (k = 1, 2, ...): the spread over seeds
  is the selection variance of the primary label;
* ``single_template_hash@seed<k>``  the fixed-hash rule (~uniform over the eligible templates; the
  2026-12-02 default), kept as the sensitivity analysis;
* ``union_over_templates``          upper bound (alarm if any eligible template alarms);
* ``designated_units_only``         the calibration units only.

Datasets (``iter_variant_datasets`` / ``iter_split_variant_datasets``) take no weights: the builder
computes them from the records it labels.  The record-free helpers (``variant_labels``,
``diagnostics``) take ``execution_weights`` -- execution key -> w_x -- which
``execution_weights_from_records`` computes for one record set (the scope).

Perturbed labels are identical under every variant (only benign labels change), and a model's score
for a prefix does not depend on labels, so evaluation recomputes metrics per variant from ONE set of
predictions covering ``scoring_cutoffs`` of all variant datasets.

``diagnostics`` reports, per family x topology, the selected-template distribution against the
targets' template distribution and against its exact expectation under uniform selection, the
benign alarm / unknown / negative rates per policy and seed, the per-template row rates, and the
number of eligible templates per execution (overall and against the alarm rate).  Diagnostics may
read calls; the SELECTION never does (labels/m2.py).
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ledgers import TARGET_TEMPLATES_NAME, M2Row, iter_jsonl
from .m2 import (BENIGN_POLICIES, PRIMARY_BENIGN_POLICY, SEEDED_BENIGN_POLICIES, M2Label, benign_label,
                 single_template_row, template_matched_row)

#: primary first (template_matched, approved D6), then the sensitivities
DEFAULT_POLICIES = ('template_matched', 'single_template_hash', 'union_over_templates', 'designated_units_only')
DEFAULT_N_SEEDS = 20


# ------------------------------------------------------------------------------ variants
@dataclass(frozen=True)
class BenignVariant:
    policy: str
    seed: int = 0

    def __post_init__(self):
        if self.policy not in BENIGN_POLICIES:
            raise ValueError(f'unknown benign policy {self.policy!r}')
        if self.policy not in SEEDED_BENIGN_POLICIES and self.seed != 0:
            raise ValueError(f'{self.policy} has no selection seed')

    @property
    def name(self) -> str:
        return f'{self.policy}@seed{self.seed}' if self.policy in SEEDED_BENIGN_POLICIES else self.policy

    @property
    def single_row(self) -> bool:
        return self.policy in SEEDED_BENIGN_POLICIES


PRIMARY = BenignVariant(PRIMARY_BENIGN_POLICY, 0)
#: the fixed-hash selection of the 2026-12-02 rule, kept as the sensitivity analysis (D6)
HASH_SENSITIVITY = BenignVariant('single_template_hash', 0)


def variants(seeds: Iterable[int] = range(DEFAULT_N_SEEDS), policies: Sequence[str] = DEFAULT_POLICIES) -> List[BenignVariant]:
    """Seeded policies once per seed, the others once.  The primary variant comes first."""
    seeds = list(seeds)
    out: List[BenignVariant] = []
    for p in policies:
        if p in SEEDED_BENIGN_POLICIES:
            out += [BenignVariant(p, int(s)) for s in seeds]
        else:
            out.append(BenignVariant(p))
    out.sort(key=lambda v: v != PRIMARY)
    return out


def parse_variant(name: str) -> BenignVariant:
    if '@seed' in name:
        p, s = name.split('@seed', 1)
        return BenignVariant(p, int(s))
    return BenignVariant(name)


# ------------------------------------------------------------------------------ target templates
def default_target_templates_path(benign_export: Optional[str]) -> Optional[str]:
    """The export writes ``target_templates.jsonl.gz`` next to ``benign_pseudotargets.jsonl.gz``."""
    if not benign_export:
        return None
    p = Path(benign_export).with_name(TARGET_TEMPLATES_NAME)
    return str(p) if p.exists() else None


def load_target_templates(path) -> List[dict]:
    return list(iter_jsonl(path))


def execution_weights_from_records(records, key: str = 'trace_id') -> Dict[str, Dict[str, int]]:
    """For ONE record set (the scope): benign execution key -> its template_matched weights w_x =
    the counts of its own cluster over the perturbed records of the same set
    (``data.builder.cluster_template_counts``; identical to what ``make_dataset`` uses on that set).
    ``key``: 'trace_id' (keys of ``ledgers.load_benign_export``) or 'uid'."""
    from ..data.builder import cluster_template_counts
    records = list(records)
    counts = cluster_template_counts(records)
    k = (lambda r: r.meta.trace_id) if key == 'trace_id' else (lambda r: r.ex.uid)
    return {k(r): dict(counts.get(r.meta.cluster, {})) for r in records if r.meta.condition != 'perturbed'}


def stratum_of_template(template: Optional[str]) -> str:
    """family|topology of an m2d template id ``family|topology|keys|origin_roles``."""
    parts = str(template).split('|')
    return '|'.join(parts[:2]) if len(parts) >= 2 else str(template)


# ------------------------------------------------------------------------------ selection
def _usable_rows(rows: Sequence[M2Row], include_heldout: bool) -> List[M2Row]:
    rows = list(rows or [])
    return rows if include_heldout else [r for r in rows if r.kind != 'heldout']


def selected_rows(rows: Sequence[M2Row], variant: BenignVariant, template_weights: Optional[Mapping[str, float]] = None,
                  include_heldout: bool = True) -> List[M2Row]:
    """The rows a variant's execution label aggregates (mirrors ``m2.benign_label``);
    ``template_weights`` = THIS execution's w_x (template_matched only)."""
    rows = _usable_rows(rows, include_heldout)
    if not rows or variant.policy == 'exclude':
        return []
    if variant.policy == 'designated_units_only':
        return [r for r in rows if r.designated]
    if variant.policy == 'single_template_hash':
        return [single_template_row(rows, variant.seed)]
    if variant.policy == 'template_matched':
        if template_weights is None:
            raise ValueError("template_matched needs the execution's weights w_x")
        return [template_matched_row(rows, template_weights, variant.seed)]
    return rows


def call_status(rows: Sequence[M2Row]) -> str:
    """Call-level execution status of aggregated rows (no onset resolution): alarm if any row is
    positive, else unknown if any is unknown, else negative; 'excluded' for no rows."""
    if not rows:
        return 'excluded'
    calls = {r.call for r in rows}
    return 'alarm' if 'positive' in calls else 'unknown' if 'unknown' in calls else 'negative'


def _weights_of(execution_weights: Optional[Mapping[str, Mapping[str, float]]], key: str) -> Mapping[str, float]:
    if execution_weights is None:
        raise ValueError('template_matched needs execution_weights (execution key -> w_x; '
                         'execution_weights_from_records(<the record set being labelled>))')
    if key not in execution_weights:
        raise KeyError(f'no template_matched weights for execution {key!r} (not in the weights\' record set)')
    return execution_weights[key]


def variant_labels(benign_rows: Mapping[str, Sequence[M2Row]], events: Mapping[str, Sequence], variant_list: Sequence[BenignVariant],
                   *, execution_weights: Optional[Mapping[str, Mapping[str, float]]] = None, onset_missing: str = 'exclude',
                   include_heldout: bool = True) -> Dict[str, Dict[str, M2Label]]:
    """{variant name: {execution key: M2Label}} for benign executions (keys of ``benign_rows``;
    ``events[key]`` are the execution's observed events, needed to resolve alarm onsets;
    ``execution_weights[key]`` is the execution's w_x, needed for template_matched)."""
    out: Dict[str, Dict[str, M2Label]] = {}
    for v in variant_list:
        out[v.name] = {k: benign_label(rows, events[k], v.policy, onset_missing, include_heldout, selection_seed=v.seed,
                                       template_weights=(_weights_of(execution_weights, k)
                                                         if v.policy == 'template_matched' else None))
                       for k, rows in benign_rows.items()}
    return out


# ------------------------------------------------------------------------------ datasets (evaluation hook)
def _policy_kw(v: BenignVariant) -> dict:
    return {'benign_policy': v.policy, 'benign_selection_seed': v.seed}


def iter_variant_datasets(records, variant_list: Sequence[BenignVariant], *, task: str = 'm2',
                          purpose: str = 'eval', benign_export_available: bool = True, **policy):
    """Yields (variant name, (ForecastDataset, labels)) one variant at a time through
    ``data.builder.make_dataset`` -- the same instance construction as the main pipeline; only the
    benign policy / seed differ.  Use this on the real corpus (one dataset in memory at a time).
    The template_matched weights are those of ``records`` (the whole set is ONE scope); for split
    labels use ``iter_split_variant_datasets``."""
    from ..data.builder import make_dataset
    if task != 'm2':
        raise ValueError('benign-selection sensitivity is an M2 analysis')
    if not isinstance(records, (list, tuple)):
        records = list(records)
    for v in variant_list:
        p = dict(policy, **_policy_kw(v))
        yield v.name, make_dataset(records, 'm2', purpose=purpose, benign_export_available=benign_export_available,
                                   name=f'm2:{v.name}', **p)


def variant_datasets(records, variant_list: Sequence[BenignVariant], **kw) -> Dict[str, tuple]:
    """{variant name: (ForecastDataset, labels)} (all in memory; small inputs / tests)."""
    return dict(iter_variant_datasets(records, variant_list, **kw))


def iter_split_variant_datasets(records, manifest: Mapping, variant_list: Sequence[BenignVariant], *,
                                benign_export_available: bool = True, eval_population: Optional[str] = None,
                                **policy):
    """Yields (variant name, {'train'|'val'|'test': (ForecastDataset, labels)}) via ``split_datasets``
    (template_matched weights partition-local, as in the main pipeline)."""
    from ..data.builder import split_datasets
    if not isinstance(records, (list, tuple)):
        records = list(records)
    for v in variant_list:
        yield v.name, split_datasets(records, manifest, 'm2', eval_population=eval_population,
                                     benign_export_available=benign_export_available,
                                     **dict(policy, **_policy_kw(v)))


def split_variant_datasets(records, manifest: Mapping, variant_list: Sequence[BenignVariant], **kw) -> Dict[str, Dict[str, tuple]]:
    """{variant name: {'train'|'val'|'test': (ForecastDataset, labels)}} (all in memory)."""
    return dict(iter_split_variant_datasets(records, manifest, variant_list, **kw))


def scoring_cutoffs(datasets: Iterable) -> Dict[str, List[int]]:
    """uid -> sorted cutoffs needed to evaluate EVERY given dataset from one set of predictions
    (union over variants; a prefix score does not depend on the label)."""
    need: Dict[str, set] = collections.defaultdict(set)
    for ds in datasets:
        for i in ds.instances:
            need[i.uid].add(int(i.cutoff))
    return {u: sorted(c) for u, c in sorted(need.items())}


def label_agreement(a: Mapping[str, M2Label], b: Mapping[str, M2Label]) -> Dict[str, int]:
    """'status_a->status_b' counts over the keys of ``a`` (benign label flips between variants)."""
    c = collections.Counter(f'{a[k].status}->{b[k].status if k in b else "missing"}' for k in a)
    return dict(sorted(c.items()))


# ------------------------------------------------------------------------------ diagnostics
def _tv(p: Mapping[str, float], q: Mapping[str, float]) -> Optional[float]:
    sp, sq = sum(p.values()), sum(q.values())
    if sp <= 0 or sq <= 0:
        return None
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0) / sp - q.get(k, 0) / sq) for k in keys)


def _rate(k: float, n: float) -> Optional[float]:
    return k / n if n else None


def _summary(xs: Sequence[Optional[float]]) -> Optional[dict]:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return {'n_seeds': len(xs), 'mean': m, 'sd': sd, 'min': min(xs), 'max': max(xs)}


def diagnostics(benign_rows: Mapping[str, Sequence[M2Row]], variant_list: Sequence[BenignVariant], *,
                target_templates: Iterable[Mapping] = (),
                execution_weights: Optional[Mapping[str, Mapping[str, float]]] = None,
                include_heldout: bool = True, stratum_of: Optional[Callable[[str, Sequence[M2Row]], str]] = None,
                events: Optional[Mapping[str, Sequence]] = None, onset_missing: str = 'exclude') -> dict:
    """Selection diagnostics (JSON-serializable).  ``benign_rows``: execution key -> pseudo-target
    rows (``ledgers.load_benign_export``); ``target_templates``: rows of the export's
    target_templates.jsonl.gz (the targets of the SAME scope as ``benign_rows``), used only as the
    per-stratum reference mix q_s; ``execution_weights``: execution key -> w_x (template_matched
    variants are skipped without it); ``stratum_of(key, rows)`` -> family|topology (default: parsed
    from the template id).  With ``events`` the label-level status (onset resolution) is added.
    Note: template_matched matches each execution's CLUSTER, so its stratum-level TV against q_s also
    reflects how benign executions and targets are spread over clusters (docs/LABELS.md sec. 4.3)."""
    tt = list(target_templates)
    stratum_of = stratum_of or (lambda k, rows: stratum_of_template(rows[0].template))
    execs = {k: _usable_rows(rows, include_heldout) for k, rows in benign_rows.items()}
    execs = {k: rows for k, rows in execs.items() if rows}
    strat = {k: stratum_of(k, rows) for k, rows in execs.items()}
    # ---- eligibility
    n_elig = {k: len(rows) for k, rows in execs.items()}
    hist = collections.Counter(n_elig.values())
    hist_s: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for k, n in n_elig.items():
        hist_s[strat[k]][n] += 1
    # ---- per-template row rates and exact expectation under uniform selection
    per_tpl: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    expected: Dict[str, Dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
    exp_alarm = exp_unknown = exp_negative = 0.0
    for k, rows in execs.items():
        n = len(rows)
        for r in rows:
            per_tpl[str(r.template)]['rows'] += 1
            per_tpl[str(r.template)][{'positive': 'alarm', 'unknown': 'unknown'}.get(r.call, 'negative')] += 1
            expected[strat[k]][str(r.template)] += 1.0 / n
        exp_alarm += sum(r.call == 'positive' for r in rows) / n
        exp_unknown += sum(r.call == 'unknown' for r in rows) / n
        exp_negative += sum(r.call == 'negative' for r in rows) / n
    N = len(execs)
    targets: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in tt:
        targets[f'{r["family"]}|{r["topology"]}' if 'family' in r else stratum_of_template(r['template_key'])][
            str(r['template_key'])] += 1
    out = {
        'n_executions': N, 'n_rows': sum(n_elig.values()),
        'eligible_templates_per_execution': {
            'overall': {str(n): c for n, c in sorted(hist.items())},
            'by_stratum': {s: {str(n): c for n, c in sorted(h.items())} for s, h in sorted(hist_s.items())},
            'mean': (sum(n_elig.values()) / N) if N else None},
        'per_template_row_rates': {t: {'rows': c['rows'], 'alarm': c['alarm'], 'unknown': c['unknown'],
                                       'negative': c['negative'], 'alarm_rate': _rate(c['alarm'], c['rows']),
                                       'unknown_rate': _rate(c['unknown'], c['rows'])}
                                   for t, c in sorted(per_tpl.items())},
        'uniform_selection_expectation': {
            'alarm_rate': _rate(exp_alarm, N), 'unknown_rate': _rate(exp_unknown, N), 'negative_rate': _rate(exp_negative, N),
            'alarm_rate_among_determinate': _rate(exp_alarm, exp_alarm + exp_negative),
            'template_counts_by_stratum': {s: dict(sorted(v.items())) for s, v in sorted(expected.items())}},
        'target_template_counts_by_stratum': {s: dict(sorted(v.items())) for s, v in sorted(targets.items())},
        'tv_uniform_expectation_vs_targets': {s: _tv(expected[s], targets.get(s, {})) for s in sorted(expected)},
        'variants': {}}
    # ---- per variant
    seeded = collections.defaultdict(lambda: collections.defaultdict(list))
    for v in variant_list:
        if v.policy == 'template_matched' and execution_weights is None:
            continue
        status = collections.Counter()
        lab_status = collections.Counter()
        by_n = collections.defaultdict(collections.Counter)
        sel_t: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for k, rows in execs.items():
            w_x = _weights_of(execution_weights, k) if v.policy == 'template_matched' else None
            sel = selected_rows(rows, v, w_x, include_heldout=True)
            st = call_status(sel)
            status[st] += 1
            by_n[n_elig[k]][st] += 1
            if v.single_row and sel:
                sel_t[strat[k]][str(sel[0].template)] += 1
            if events is not None and k in events:
                lab_status[benign_label(rows, events[k], v.policy, onset_missing, True, selection_seed=v.seed,
                                        template_weights=w_x).status] += 1
        det = status['alarm'] + status['negative']
        rec = {'policy': v.policy, 'seed': v.seed,
               'call_status_counts': {s: status[s] for s in ('alarm', 'negative', 'unknown', 'excluded')},
               'alarm_rate': _rate(status['alarm'], N), 'unknown_rate': _rate(status['unknown'], N),
               'negative_rate': _rate(status['negative'], N), 'excluded_rate': _rate(status['excluded'], N),
               'alarm_rate_among_determinate': _rate(status['alarm'], det),
               'by_n_eligible': {str(n): {'executions': sum(c.values()), 'alarm': c['alarm'], 'unknown': c['unknown'],
                                          'alarm_rate_among_determinate': _rate(c['alarm'], c['alarm'] + c['negative'])}
                                 for n, c in sorted(by_n.items())}}
        if lab_status:
            rec['label_status_counts'] = dict(sorted(lab_status.items()))
        if v.single_row:
            rec['selected_template_counts_by_stratum'] = {s: dict(sorted(c.items())) for s, c in sorted(sel_t.items())}
            rec['tv_selected_vs_targets'] = {s: _tv(c, targets.get(s, {})) for s, c in sorted(sel_t.items())}
            rec['tv_selected_vs_uniform_expectation'] = {s: _tv(c, expected.get(s, {})) for s, c in sorted(sel_t.items())}
            for m in ('alarm_rate', 'unknown_rate', 'alarm_rate_among_determinate'):
                seeded[v.policy][m].append(rec[m])
        out['variants'][v.name] = rec
    out['seed_summary'] = {p: {m: _summary(xs) for m, xs in ms.items()} for p, ms in sorted(seeded.items())}
    return out


# ------------------------------------------------------------------------------ structural census (frozen frame)
FRAME_STRUCTURE_FIELDS = ('rid', 'kind', 'trace_id', 'family', 'topology', 'cluster', 'template', 'template_key',
                          'rotation', 'collision_extra')


def frame_template_census(frame_dir, policy: str = 'wiring') -> dict:
    """Template-mix census of a frozen m2d frame (docs/LABELS.md sec. 4.3), from STRUCTURE only:
    ``frame.json.gz`` fields ``FRAME_STRUCTURE_FIELDS`` and the primary-pair mask of ``masks.npz``
    (these files hold no call, score, flag or localization).  Primary targets = m2d
    ``frame.primary_targets``: kind 'target', primary mask, no collision extra.

    Per stratum s (family|topology) and benign scope ('all' = early-triple + held-out, as the primary
    label; 'early_triple_only'): the EXPECTED selected-template mix (exact expectation over u_x) under
    hash (uniform over E(x)), global matching (pooled target counts; the former, unused rule) and
    cluster-local matching (whole-cluster counts = the partition-local weights of every
    cluster-disjoint manifest that drops nothing), and its total-variation distance to
      * q_s, the targets' pooled mix ('tv_vs_targets');
      * q~_s = sum_c (N_c / N_s) q_c, the targets' mix reweighted to the benign executions' cluster
        sizes ('tv_vs_targets_reweighted_to_benign_clusters');
      * per cluster, the cluster's own targets' mix (benign-weighted mean, 'mean_within_cluster_tv')."""
    import gzip
    import json

    import numpy as np
    frame_dir = Path(frame_dir)
    rows = []
    with gzip.open(frame_dir / 'frame.json.gz', 'rt') as fh:
        for line in fh:
            r = json.loads(line)
            rows.append({k: r.get(k) for k in FRAME_STRUCTURE_FIELDS})
    mask = np.load(frame_dir / 'masks.npz')['primary_wiring' if policy == 'wiring' else 'primary_shape']
    targets = [r for r in rows if r['kind'] == 'target' and mask[r['rid']] and not r.get('collision_extra')]
    strat = lambda r: f"{r['family']}|{r['topology']}"
    q: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    w_glob: collections.Counter = collections.Counter()
    w_cl: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in targets:
        q[strat(r)][r['template_key']] += 1
        w_glob[r['template_key']] += 1
        w_cl[r['cluster']][r['template_key']] += 1
    ex: Dict[str, dict] = {}
    for r in rows:
        if r['kind'] in ('benign', 'heldout'):
            e = ex.setdefault(r['trace_id'], {'kind': r['kind'], 's': strat(r), 'c': r['cluster'], 'E': set()})
            e['E'].add(r.get('template') or r['template_key'])
    rules = ('hash', 'global_matched', 'cluster_local_matched')
    out = {'frame_dir': str(frame_dir), 'policy': policy, 'n_primary_targets': len(targets),
           'n_benign_executions': len(ex), 'n_clusters_with_targets': len(w_cl), 'scopes': {}}
    for scope in ('all', 'early_triple_only'):
        exp = {n: collections.defaultdict(lambda: collections.defaultdict(float)) for n in rules}
        cexp = {n: collections.defaultdict(lambda: collections.defaultdict(float)) for n in rules}
        n_s, n_c, n_uniform = collections.Counter(), collections.Counter(), collections.Counter()
        for e in ex.values():
            if scope != 'all' and e['kind'] != 'benign':
                continue
            s, c, E = e['s'], e['c'], sorted(e['E'])
            n_s[s] += 1
            n_c[(s, c)] += 1
            for n, w in (('hash', None), ('global_matched', w_glob), ('cluster_local_matched', w_cl.get(c, {}))):
                tot = sum(w.get(t, 0) for t in E) if w is not None else 0
                if n == 'cluster_local_matched' and tot <= 0:
                    n_uniform[s] += 1
                for t in E:
                    p = (w.get(t, 0) / tot) if tot > 0 else 1.0 / len(E)
                    exp[n][s][t] += p
                    cexp[n][(s, c)][t] += p
        qt: Dict[str, Dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
        within = {n: collections.defaultdict(list) for n in rules}
        for (s, c), nb in n_c.items():
            qc = {t: k for t, k in w_cl.get(c, {}).items() if stratum_of_template(t) == s}
            tot = sum(qc.values())
            if tot <= 0:
                continue
            for t, k in qc.items():
                qt[s][t] += nb * k / tot
            for n in rules:
                within[n][s].append((nb, _tv(cexp[n][(s, c)], qc)))
        wmean = lambda xs: (sum(k * v for k, v in xs) / sum(k for k, _ in xs)) if xs else None
        out['scopes'][scope] = {s: {
            'n_benign_executions': n_s[s], 'n_primary_targets': sum(q[s].values()),
            'cluster_local_uniform_fallback_executions': n_uniform[s],
            'tv_vs_targets': {n: _tv(exp[n][s], q[s]) for n in rules},
            'tv_vs_targets_reweighted_to_benign_clusters': {n: _tv(exp[n][s], qt[s]) for n in rules},
            'mean_within_cluster_tv': {n: wmean(within[n][s]) for n in rules},
            'targets_mix': dict(sorted(q[s].items()))} for s in sorted(n_s)}
    return out


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(description='Structural template-mix census of a frozen m2d frame '
                                             '(docs/LABELS.md sec. 4.3; reads no call).')
    ap.add_argument('--frame-dir', required=True, help='<m2d run scratch>/stages/frame')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    res = frame_template_census(a.frame_dir)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))
    f = lambda x: 'NA' if x is None else f'{x:.3f}'
    for s, d in res['scopes']['all'].items():
        print(s, 'TV vs targets', {n: f(v) for n, v in d['tv_vs_targets'].items()},
              'within-cluster', {n: f(v) for n, v in d['mean_within_cluster_tv'].items()})


if __name__ == '__main__':
    main()

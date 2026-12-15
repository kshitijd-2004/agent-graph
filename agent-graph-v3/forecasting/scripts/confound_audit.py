"""Confound audit: campaign, wiring and prefix-position structure of the forecasting labels.

    python -m forecasting.scripts.confound_audit [--config ...] [--profile P] [--set k=v ...]
        [--sample N | --all] [--seed S] [--cache DIR] [--split-manifest M.json]
        [--out-dir DIR] [--write-strata [PATH]] [--strata-only] [--probe-stride K]

Model-free, training-free analyses (docs/CONFOUNDS.md).  Instances and labels are built with the
package's own code (``data.builder.make_record`` / ``make_dataset`` under the configured label
policy, ``labels.instances``), so instance definitions are identical to the forecasting task.

  (a) strata        executions, M2 alarm rate and M3 rate by condition x family x topology x
                    campaign x wiring x LEP (full cells, marginals, selected pairs)
  (b) opportunity   eligible instances per execution by label; cutoff position (event index,
                    handoffs so far, relative time; relative position t / E(x) as a DESCRIPTIVE
                    quantity only) for positive vs negative instances
  (c) position      AUROC / AUPRC (prefix and execution-balanced weights) of model-free prefix
                    scores: -t, handoffs so far, elapsed relative time (and their reversals);
                    perturbed-only and combined populations; never a future quantity
  (d) stratum prior score = training-split alarm rate of the instance's stratum (campaign;
                    campaign_month; wiring; campaign x wiring; family x topology): confound references
  (d') oracle diagnostic  the same score for the LEP and the condition stratum
                    (``d_oracle_diagnostic``).  These read EvalMeta.lep / EvalMeta.condition --
                    perturbation identity, which no forecasting model may see.  They are PRIVILEGED
                    ORACLE DIAGNOSTIC CONTROLS, not forecasting methods: never a method row, never a
                    competitor in model comparisons, never selected or tuned (fixed smoothing).  The LEP
                    oracle is constant within an LEP, so its within-LEP AUROC is 0.5 by construction
                    (reported as ``within_lep_auroc_exec``).
  (e) probe         logistic regression on content-free prefix features (features/prefix_features.py)
                    predicting campaign / wiring; AUROC by topology and by handoffs so far; with
                    and without the temporal feature group

Benign executions get no M2 label while ``labels.m2.benign_export`` is unset (the export has not
run): they are excluded from (a)-(d) M2 rows (reason ``benign_export_unavailable``), so the
"combined" population equals the perturbed-only one until the export exists.  They are used by the
probe (e), which needs no label.  M3 is defined for perturbed executions only.

``--write-strata`` writes the strata table used by the campaign split settings
(``scripts/make_splits.py``): one row per execution {trace_id, uid, campaign, campaign_window,
campaign_month, harness, wiring}.  ``--strata-only`` writes it without labels or analyses, reading
each trace once without building the observed view (the light full-corpus path).

Login node: at most ``LOGIN_MAX_TRACES`` traces outside a Slurm job (run niced, single process).
Full corpus: ``slurm/confound_audit.sbatch``.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from forecasting.core.checkpoints import instance_end  # noqa: E402
from forecasting.data import builder as B  # noqa: E402
from forecasting.data import config as C  # noqa: E402
from forecasting.data.index import load_index, make_uid, resolve  # noqa: E402
from forecasting.evaluation.metrics import auprc, auroc, prevalence  # noqa: E402
from forecasting.labels import ledgers as L  # noqa: E402
from forecasting.labels.instances import DEFAULT_END  # noqa: E402
from forecasting.splits import strata as S  # noqa: E402
from forecasting.splits.assign import make_split  # noqa: E402
from forecasting.splits.clusters import company_groups, related_document_clusters  # noqa: E402

LOGIN_MAX_TRACES = 300
KEYS = ('condition', 'task_family', 'topology', 'campaign', 'wiring', 'lep')
PAIRS = (('campaign', 'wiring'), ('campaign', 'condition'), ('wiring', 'condition'), ('campaign', 'wiring', 'condition'),
         ('campaign', 'lep'), ('campaign', 'topology'), ('campaign_month', 'campaign'), ('task_family', 'topology'))
#: confound references (stratum identity is evaluation metadata, but partly observable: probe (e))
PRIOR_STRATA = {'campaign': ('campaign',), 'campaign_month': ('campaign_month',), 'wiring': ('wiring',),
                'campaign_x_wiring': ('campaign', 'wiring'), 'family_x_topology': ('task_family', 'topology')}
#: PRIVILEGED ORACLE DIAGNOSTIC CONTROLS: perturbation identity, prohibited from every forecasting model
ORACLE_STRATA = {'lep': ('lep',), 'condition': ('condition',)}
ORACLE_ROLE = ('PRIVILEGED ORACLE DIAGNOSTIC CONTROL -- not a forecasting method. Training-split alarm rate of '
               'the execution\'s {what} ({field}); this identity is prohibited from every forecasting model '
               '(docs/LEAKAGE_AUDIT.md). Never a method row, never compared with methods as a competitor, never '
               'selected or tuned.')
QS = (0.1, 0.25, 0.5, 0.75, 0.9)


# ------------------------------------------------------------------------------ selection
def _h(seed: int, tid: str) -> str:
    return hashlib.sha256(f'confound-audit|{seed}|{tid}'.encode()).hexdigest()


def select_traces(resolved: Mapping[str, dict], n: Optional[int], seed: int = 0) -> List[str]:
    """Deterministic sample, proportional to index strata topology x condition x LEP (largest
    remainder), hash order inside a stratum.  ``n=None``: every resolved trace."""
    tids = sorted(resolved)
    if n is None or n >= len(tids):
        return tids
    strata: Dict[tuple, List[str]] = defaultdict(list)
    for t in tids:
        r = resolved[t]
        leps = r.get('lep_codes') or []
        cond = 'benign' if (r.get('condition') == 'benign' or not leps) else 'perturbed'
        strata[(r.get('topology'), cond, leps[0] if leps else None)].append(t)
    tot = len(tids)
    quota = {k: n * len(v) / tot for k, v in strata.items()}
    alloc = {k: int(math.floor(q)) for k, q in quota.items()}
    rest = n - sum(alloc.values())
    for k in sorted(quota, key=lambda k: (-(quota[k] - alloc[k]), str(k)))[:rest]:
        alloc[k] += 1
    out = []
    for k, v in strata.items():
        out += sorted(v, key=lambda t: _h(seed, t))[:alloc[k]]
    return sorted(out)


# ------------------------------------------------------------------------------ records
def _load_json(p: str) -> dict:
    return json.loads(Path(p).read_text())


def records_from_traces(cfg, resolved, sel, log=print) -> Tuple[list, Dict[str, dict], dict]:
    universe = sorted({r['fixture_id'] for r in resolved.values()})
    cl, co = related_document_clusters(universe), company_groups(universe)
    inputs = B.load_label_inputs(cfg, set(sel))
    salt = str(C.get(cfg, 'uid_salt'))
    recs, info = [], {}
    for k, tid in enumerate(sel):
        ir = resolved[tid]
        try:
            tr = _load_json(ir['path'])
        except FileNotFoundError:
            log(f'[confound_audit] missing trace file {ir["path"]}')
            continue
        rec = B.make_record(tr, ir, salt, cl, co, inputs)
        ci = S.campaign_info(tr)
        ci['wiring_detail'] = S.wiring_detail(tr.get('events') or [])
        info[rec.ex.uid] = ci
        recs.append(rec)
        if (k + 1) % 2000 == 0:
            log(f'[confound_audit] {k + 1}/{len(sel)} traces read')
    return recs, info, {'benign_export_available': inputs['benign_export_available']}


def records_from_cache(cfg, cache_dir, sel) -> Tuple[list, Dict[str, dict], dict]:
    salt = str(C.get(cfg, 'uid_salt'))
    want = {make_uid(t, salt) for t in sel}
    recs = list(B.iter_cache(cache_dir, want))
    if recs and all(r.meta.wiring is None for r in recs):
        raise RuntimeError(f'cache {cache_dir} predates EvalMeta.wiring / campaign; rebuild it (build_dataset)')
    man = B.cache_manifest(cache_dir)
    return recs, {}, {'benign_export_available': bool(man.get('benign_export_available'))}


def strata_row(meta, info: Optional[Mapping] = None) -> dict:
    info = info or {}
    camp = meta.campaign
    window = info.get('campaign_window')
    harness = info.get('harness')
    if not info and camp is not None:            # from a cache: window / harness follow from the label
        pre = camp.endswith(S.PREADMISSION_SUFFIX)
        window = camp[:-len(S.PREADMISSION_SUFFIX)] if pre else camp
        harness = 'pre_admission' if pre else 'admission_contract'
    return {'trace_id': meta.trace_id, 'uid': meta.uid, 'campaign': camp, 'campaign_window': window,
            'campaign_month': meta.campaign_month, 'harness': harness, 'wiring': meta.wiring,
            'first_date': info.get('first_date')}


def write_strata_light(resolved, sel, salt: str, path: Path, log=print) -> dict:
    """Strata rows straight from the raw traces (no observed view, no labels)."""
    cnt: Counter = Counter()
    dates = []
    with open(path, 'w') as fh:
        for k, tid in enumerate(sel):
            ir = resolved[tid]
            try:
                tr = _load_json(ir['path'])
            except FileNotFoundError:
                cnt['missing_file'] += 1
                continue
            ci = S.campaign_info(tr)
            topo = (tr.get('metadata') or {}).get('topology')
            w = S.wiring_signature(tr.get('events') or [], topo)
            row = {'trace_id': tid, 'uid': make_uid(tid, salt), 'campaign': ci['campaign'],
                   'campaign_window': ci['campaign_window'], 'campaign_month': ci['campaign_month'],
                   'harness': ci['harness'], 'wiring': w, 'first_date': ci['first_date']}
            fh.write(json.dumps(row, sort_keys=True) + '\n')
            cnt[(ci['campaign'], w)] += 1
            if ci['first_date']:
                dates.append(ci['first_date'])
            if (k + 1) % 2000 == 0:
                log(f'[confound_audit] strata {k + 1}/{len(sel)}')
    return {'rows': sum(v for k, v in cnt.items() if k != 'missing_file'), 'missing_file': cnt['missing_file'],
            'campaign_x_wiring': {f'{a}|{b}': v for (a, b), v in sorted(((k, v) for k, v in cnt.items()
                                                                          if k != 'missing_file'), key=str)},
            'window_check': S.check_windows(dates)}


# ------------------------------------------------------------------------------ helpers
def _val(meta, k: str):
    v = getattr(meta, k)
    if k == 'lep' and v is None:
        return 'benign'
    return 'none' if v is None else str(v)


def _key(meta, ks: Sequence[str]) -> str:
    return '|'.join(_val(meta, k) for k in ks)


def wquant(x, w, qs=QS) -> Dict[str, float]:
    x = np.asarray(x, np.float64)
    w = np.asarray(w, np.float64)
    if len(x) == 0:
        return {}
    o = np.argsort(x, kind='mergesort')
    x, w = x[o], w[o]
    cw = np.cumsum(w) / w.sum()
    out = {f'q{int(q * 100)}': float(x[min(np.searchsorted(cw, q), len(x) - 1)]) for q in qs}
    out['mean'] = float((x * w).sum() / w.sum())
    return out


def _skill(y, s, w) -> dict:
    y, s, w = np.asarray(y), np.asarray(s, np.float64), np.asarray(w, np.float64)
    ones = np.ones_like(w)
    return {'auroc_prefix': auroc(y, s, ones), 'auprc_prefix': auprc(y, s, ones),
            'auroc_exec': auroc(y, s, w), 'auprc_exec': auprc(y, s, w),
            'prevalence_prefix': prevalence(y, ones), 'prevalence_exec': prevalence(y, w),
            'n_instances': int(len(y)), 'n_pos_instances': int(np.sum(y))}


def _clean(o):
    """JSON-safe (NaN -> None)."""
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else o
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return _clean(o.item())
    return o


# ------------------------------------------------------------------------------ instance table
@dataclasses.dataclass
class InstTable:
    """Flat instance arrays of one dataset (one task) with evaluation-only covariates."""
    uid: np.ndarray
    t: np.ndarray
    y: np.ndarray
    w: np.ndarray
    handoffs: np.ndarray
    trel: np.ndarray
    relpos: np.ndarray            # t / E(x): DESCRIPTIVE ONLY (uses the execution's instance end)
    perturbed: np.ndarray

    def sub(self, m) -> 'InstTable':
        return InstTable(*(getattr(self, f.name)[m] for f in dataclasses.fields(self)))


def inst_table(ds, end_mode: str) -> InstTable:
    cols = defaultdict(list)
    hcum: Dict[str, np.ndarray] = {}
    E: Dict[str, int] = {}
    for ex in ds.executions:
        hcum[ex.uid] = np.cumsum([e.event_type == 'agent_handoff' for e in ex.events])
        E[ex.uid] = max(instance_end(ex.events, end_mode), 1)
    for i in ds.instances:
        ex = ds.by_uid[i.uid]
        cols['uid'].append(i.uid)
        cols['t'].append(i.cutoff)
        cols['y'].append(i.y)
        cols['w'].append(i.weight)
        cols['handoffs'].append(int(hcum[i.uid][i.cutoff]))
        cols['trel'].append(float(ex.events[i.cutoff].t_rel))
        cols['relpos'].append(i.cutoff / E[i.uid])
        cols['perturbed'].append(ds.meta[i.uid].condition == 'perturbed')
    return InstTable(np.asarray(cols['uid'], object), np.asarray(cols['t'], np.int64), np.asarray(cols['y'], np.int64),
                     np.asarray(cols['w'], np.float64), np.asarray(cols['handoffs'], np.int64),
                     np.asarray(cols['trel'], np.float64), np.asarray(cols['relpos'], np.float64),
                     np.asarray(cols['perturbed'], bool))


# ------------------------------------------------------------------------------ (a) strata
def strata_tables(recs, m2_labels, m2_ds, m3_labels, m3_ds) -> dict:
    rows = []
    for r in recs:
        u = r.ex.uid
        l2, l3 = m2_labels.get(u), m3_labels.get(u)
        rows.append({'meta': r.meta, 'm2_in': u in m2_ds.by_uid, 'm2_y': bool(l2 is not None and l2.status == 'alarm'),
                     'm2_status': getattr(l2, 'status', None),
                     'm2_reason': getattr(l2, 'reason', None) or (f'population_excluded:{l2.population}'
                                                                  if l2 is not None and l2.population else None),
                     'm3_in': u in m3_ds.by_uid, 'm3_y': bool(l3 is not None and l3.status == 'positive')})

    def agg(ks):
        cells: Dict[str, dict] = {}
        for x in rows:
            k = _key(x['meta'], ks)
            c = cells.setdefault(k, {'executions': 0, 'm2_in_population': 0, 'm2_alarm': 0, 'm3_in_population': 0,
                                     'm3_degraded': 0, 'm2_not_in_population': Counter()})
            c['executions'] += 1
            if x['m2_in']:
                c['m2_in_population'] += 1
                c['m2_alarm'] += x['m2_y']
            else:
                c['m2_not_in_population'][x['m2_reason'] or x['m2_status'] or 'none'] += 1
            if x['m3_in']:
                c['m3_in_population'] += 1
                c['m3_degraded'] += x['m3_y']
        for c in cells.values():
            c['m2_alarm_rate'] = c['m2_alarm'] / c['m2_in_population'] if c['m2_in_population'] else None
            c['m3_rate'] = c['m3_degraded'] / c['m3_in_population'] if c['m3_in_population'] else None
            c['m2_not_in_population'] = dict(sorted(c['m2_not_in_population'].items()))
        return {'keys': list(ks), 'cells': dict(sorted(cells.items()))}

    return {'full': agg(KEYS), 'marginals': {k: agg((k,)) for k in KEYS + ('campaign_month',)},
            'pairs': {'x'.join(p): agg(p) for p in PAIRS}}


# ------------------------------------------------------------------------------ (b) opportunity
def opportunity(T: InstTable, meta) -> dict:
    out = {}
    per_exec: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for u, y in zip(T.uid, T.y):
        per_exec[u][0] += 1
        per_exec[u][1] = int(y)
    for lab in (1, 0):
        n = [v[0] for v in per_exec.values() if v[1] == lab]
        out[f'instances_per_execution_y{lab}'] = {'executions': len(n), **wquant(n, np.ones(len(n)))} if n else {}
    for lab in (1, 0):
        m = T.y == lab
        d = {}
        for name, x in (('event_index', T.t), ('handoffs_so_far', T.handoffs), ('elapsed_s', T.trel),
                        ('relative_position_DESCRIPTIVE', T.relpos)):
            d[name] = {'prefix': wquant(x[m], np.ones(m.sum())), 'exec_balanced': wquant(x[m], T.w[m])}
        out[f'cutoff_position_y{lab}'] = d
    return out


# ------------------------------------------------------------------------------ (c) position
POSITION_SCORES: Dict[str, Callable[[InstTable], np.ndarray]] = {
    '-t': lambda T: -T.t.astype(np.float64),
    'handoffs_so_far': lambda T: T.handoffs.astype(np.float64),
    'elapsed_s': lambda T: T.trel,
    '-handoffs_so_far': lambda T: -T.handoffs.astype(np.float64),
    '-elapsed_s': lambda T: -T.trel,
}


def position_reference(T: InstTable, meta) -> dict:
    out = {}
    pops = {'perturbed_only': T.perturbed, 'combined': np.ones(len(T.y), bool)}
    for pname, m in pops.items():
        sub = T.sub(m)
        out[pname] = {s: _skill(sub.y, f(sub), sub.w) for s, f in POSITION_SCORES.items()}
        by_topo = {}
        for topo in sorted({meta[u].topology for u in sub.uid}):
            mm = np.array([meta[u].topology == topo for u in sub.uid])
            st = sub.sub(mm)
            by_topo[topo] = {s: _skill(st.y, f(st), st.w) for s, f in POSITION_SCORES.items()}
        out[pname + '_by_topology'] = by_topo
    out['combined_equals_perturbed_only'] = bool(T.perturbed.all())
    return out


# ------------------------------------------------------------------------------ (d) stratum prior
def stratum_prior(T: InstTable, meta, assignment: Mapping[str, str], smoothing: float = 1.0,
                  strata: Mapping[str, Sequence[str]] = PRIOR_STRATA) -> dict:
    exec_y: Dict[str, int] = {}
    for u, y in zip(T.uid, T.y):
        exec_y[u] = int(y)
    train = [u for u in exec_y if assignment.get(u) == 'train']
    test_m = np.array([assignment.get(u) == 'test' for u in T.uid])
    out = {'n_train_executions': len(train), 'n_test_executions': len({u for u in T.uid[test_m]}),
           'smoothing_pseudo_executions': smoothing}
    if not train or not test_m.any():
        out['note'] = 'empty train or test split'
        return out
    p0 = float(np.mean([exec_y[u] for u in train]))
    out['train_alarm_rate'] = p0
    for name, ks in strata.items():
        k_n: Counter = Counter()
        k_a: Counter = Counter()
        for u in train:
            k = _key(meta[u], ks)
            k_n[k] += 1
            k_a[k] += exec_y[u]
        rate = {k: (k_a[k] + smoothing * p0) / (k_n[k] + smoothing) for k in k_n}
        res = {'train_strata': {k: {'n': k_n[k], 'alarms': k_a[k], 'rate': rate[k]} for k in sorted(k_n)}}
        for pname, pm in (('perturbed_only', T.perturbed), ('combined', np.ones(len(T.y), bool))):
            m = test_m & pm
            sub = T.sub(m)
            s = np.array([rate.get(_key(meta[u], ks), p0) for u in sub.uid], np.float64)
            res[pname] = _skill(sub.y, s, sub.w)
            res[pname]['unseen_test_strata'] = sorted({_key(meta[u], ks) for u in sub.uid} - set(rate))
        out[name] = res
    return out


def _within_auroc(y, s, w, groups) -> Optional[float]:
    """Pair-weighted within-group AUROC (sum_g P_g N_g AUROC_g / sum_g P_g N_g, weights w)."""
    num = den = 0.0
    for g in sorted(set(groups.tolist())):
        m = groups == g
        P, N = float((w[m] * (y[m] == 1)).sum()), float((w[m] * (y[m] == 0)).sum())
        if P > 0 and N > 0:
            num += P * N * auroc(y[m], s[m], w[m])
            den += P * N
    return num / den if den > 0 else None


def oracle_diagnostic(T: InstTable, meta, assignment: Mapping[str, str], smoothing: float = 1.0) -> dict:
    """(d') PRIVILEGED ORACLE DIAGNOSTIC CONTROLS: the stratum-prior score of the LEP and of the condition.
    Same computation as :func:`stratum_prior`; labelled so they are never read as methods.  The LEP oracle's
    within-LEP AUROC (exec-balanced, pair-weighted over test LEPs) is 0.5 by construction."""
    out = stratum_prior(T, meta, assignment, smoothing, ORACLE_STRATA)
    out['role'] = ('PRIVILEGED ORACLE DIAGNOSTIC CONTROLS (perturbation identity). Not forecasting methods; never '
                   'method rows, competitors, or tuned.')
    for name, field in (('lep', 'EvalMeta.lep'), ('condition', 'EvalMeta.condition')):
        if name not in out:
            continue
        out[name]['role'] = ORACLE_ROLE.format(what='LEP' if name == 'lep' else 'condition', field=field)
        out[name]['privileged_input'] = field
    if 'lep' in out:
        rate = {k: v['rate'] for k, v in out['lep']['train_strata'].items()}
        p0 = out.get('train_alarm_rate')
        test_m = np.array([assignment.get(u) == 'test' for u in T.uid])
        for pname, pm in (('perturbed_only', T.perturbed), ('combined', np.ones(len(T.y), bool))):
            sub = T.sub(test_m & pm)
            if not len(sub.y):
                continue
            keys = np.array([_key(meta[u], ('lep',)) for u in sub.uid], object)
            s = np.array([rate.get(k, p0) for k in keys], np.float64)
            out['lep'][pname]['within_lep_auroc_exec'] = _within_auroc(sub.y, s, sub.w, keys)
    return out


# ------------------------------------------------------------------------------ (e) probe
def _probe_rows(recs, assignment, stride: int, end_mode: str):
    rows = {'train': [], 'test': []}
    for r in recs:
        s = assignment.get(r.ex.uid)
        if s not in rows:
            continue
        E = instance_end(r.ex.events, end_mode)
        cuts = list(range(0, E, max(1, stride)))
        if cuts:
            rows[s].append((r, cuts))
    return rows


def probe(recs, assignment, stride: int, end_mode: str, groups_variants: Mapping[str, Sequence[str]],
          log=print) -> dict:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from forecasting.features.prefix_features import PrefixFeatureExtractor
    rows = _probe_rows(recs, assignment, stride, end_mode)
    if not rows['train'] or not rows['test']:
        return {'note': 'empty train or test split'}
    out = {'stride': stride, 'n_train_executions': len(rows['train']), 'n_test_executions': len(rows['test'])}

    def table(fx, part):
        X, info = [], []
        for r, cuts in part:
            X.append(fx.transform(r.ex, cuts))
            hc = np.cumsum([e.event_type == 'agent_handoff' for e in r.ex.events])
            for c in cuts:
                info.append((r.meta, int(hc[c]), 1.0 / len(cuts)))
        return np.vstack(X), info

    targets = {
        'campaign': (lambda m: True, lambda m: m.campaign),
        'campaign_month': (lambda m: True, lambda m: m.campaign_month),
        'wiring_within_cw': (lambda m: m.topology == 'coordinator_workers', lambda m: m.wiring),
    }
    for vname, groups in groups_variants.items():
        fx = PrefixFeatureExtractor(groups=groups)
        fx.fit([r.ex for r, _ in rows['train']], {r.ex.uid: c for r, c in rows['train']})
        Xtr, itr = table(fx, rows['train'])
        Xte, ite = table(fx, rows['test'])
        res = {'n_features': int(Xtr.shape[1])}
        for tname, (keep, lab) in targets.items():
            mtr = np.array([keep(m) for m, _, _ in itr])
            mte = np.array([keep(m) for m, _, _ in ite])
            ytr_all = np.array([str(lab(m)) for m, _, _ in itr], object)
            yte_all = np.array([str(lab(m)) for m, _, _ in ite], object)
            vals = sorted(set(ytr_all[mtr]) & set(yte_all[mte]))
            tres = {}
            for v in vals:
                ytr = (ytr_all[mtr] == v).astype(int)
                yte = (yte_all[mte] == v).astype(int)
                if ytr.min() == ytr.max() or yte.min() == yte.max():
                    continue
                wtr = np.array([w for _, _, w in itr])[mtr]
                clf = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                    LogisticRegression(C=1.0, max_iter=2000))
                clf.fit(Xtr[mtr], ytr, logisticregression__sample_weight=wtr)
                s = clf.predict_proba(Xte[mte])[:, 1]
                wte = np.array([w for _, _, w in ite])[mte]
                mt = [m for m, _, _ in ite]
                mt = [m for m, k in zip(mt, mte) if k]
                hs = np.array([h for (_, h, _), k in zip(ite, mte) if k])
                uid_te = [m.uid for m in mt]
                r = {'overall': _skill(yte, s, wte),
                     'executions': {'train_pos': len({m.uid for (m, _, _), k, y in zip(itr, mtr, ytr_all)
                                                      if k and y == v}),
                                    'train_neg': len({m.uid for (m, _, _), k, y in zip(itr, mtr, ytr_all)
                                                      if k and y != v}),
                                    'test_pos': len({u for u, y in zip(uid_te, yte) if y}),
                                    'test_neg': len({u for u, y in zip(uid_te, yte) if not y})}}
                r['by_condition'] = {}
                for cond in ('perturbed', 'benign'):
                    mm = np.array([m.condition == cond for m in mt])
                    if mm.any():
                        r['by_condition'][cond] = _skill(yte[mm], s[mm], wte[mm])
                r['by_topology'] = {}
                for topo in sorted({m.topology for m in mt}):
                    mm = np.array([m.topology == topo for m in mt])
                    r['by_topology'][topo] = _skill(yte[mm], s[mm], wte[mm])
                r['by_handoffs_so_far'] = {}
                for b, (lo, hi) in (('0', (0, 0)), ('1', (1, 1)), ('2', (2, 2)), ('3+', (3, 10 ** 9))):
                    mm = (hs >= lo) & (hs <= hi)
                    if mm.any():
                        r['by_handoffs_so_far'][b] = _skill(yte[mm], s[mm], wte[mm])
                tres[v] = r
            res[tname] = tres
        out[vname] = res
        log(f'[confound_audit] probe {vname}: {Xtr.shape[0]} train / {Xte.shape[0]} test rows')
    return out


# ------------------------------------------------------------------------------ ledger cross-check
def ledger_wiring_check(cfg, recs) -> dict:
    p = C.get(cfg, 'labels.m2.calls_ledger')
    if not p or not Path(p).exists():
        return {'note': 'no calls ledger'}
    keep = {r.meta.trace_id for r in recs if r.meta.condition == 'perturbed'}
    calls = L.load_calls(p, keep=keep)
    agree, n, dis = 0, 0, Counter()
    for r in recs:
        row = calls.get(r.meta.trace_id)
        if row is None or not row.get('wiring'):
            continue
        n += 1
        ok = S.m2d_class_of(r.meta.wiring) == row['wiring'][0]
        agree += ok
        if not ok:
            dis[f"{r.meta.wiring}|{row['wiring'][0]}"] += 1
    return {'compared': n, 'agree': agree, 'disagreements': dict(dis)}


# ------------------------------------------------------------------------------ main
def run(cfg, out_dir: Path, sample: Optional[int], seed: int, cache: Optional[str], manifest_path: Optional[str],
        write_strata: Optional[str], strata_only: bool, stride: int, smoothing: float, log=print) -> dict:
    t0 = time.time()
    rows = load_index(C.get(cfg, 'corpus.index'))
    resolved, _ = resolve(rows, C.get(cfg, 'corpus.duplicate_trace_ids', 'last_wins'))
    sel = select_traces(resolved, sample, seed)
    n_read = len(sel) if not cache else 0
    if n_read > LOGIN_MAX_TRACES and not os.environ.get('SLURM_JOB_ID') and not os.environ.get('FORECASTING_ALLOW_LOGIN_NODE'):
        sys.exit(f'refusing to read {n_read} traces outside a Slurm job (login-node limit {LOGIN_MAX_TRACES}); '
                 'use slurm/confound_audit.sbatch')
    out_dir.mkdir(parents=True, exist_ok=True)
    salt = str(C.get(cfg, 'uid_salt'))
    prov = {'config': cfg.get('_config_path'), 'profile': cfg.get('_profile'), 'index': C.get(cfg, 'corpus.index'),
            'index_sha256': L.sha256_file(C.get(cfg, 'corpus.index')), 'corpus_name_recorded_only': C.get(cfg, 'corpus.name'),
            'selection': 'all' if sample is None else f'sample_{sample}_seed_{seed}_proportional_topology_condition_lep',
            'n_selected': len(sel), 'cache': cache, 'split_manifest': manifest_path,
            'calls_ledger': C.get(cfg, 'labels.m2.calls_ledger'), 'm3_per_execution': C.get(cfg, 'labels.m3.per_execution'),
            'benign_export': C.get(cfg, 'labels.m2.benign_export'), 'campaign_windows': [list(w) for w in S.CAMPAIGN_WINDOWS],
            'PROVISIONAL': 'corpus not frozen; numbers are provisional'}
    if strata_only:
        p = Path(write_strata or out_dir / 'strata.jsonl')
        res = {'provenance': prov, 'strata': write_strata_light(resolved, sel, salt, p, log), 'strata_table': str(p)}
        res['seconds'] = round(time.time() - t0, 1)
        (out_dir / 'strata_summary.json').write_text(json.dumps(_clean(res), sort_keys=True, indent=1))
        return res
    if cache:
        recs, info, inp = records_from_cache(cfg, cache, sel)
    else:
        recs, info, inp = records_from_traces(cfg, resolved, sel, log)
    meta = {r.ex.uid: r.meta for r in recs}
    if write_strata:
        with open(write_strata, 'w') as fh:
            for r in sorted(recs, key=lambda r: r.meta.trace_id):
                fh.write(json.dumps(strata_row(r.meta, info.get(r.ex.uid)), sort_keys=True) + '\n')
    pol = B.label_policy(cfg)
    end_mode = pol.get('instance_end', DEFAULT_END)
    bea = bool(inp['benign_export_available'])
    m2_ds, m2_labels = B.make_dataset(recs, 'm2', purpose='eval', benign_export_available=bea, **pol)
    m3_ds, m3_labels = B.make_dataset(recs, 'm3', purpose='eval', benign_export_available=bea, **pol)
    T2, T3 = inst_table(m2_ds, end_mode), inst_table(m3_ds, end_mode)
    if manifest_path:
        man = json.loads(Path(manifest_path).read_text())
    else:
        sp = C.get(cfg, 'splits') or {}
        man = make_split([r.meta for r in recs], 'in_distribution', int((sp.get('seeds') or [0])[0]),
                         grouping=sp.get('grouping', 'cluster'), fractions=sp.get('fractions', (0.6, 0.2, 0.2)),
                         salt=sp.get('salt', 'agentprop-forecast-split-v1'),
                         fixture_universe=sorted({r['fixture_id'] for r in resolved.values()}),
                         exclude_from_test=sp.get('exclude_from_test'))
    # The audit never scores the TEST split (audit 2026-12-13): the stratum-prior / oracle / probe references
    # are fitted on train and scored on VALIDATION (relabelled 'test' for those functions); the parameter-free
    # position reference skips test executions.  Test labels are read only by the final evaluation.
    split_of = man['assignment']
    asg = {u: ('test' if s == 'val' else s) for u, s in split_of.items() if s != 'test'}
    nontest2 = np.array([split_of.get(u) != 'test' for u in T2.uid])
    nontest3 = np.array([split_of.get(u) != 'test' for u in T3.uid])
    dates = [v['first_date'] for v in info.values() if v.get('first_date')]
    groups_variants = {'content_free': ('structural', 'temporal', 'telemetry', 'roles', 'artifacts', 'dependency', 'context'),
                       'content_free_no_temporal': ('structural', 'telemetry', 'roles', 'artifacts', 'dependency', 'context'),
                       'context_only': ('context',)}     # deployment context alone (family, topology): composition reference
    res = {
        'provenance': prov,
        'policy': pol,
        'benign_export_available': bea,
        'benign_note': (None if bea else 'benign executions have no M2 label (benign export not configured): '
                        'excluded from M2 rows; combined population == perturbed-only'),
        'n_executions': len(recs),
        'split': {'setting': man.get('setting'), 'held_out': man.get('held_out'), 'seed': man.get('seed'),
                  'from_manifest': bool(manifest_path),
                  'n_by_split': dict(Counter(split_of.get(r.ex.uid, 'unassigned') for r in recs))},
        'window_check': S.check_windows(dates) if dates else 'unavailable (records from a cache)',
        'harness_by_window': dict(Counter(f"{v.get('campaign_window')}|{v.get('harness')}|{v.get('campaign_month')}"
                                          for v in info.values())),
        'wiring_detail_by_label': {k: dict(v) for k, v in _wdetail(recs, info).items()},
        'ledger_wiring_check': ledger_wiring_check(cfg, recs),
        'a_strata': strata_tables(recs, m2_labels, m2_ds, m3_labels, m3_ds),
        'b_opportunity': {'m2': opportunity(T2, meta), 'm3': opportunity(T3, meta)},
        'c_position_reference': {'m2': position_reference(T2.sub(nontest2), meta),
                                 'm3': position_reference(T3.sub(nontest3), meta),
                                 'scope': 'train + validation executions (test excluded)'},
        'reference_scoring_split': 'validation (the test split is never scored by the audit)',
        'd_stratum_prior': {'m2': stratum_prior(T2, meta, asg, smoothing), 'm3': stratum_prior(T3, meta, asg, smoothing)},
        'd_oracle_diagnostic': {'m2': oracle_diagnostic(T2, meta, asg, smoothing),
                                'm3': oracle_diagnostic(T3, meta, asg, smoothing)},
        'e_probe': probe(recs, asg, stride, end_mode, groups_variants, log),
    }
    res['seconds'] = round(time.time() - t0, 1)
    res = _clean(res)
    (out_dir / 'confound_audit.json').write_text(json.dumps(res, sort_keys=True, indent=1))
    (out_dir / 'summary.txt').write_text(summary_text(res))
    log(f'[confound_audit] {len(recs)} executions in {res["seconds"]} s -> {out_dir}')
    return res


def _wdetail(recs, info) -> Dict[str, Counter]:
    out: Dict[str, Counter] = defaultdict(Counter)
    for r in recs:
        d = (info.get(r.ex.uid) or {}).get('wiring_detail')
        if d is not None:
            out[str(r.meta.wiring)][d] += 1
    return out


def _f(x) -> str:
    return '  -  ' if x is None else f'{x:.3f}'


def summary_text(res: Mapping) -> str:
    L_ = [f"CONFOUND AUDIT (PROVISIONAL) -- {res['provenance']['selection']}, profile {res['provenance']['profile']}, "
          f"{res['n_executions']} executions", str(res.get('benign_note') or ''), '']
    L_.append('campaign x wiring x condition: executions / M2 in population / M2 alarms (rate)')
    for k, c in res['a_strata']['pairs']['campaignxwiringxcondition']['cells'].items():
        L_.append(f"  {k:48s} {c['executions']:5d} {c['m2_in_population']:5d} {c['m2_alarm']:5d} ({_f(c['m2_alarm_rate'])})")
    L_ += ['', 'position-only reference (M2):  AUROC prefix / exec-balanced, AUPRC prefix / exec-balanced']
    for pop in ('perturbed_only', 'combined'):
        for s, v in res['c_position_reference']['m2'][pop].items():
            L_.append(f"  {pop:15s} {s:18s} {_f(v['auroc_prefix'])} / {_f(v['auroc_exec'])}   "
                      f"{_f(v['auprc_prefix'])} / {_f(v['auprc_exec'])}  (prev {_f(v['prevalence_prefix'])} / "
                      f"{_f(v['prevalence_exec'])}, n={v['n_instances']})")
    sp = res['d_stratum_prior']['m2']
    L_ += ['', f"stratum-prior reference (M2, VALIDATION split; {sp.get('n_train_executions')} train / "
               f"{sp.get('n_test_executions')} validation executions): AUROC prefix / exec-balanced"]
    for name in PRIOR_STRATA:
        if name in sp:
            for pop in ('perturbed_only', 'combined'):
                v = sp[name][pop]
                L_.append(f"  {name:18s} {pop:15s} {_f(v['auroc_prefix'])} / {_f(v['auroc_exec'])}  "
                          f"AUPRC {_f(v['auprc_prefix'])} / {_f(v['auprc_exec'])} (n={v['n_instances']})")
    od = res.get('d_oracle_diagnostic', {}).get('m2', {})
    L_ += ['', 'PRIVILEGED ORACLE DIAGNOSTIC CONTROLS (perturbation identity; NOT methods, never competitors): '
               'AUROC prefix / exec-balanced']
    for name in ORACLE_STRATA:
        if name in od:
            for pop in ('perturbed_only', 'combined'):
                v = od[name][pop]
                wl = v.get('within_lep_auroc_exec')
                L_.append(f"  {name + '_oracle':18s} {pop:15s} {_f(v['auroc_prefix'])} / {_f(v['auroc_exec'])}  "
                          f"AUPRC {_f(v['auprc_prefix'])} / {_f(v['auprc_exec'])} (n={v['n_instances']})"
                          + (f'  within-LEP {_f(wl)}' if name == 'lep' else ''))
    L_ += ['', 'probe (logistic regression on content-free prefix features): test AUROC exec-balanced']
    for vname in ('content_free', 'content_free_no_temporal', 'context_only'):
        pv = res['e_probe'].get(vname) or {}
        for tname in ('campaign', 'campaign_month', 'wiring_within_cw'):
            for val, r in (pv.get(tname) or {}).items():
                e = r['executions']
                L_.append(f"  {vname:26s} {tname:17s} {val:17s} {_f(r['overall']['auroc_exec'])} "
                          f"[test {e['test_pos']}+/{e['test_neg']}-] cond: "
                          + ', '.join(f"{c}:{_f(x['auroc_exec'])}" for c, x in r['by_condition'].items())
                          + ' | handoffs: ' + ', '.join(f"{b}:{_f(x['auroc_exec'])}" for b, x in r['by_handoffs_so_far'].items()))
    return '\n'.join(L_) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description='campaign / wiring / prefix-position confound audit')
    ap.add_argument('--config', default=None)
    ap.add_argument('--profile', default=None)
    ap.add_argument('--set', action='append', default=[], dest='overrides')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--sample', type=int, default=300, help='deterministic proportional sample size (default 300)')
    g.add_argument('--all', action='store_true', help='every execution of the index (Slurm only)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cache', default=None, help='read records from a dataset cache instead of the traces')
    ap.add_argument('--split-manifest', default=None, help='default: in-distribution split of the selection')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--write-strata', nargs='?', const='', default=None,
                    help='write the strata table (default <out-dir>/strata.jsonl)')
    ap.add_argument('--strata-only', action='store_true', help='write the strata table only (light trace scan)')
    ap.add_argument('--probe-stride', type=int, default=5, help='probe cutoffs t = 0, K, 2K, ... < E(x)')
    ap.add_argument('--prior-smoothing', type=float, default=1.0, help='pseudo-executions at the train rate')
    a = ap.parse_args(argv)
    cfg = C.load_config(a.config, a.profile, a.overrides)
    out = Path(a.out_dir)
    ws = None
    if a.write_strata is not None or a.strata_only:
        ws = a.write_strata or str(out / 'strata.jsonl')
    run(cfg, out, None if a.all else a.sample, a.seed, a.cache, a.split_manifest, ws, a.strata_only,
        a.probe_stride, a.prior_smoothing)


if __name__ == '__main__':
    main()

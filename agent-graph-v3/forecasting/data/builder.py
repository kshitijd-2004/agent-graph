"""Dataset builder: trace index + frozen ledgers -> per-execution records -> cached shards ->
``ForecastDataset`` objects per split, task, population and level.

The cache stores policy-FREE records (observed execution, evaluation metadata, the raw normalized
M2 rows, the perturbed target's frame template and the compact M3 record).  Label policies (benign
policy, onset boundary, onset-missing rule), the population set and the level are applied at load
time, so switching a policy never requires re-reading traces.  Split manifests are separate files
(scripts/make_splits.py).

Benign template selection (``template_matched``, primary, approved D6 2026-12-03; docs/LABELS.md
sec. 4.2): a benign execution's template weights are counted over the perturbed records of ITS OWN
related-document cluster in THE RECORD SET BEING LABELLED (``cluster_template_counts``):
``split_datasets`` labels each manifest partition with its own records only, so no label depends on
another partition (or on executions the manifest drops / puts out of scope).

Cache layout (one directory, few files)::

    <cache_dir>/manifest.json            inputs (paths, sizes, SHA-256), versions (recorded only),
                                         counts, shadowed duplicate index lines, uid salt digest
    <cache_dir>/shards/shard_00000.pkl   pickled list of ExecutionRecord (``shard_size`` each)
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import pickle
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from ..core.observe import eval_meta, observe_trace
from ..core.schema import EvalMeta, ForecastDataset, ObservedExecution, PredictionInstance
from ..labels import ledgers as L
from ..labels.instances import m2_instances, m3_instances, select
from ..labels.m2 import PRIMARY_BENIGN_POLICY, TRAINABLE_SETS, M2Label, benign_label, target_label
from ..labels.m3 import M3Label, m3_label
from ..splits.clusters import company_groups, related_document_clusters
from . import config as C
from .index import load_index, make_uid, resolve

CACHE_FORMAT = 'agentprop-forecasting-cache-1'
TASKS = ('m2', 'm3')
#: policy keys of the former GLOBAL template weights; refused (weights are cluster- and record-set-local)
_GLOBAL_WEIGHT_KEYS = ('benign_template_weights', 'template_weights')


@dataclass
class ExecutionRecord:
    ex: ObservedExecution
    meta: EvalMeta
    m2_target: Optional[L.M2Row] = None           # perturbed executions: frozen call (None: no call)
    m2_benign: Tuple[L.M2Row, ...] = ()           # benign executions: pseudo-target rows (all templates)
    m3: Optional[dict] = None                     # perturbed executions: compact M3 record
    benign_export_available: bool = True         # False: the cache was built without a benign export
    # perturbed executions: template key of the PRIMARY target row of the m2d frame (structure only;
    # target_templates.jsonl.gz).  None: not a primary frame target, or no target templates.
    m2_target_template: Optional[str] = None
    # True: the cache was built with target_templates.jsonl.gz.  Defaults to False so that caches
    # pickled before this field existed read as "unavailable" (template_matched then excludes benign).
    target_templates_available: bool = False
    # perturbed alarmed executions: evidence onsets per resolvable localization key (labels/evidence.py), from the
    # instrument's own replay code at cache build.  None: not computed (cache built without labels.m2.replay_package).
    m2_evidence: Optional[Dict[str, dict]] = None


# ------------------------------------------------------------------------------------- building
def target_templates_path(cfg: Mapping) -> Tuple[Optional[str], str]:
    """(path, source) of the target-template file: ``labels.m2.target_templates`` if set, else
    ``target_templates.jsonl.gz`` next to ``labels.m2.benign_export`` (where the exporter writes it)."""
    p = C.get(cfg, 'labels.m2.target_templates')
    if p:
        return str(p), 'config'
    ben = C.get(cfg, 'labels.m2.benign_export')
    if ben:
        return str(Path(ben).with_name(L.TARGET_TEMPLATES_NAME)), 'default_sibling_of_benign_export'
    return None, 'none'


def load_label_inputs(cfg: Mapping, keep: Optional[set] = None, limit: Optional[int] = None) -> dict:
    """Frozen label inputs restricted to ``keep`` trace ids (``limit``: stop each stream early)."""
    g = lambda k: C.get(cfg, k)
    calls = L.load_calls(g('labels.m2.calls_ledger'), limit, keep)
    wit = L.load_witness(g('labels.m2.witness_ledger'), limit, keep) if g('labels.m2.witness_ledger') else {}
    ben_path = g('labels.m2.benign_export')
    benign = L.load_benign_export(ben_path, limit, keep) if ben_path and Path(ben_path).exists() else None
    tt_path, tt_source = target_templates_path(cfg)
    tt = L.load_target_templates(tt_path, limit, keep) if tt_path and Path(tt_path).exists() else None
    m3 = L.load_m3(g('labels.m3.per_execution'), limit, keep) if g('labels.m3.per_execution') else {}
    rp = g('labels.m2.replay_package')
    replay = None
    if rp:
        from ..labels.evidence import replay_module
        replay = replay_module(str(C.resolve_path(rp)) if C.resolve_path(rp) else rp)
    return {'targets': L.target_rows(calls, wit), 'benign': benign, 'm3': m3, 'replay': replay,
            'replay_package': rp,
            'benign_export_available': benign is not None,
            'target_templates': tt or {}, 'target_templates_available': tt is not None,
            'target_templates_path': tt_path, 'target_templates_source': tt_source}


def make_record(trace: dict, index_row: Mapping, uid_salt: str, cluster_of: Mapping[str, str],
                company_of: Mapping[str, str], inputs: Mapping) -> ExecutionRecord:
    tid = index_row['trace_id']
    if str(trace.get('trace_id')) != tid:
        raise ValueError(f'trace file {index_row["path"]} holds {trace.get("trace_id")}, index says {tid}')
    uid = make_uid(tid, uid_salt)
    ex = observe_trace(trace, uid)
    meta = eval_meta(trace, uid, path=index_row['path'])
    if meta.fixture_id != index_row['fixture_id']:
        raise ValueError(f'{tid}: fixture mismatch trace={meta.fixture_id} index={index_row["fixture_id"]}')
    meta = dataclasses.replace(meta, cluster=cluster_of[meta.fixture_id], company=company_of[meta.fixture_id])
    rec = ExecutionRecord(ex=ex, meta=meta, benign_export_available=bool(inputs.get('benign_export_available')),
                          target_templates_available=bool(inputs.get('target_templates_available')))
    if meta.condition == 'perturbed':
        rec.m2_target = inputs['targets'].get(tid)
        rec.m2_target_template = (inputs.get('target_templates') or {}).get(tid)
        rec.m3 = inputs['m3'].get(tid)
        if inputs.get('replay') is not None and rec.m2_target is not None and rec.m2_target.call == 'positive':
            from ..labels.evidence import evidence_for_row
            rec.m2_evidence = evidence_for_row(inputs['replay'], trace.get('events') or [], ex.events,
                                               rec.m2_target.localizations)
    elif inputs.get('benign') is not None:
        rec.m2_benign = tuple(inputs['benign'].get(tid, ()))
        pos = [r for r in rec.m2_benign if r.call == 'positive']
        if inputs.get('replay') is not None and pos:
            # benign pseudo-target alarms (operational scope; the evidence-free training refit trains on them too)
            from ..labels.evidence import evidence_for_row
            locs = [l for r in pos for l in (r.localizations or ())]
            rec.m2_evidence = evidence_for_row(inputs['replay'], trace.get('events') or [], ex.events, locs)
    return rec


def _versions(cfg: Mapping) -> dict:
    """Version identifiers of the label inputs -- RECORDED, never branched on."""
    out = {}
    fr = C.get(cfg, 'labels.m2.freeze_record')
    if fr and Path(fr).exists():
        try:
            d = json.loads(Path(fr).read_text())
            out['m2'] = {k: d.get(k) for k in ('version', 'ledger_sha256', 'witness_ledger_sha256', 'implementation_digest')}
        except ValueError:
            out['m2'] = {'unreadable': fr}
    out['corpus'] = C.get(cfg, 'corpus.name')
    return out


def _replay_sha(package) -> Optional[str]:
    from ..labels.evidence import replay_digest
    rp = C.resolve_path(package) if package else None
    return replay_digest(rp or package) if package else None


def early_submit_final_calls(ex: ObservedExecution) -> int:
    """Number of ``submit_final`` tool calls BEFORE the issuing call of the first final response (a
    failed / retried / rejected submit_final).  ``content_of`` masks the summary of handoff calls only, so
    such a call would put the final answer into every eligible prefix (audit 2026-12-13, leakage F2);
    counted by :func:`build_cache` (``early_submit_final:*``), expected 0."""
    from ..core.checkpoints import final_issue_pos
    end = final_issue_pos(ex.events)
    return sum(1 for e in ex.events[:end] if e.event_type == 'tool_call' and e.tool_name == 'submit_final')


def build_cache(cfg: Mapping, out_dir=None, trace_ids: Optional[Sequence[str]] = None,
                ledger_limit: Optional[int] = None, trace_loader: Callable[[str], dict] = None,
                log=print) -> dict:
    """Read traces of the (selected) index rows, attach labels and clusters, write cache shards.

    The observation flags of the config are set for the duration of the build and the previous process
    values restored afterwards (audit 2026-12-13, leakage F3)."""
    from ..core import observe as OB
    saved = dict(OB.FLAGS)
    try:
        return _build_cache(cfg, out_dir, trace_ids, ledger_limit, trace_loader, log)
    finally:
        OB.FLAGS.clear()
        OB.FLAGS.update(saved)


def _build_cache(cfg: Mapping, out_dir=None, trace_ids: Optional[Sequence[str]] = None,
                 ledger_limit: Optional[int] = None, trace_loader: Callable[[str], dict] = None,
                 log=print) -> dict:
    t0 = time.time()
    # Observation-boundary switches (core/observe.py FLAGS), e.g. the handoff sender-view
    # sensitivity setting.  Applied before any trace is observed and recorded in the manifest;
    # a cache is built under exactly one observational setting.
    from ..core import observe as OB
    for k, v in dict(C.get(cfg, 'observation') or {}).items():
        if k not in OB.FLAGS:
            raise KeyError(f'unknown observation flag {k!r}; known: {sorted(OB.FLAGS)}')
        OB.FLAGS[k] = v
    out = Path(out_dir or C.get(cfg, 'cache.dir'))
    (out / 'shards').mkdir(parents=True, exist_ok=True)
    for old in (out / 'shards').glob('shard_*.pkl'):
        old.unlink()
    trace_loader = trace_loader or (lambda p: json.loads(Path(p).read_text()))
    rows = load_index(C.get(cfg, 'corpus.index'))
    resolved, shadowed = resolve(rows, C.get(cfg, 'corpus.duplicate_trace_ids', 'last_wins'))
    universe = sorted({r['fixture_id'] for r in resolved.values()})
    cluster_of = related_document_clusters(universe)
    company_of = company_groups(universe)
    sel = sorted(resolved) if trace_ids is None else list(dict.fromkeys(trace_ids))
    unknown = [t for t in sel if t not in resolved]
    if unknown:
        raise KeyError(f'{len(unknown)} requested trace ids not in the index, e.g. {unknown[:3]}')
    keep = set(sel) if trace_ids is not None else None
    inputs = load_label_inputs(cfg, keep, ledger_limit)
    salt = str(C.get(cfg, 'uid_salt'))
    shard_size = int(C.get(cfg, 'cache.shard_size', 500))
    counts: Counter = Counter()
    shard: List[ExecutionRecord] = []
    n_shards = 0
    seen_uids: Dict[str, str] = {}

    def flush():
        nonlocal shard, n_shards
        if shard:
            with open(out / 'shards' / f'shard_{n_shards:05d}.pkl', 'wb') as fh:
                pickle.dump(shard, fh, protocol=pickle.HIGHEST_PROTOCOL)
            n_shards += 1
            shard = []

    for tid in sel:
        ir = resolved[tid]
        try:
            tr = trace_loader(ir['path'])
        except FileNotFoundError:
            counts['trace_file_missing'] += 1
            continue
        rec = make_record(tr, ir, salt, cluster_of, company_of, inputs)
        if rec.ex.uid in seen_uids:
            raise RuntimeError(f'uid collision {rec.ex.uid}: {tid} vs {seen_uids[rec.ex.uid]}')
        seen_uids[rec.ex.uid] = tid
        counts['executions'] += 1
        counts['cond:' + rec.meta.condition] += 1
        counts['early_submit_final:' + ('yes' if early_submit_final_calls(rec.ex) else 'none')] += 1
        if rec.meta.condition == 'perturbed':
            counts['m2_call:' + (rec.m2_target.call if rec.m2_target else 'none')] += 1
            counts['m2_target_template:' + ('yes' if rec.m2_target_template else 'none')] += 1
            counts['m3_row:' + ('yes' if rec.m3 else 'none')] += 1
            if rec.m2_target is not None and rec.m2_target.call == 'positive':
                counts['m2_evidence:' + ('yes' if rec.m2_evidence else ('none' if rec.m2_evidence is not None
                                                                        else 'not_computed'))] += 1
        else:
            counts['benign_rows:' + ('yes' if rec.m2_benign else 'none')] += 1
            if any(r.call == 'positive' for r in rec.m2_benign):
                counts['benign_m2_evidence:' + ('yes' if rec.m2_evidence else 'not_computed')] += 1
        shard.append(rec)
        if len(shard) >= shard_size:
            flush()
    flush()
    in_paths = {k: C.get(cfg, k) for k in ('corpus.index', 'labels.m2.calls_ledger', 'labels.m2.witness_ledger',
                                            'labels.m2.benign_export', 'labels.m3.per_execution')}
    in_paths['labels.m2.target_templates'] = inputs['target_templates_path']      # the file actually read
    in_manifest = L.read_paths_manifest(in_paths)
    tt_in = in_manifest.get('labels.m2.target_templates') or {}
    manifest = {
        'format': CACHE_FORMAT,
        'created_unix': int(time.time()),
        'inputs': in_manifest,
        'versions_recorded_only': _versions(cfg),
        'benign_export_available': inputs['benign_export_available'],
        # template_matched (primary benign policy) needs the frame templates of the perturbed targets
        'target_templates_available': inputs['target_templates_available'],
        'target_templates': {'available': inputs['target_templates_available'], 'path': inputs['target_templates_path'],
                             'source': inputs['target_templates_source'], 'sha256': tt_in.get('sha256')},
        'uid_salt_sha256': hashlib.sha256(salt.encode()).hexdigest(),
        'fixture_universe_size': len(universe),
        'selection': 'all_index_rows' if trace_ids is None else 'explicit_trace_ids',
        'ledger_limit': ledger_limit,
        'shadowed_index_lines': [{'trace_id': r['trace_id'], 'path': r['path']} for r in shadowed],
        'counts': dict(sorted(counts.items())),
        'n_shards': n_shards,
        'build_seconds': round(time.time() - t0, 2),
        'observation_flags': dict(OB.FLAGS),
        # labels/evidence.py: evidence onsets of alarmed targets (primary-endpoint eligibility, evidence_free)
        'evidence_onsets': ({'computed': True, 'replay_package': inputs.get('replay_package'),
                             'replay_sha256': _replay_sha(inputs.get('replay_package'))}
                            if inputs.get('replay') is not None else {'computed': False}),
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, sort_keys=True, indent=1))
    log(f'[build_cache] {counts["executions"]} executions -> {n_shards} shards in {out} '
        f'({manifest["build_seconds"]} s); benign export available: {inputs["benign_export_available"]}; '
        f'target templates available: {inputs["target_templates_available"]}')
    return manifest


# ------------------------------------------------------------------------------------- loading
def iter_cache(cache_dir, uids: Optional[Iterable[str]] = None) -> Iterator[ExecutionRecord]:
    want = set(uids) if uids is not None else None
    for p in sorted((Path(cache_dir) / 'shards').glob('shard_*.pkl')):
        with open(p, 'rb') as fh:
            for rec in pickle.load(fh):
                if want is None or rec.ex.uid in want:
                    yield rec


def load_cache(cache_dir, uids: Optional[Iterable[str]] = None) -> List[ExecutionRecord]:
    return list(iter_cache(cache_dir, uids))


def cache_manifest(cache_dir) -> dict:
    return json.loads((Path(cache_dir) / 'manifest.json').read_text())


# ------------------------------------------------------------------------------------- labels
def cluster_template_counts(records: Iterable[ExecutionRecord]) -> Dict[str, Dict[str, int]]:
    """Weights of the ``template_matched`` benign policy for ONE record set (the scope):
    related-document cluster -> frame template -> number of PERTURBED records of ``records`` in that
    cluster whose primary target row has that template.  Every target counts, whatever its call
    (structure only).  Records outside ``records`` count nowhere: pass exactly the record set being
    labelled (``split_datasets`` passes one manifest partition at a time)."""
    out: Dict[str, Counter] = {}
    for rec in records:
        t = rec.m2_target_template
        if rec.meta.condition == 'perturbed' and t is not None and rec.meta.cluster is not None:
            out.setdefault(rec.meta.cluster, Counter())[t] += 1
    return {c: dict(sorted(v.items())) for c, v in sorted(out.items())}


def m2_label_of(rec: ExecutionRecord, benign_policy: str, onset_missing: str = 'exclude',
                benign_export_available: bool = True, include_heldout_benign: bool = True,
                benign_selection_seed: int = 0, benign_template_weights: Optional[Mapping[str, float]] = None) -> M2Label:
    """``benign_template_weights`` (template_matched only) is THIS execution's w_x: the template
    counts of its own cluster in the labelled record set (``cluster_template_counts``)."""
    if rec.meta.condition == 'perturbed':
        lab = target_label(rec.m2_target, rec.ex.events, onset_missing)
        return attach_evidence(lab, rec.m2_evidence)
    if not (benign_export_available and rec.benign_export_available) and benign_policy != 'exclude':
        return M2Label('excluded', None, 'benign', reason='benign_export_unavailable')
    if benign_policy == 'template_matched' and not rec.target_templates_available:
        return M2Label('excluded', None, 'benign', reason='target_templates_unavailable')
    lab = benign_label(rec.m2_benign, rec.ex.events, benign_policy, onset_missing, include_heldout_benign,
                       selection_seed=benign_selection_seed, template_weights=benign_template_weights)
    return attach_evidence(lab, rec.m2_evidence)


def attach_evidence(lab: M2Label, evidence: Optional[Mapping[str, dict]]) -> M2Label:
    """Copy the evidence onsets of the label's onset key into its :class:`Onset` (``evidence_available`` stays
    False when the cache has none, so the ``evidence_free`` boundary refuses rather than guessing)."""
    if lab.status != 'alarm' or lab.onset is None or evidence is None:
        return lab
    ev = evidence.get(lab.onset.key)
    if ev is None:
        raise ValueError(f'no evidence onsets for the onset key {lab.onset.key!r} (have {sorted(evidence)})')
    on = dataclasses.replace(lab.onset, evidence_start=ev.get('t2'), evidence_t1=ev.get('t1'),
                             evidence_t3=ev.get('t3'), evidence_available=True)
    return dataclasses.replace(lab, onset=on)


def m3_label_of(rec: ExecutionRecord) -> M3Label:
    return m3_label(rec.m3, rec.meta.condition)


def label_policy(cfg: Optional[Mapping] = None, **kw) -> dict:
    """Effective label policy (config ``policy`` block overridden by keyword arguments)."""
    base = dict(C.get(cfg or {}, 'policy') or {})
    pol = {'benign_policy': base.get('benign_policy', PRIMARY_BENIGN_POLICY),
           'benign_selection_seed': base.get('benign_selection_seed', 0),
           'onset_boundary': base.get('onset_boundary', 'checkpoint_issue'),
           'instance_end': base.get('instance_end', 'final_issue'),
           'onset_missing': base.get('onset_missing', 'exclude'),
           'population': base.get('population', 'primary'),
           'include_heldout_benign': base.get('include_heldout_benign', True),
           'level': base.get('level', 'event')}
    pol.update({k: v for k, v in kw.items() if v is not None})
    return pol


def make_dataset(records: Sequence[ExecutionRecord], task: str = 'm2', *, purpose: str = 'eval',
                 benign_export_available: bool = True, name: str = '',
                 target_template_counts: Optional[Mapping[str, Mapping[str, int]]] = None,
                 **policy) -> Tuple[ForecastDataset, Dict[str, object]]:
    """(ForecastDataset, uid -> execution-level label) for one task / policy / population / level.

    ``purpose='train'`` refuses evaluation-only population sets (e.g. 'decision_relevant').

    Scope of the ``template_matched`` weights: ``target_template_counts`` (cluster -> template ->
    count, from ``cluster_template_counts``); default None = ``cluster_template_counts(records)``,
    i.e. the perturbed records of the record set being labelled, per cluster.  A benign execution's
    weights are those of its own cluster only.  Called on a whole cache (e.g. scripts/confound_audit.py)
    this is whole-cluster counting over the loaded records -- equal to the partition-local weights of
    every cluster-disjoint manifest that drops nothing, but NOT the labels of a split; use
    ``split_datasets`` for split labels.  Global (flat) template weights are refused."""
    bad = [k for k in _GLOBAL_WEIGHT_KEYS if k in policy]
    if bad:
        raise ValueError(f'{bad}: global template weights are not accepted (approved D6: template_matched weights '
                         'are cluster-local and computed from the labelled record set); pass target_template_counts '
                         'from cluster_template_counts(<the record set being labelled>) or nothing')
    pol = label_policy(None, **policy)
    if task not in TASKS:
        raise ValueError(task)
    pop = 'm3' if task == 'm3' and pol['population'] in (None, 'primary') else pol['population']
    if purpose == 'train' and task == 'm2' and pop not in TRAINABLE_SETS:
        raise ValueError(f'population set {pop!r} is evaluation-only; train on one of {sorted(TRAINABLE_SETS)}')
    if not isinstance(records, (list, tuple)):
        records = list(records)
    counts: Optional[Mapping[str, Mapping[str, int]]] = None
    if task == 'm2' and pol['benign_policy'] == 'template_matched':
        counts = cluster_template_counts(records) if target_template_counts is None else target_template_counts
    labels: Dict[str, object] = {}
    insts: List[PredictionInstance] = []
    execs: List[ObservedExecution] = []
    meta: Dict[str, EvalMeta] = {}
    for rec in records:
        uid = rec.ex.uid
        if task == 'm2':
            w = None
            if counts is not None and rec.meta.condition != 'perturbed':
                if rec.meta.cluster is None:
                    raise ValueError(f'benign record {uid} has no related-document cluster (template_matched needs '
                                     'it); build records with build_cache / make_record')
                w = counts.get(rec.meta.cluster, {})
            lab = m2_label_of(rec, pol['benign_policy'], pol['onset_missing'], benign_export_available,
                              bool(pol['include_heldout_benign']), int(pol.get('benign_selection_seed') or 0), w)
            ii = m2_instances(rec.ex, lab, pol['onset_boundary'], pol['instance_end'])
        else:
            lab = m3_label_of(rec)
            ii = m3_instances(rec.ex, lab, pol['instance_end'])
        labels[uid] = lab
        ii = select(ii, pop, pol['level'])
        if ii:
            insts.extend(ii)
            execs.append(rec.ex)
            meta[uid] = rec.meta
    ds = ForecastDataset(execs, insts, meta, name or f'{task}:{pop}:{pol["level"]}')
    return ds, labels


#: training-condition filter (``train_condition``): 'perturbed' drops benign executions from TRAINING only
TRAIN_CONDITIONS = ('all', 'perturbed')


def split_datasets(records: Sequence[ExecutionRecord], manifest: Mapping, task: str = 'm2',
                   train_population: Optional[str] = None, eval_population: Optional[str] = None,
                   benign_export_available: bool = True, train_condition: str = 'all',
                   **policy) -> Dict[str, Tuple[ForecastDataset, Dict[str, object]]]:
    """Datasets for train / val / test of one split manifest.  Train and val use the training
    population (validation selects models for that population); test uses ``eval_population``
    (default: the training population).  ``train_condition='perturbed'`` keeps only perturbed
    executions in TRAIN (sensitivity without benign pseudo-target labels); validation and test are
    never condition-filtered here (selection and evaluation scopes filter them downstream).

    Each partition is labelled from its OWN records only: the ``template_matched`` weights of a
    partition are ``cluster_template_counts`` of the records the manifest assigns to it (counted
    before the train-condition filter, which removes benign records only and so changes no count).
    Executions the manifest drops or puts out of scope are in no partition and count nowhere."""
    if train_condition not in TRAIN_CONDITIONS:
        raise ValueError(f'unknown train_condition {train_condition!r}; expected one of {TRAIN_CONDITIONS}')
    pol = label_policy(None, **policy)
    trp = train_population or pol['population']
    evp = eval_population or trp
    by_split: Dict[str, List[ExecutionRecord]] = {'train': [], 'val': [], 'test': []}
    asg = manifest['assignment']
    for rec in records:
        s = asg.get(rec.ex.uid)
        if s is not None:
            by_split[s].append(rec)
    out = {}
    for s, recs in by_split.items():
        counts = cluster_template_counts(recs)                  # partition-local scope (D6)
        if s == 'train' and train_condition != 'all':
            recs = [r for r in recs if r.meta.condition == train_condition]
        p = dict(pol, population=evp if s == 'test' else trp)
        out[s] = make_dataset(recs, task, purpose='train' if s == 'train' else 'eval',
                              benign_export_available=benign_export_available, name=f'{task}:{s}',
                              target_template_counts=counts, **p)
    return out

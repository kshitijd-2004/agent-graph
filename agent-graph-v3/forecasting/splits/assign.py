"""Reproducible, hash-based assignment of whole fixture groups to train / val / test.

Unit of assignment: the related-document CLUSTER of the fixture (``grouping: cluster``, default) or
the coarser company / repository group (``grouping: company``).  Every execution of a fixture --
perturbed executions of every LEP and topology, and the fixture's benign executions -- inherits
the split of its group.  Group draws ``u(g) = sha256(salt | seed | g) / 2**256`` are independent of
the corpus size and of the setting, so the same group lands in the same region of [0, 1) in every
setting of one seed (nested, comparable splits).

Settings (``SETTINGS``)
-----------------------
in_distribution    u < f_train -> train, u < f_train + f_val -> val, else test.  Everything kept.
heldout_family     test = every group of family F (groups never span families: cluster keys are
                   family-specific -- asserted); the other groups -> train / val in the ratio
                   f_train : f_val.  strict == coverage.
heldout_topology   strict:   groups -> train / val / test as in-distribution; test groups keep only
                             executions of topology T, train / val groups only the other
                             topologies; the rest is DROPPED (recorded).  Cluster-disjoint.
                   coverage: test = every execution of topology T (all groups); other executions
                             -> train / val by group.  NOT cluster-disjoint (test fixtures share
                             documents, benign repetitions in other topologies, and calibration
                             units with train) -- reported as ``shared_groups``.
heldout_lep        strict:   groups -> train / val / test; test groups keep LEP-k executions and
                             their benign executions, train / val groups keep the other LEPs and
                             their benign executions; LEP-k executions of train / val groups and
                             other-LEP executions of test groups are DROPPED.  Cluster-disjoint and
                             LEP k absent from train and val.
                   coverage: test = every LEP-k execution (all groups), no benign; train / val =
                             all other executions by group.  LEP k absent from train / val, but
                             test fixtures (their documents and benign behaviour) are in train.
within_campaign C  scope = executions of campaign C (``EvalMeta.campaign``); in-distribution
                   assignment of their groups.  Executions of other campaigns are OUT OF SCOPE
                   (counted in ``scope``, not listed); executions without a campaign likewise.
                   One manifest per campaign.  Cluster-disjoint.
heldout_campaign C strict:   as heldout_topology strict with the campaign: test groups keep
                             campaign-C executions, train / val groups the other campaigns; the
                             rest is DROPPED.  Cluster-disjoint; C absent from train and val.
                   coverage: test = every campaign-C execution; train / val = other executions by
                             group.  NOT cluster-disjoint (the same fixtures run in several
                             campaigns, e.g. CW benign regenerated in November).
                   Executions without a campaign are dropped ('campaign_unknown').

Feasibility (:func:`feasibility`): per split counts of executions, groups, labelled alarmed and
negative executions against configurable minima; ``scripts/make_splits.py`` records the result in
the manifest and refuses (by default) to write campaign manifests that fail it.

Validation never contains the held-out value, so model selection never sees it.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..core.schema import EvalMeta
from .clusters import grouping as _grouping

SETTINGS = ('in_distribution', 'heldout_family', 'heldout_topology', 'heldout_lep', 'within_campaign',
            'heldout_campaign')
VARIANTS = ('strict', 'coverage')
SPLITS = ('train', 'val', 'test')
DEFAULT_SALT = 'agentprop-forecast-split-v1'   # code default; configs/data.yaml sets the salt of record
DEFAULT_FRACTIONS = (0.6, 0.2, 0.2)
_ATTR = {'heldout_family': 'task_family', 'heldout_topology': 'topology', 'heldout_lep': 'lep',
         'heldout_campaign': 'campaign', 'within_campaign': 'campaign'}
#: settings with a strict / coverage variant
VARIANT_SETTINGS = ('heldout_topology', 'heldout_lep', 'heldout_campaign')
#: default feasibility minima per split (docs/SPLITS.md; configurable in configs/data.yaml)
DEFAULT_MINIMA = {'executions': {'train': 200, 'val': 50, 'test': 100},
                  'groups': {'train': 20, 'val': 5, 'test': 10},
                  'alarmed': {'train': 50, 'val': 20, 'test': 30},
                  'negatives': {'train': 50, 'val': 20, 'test': 30}}


def group_u(group: str, seed: int, salt: str = DEFAULT_SALT) -> float:
    h = hashlib.sha256(f'{salt}|{int(seed)}|{group}'.encode()).digest()
    return int.from_bytes(h, 'big') / float(1 << 256)


def _split3(u: float, fr: Tuple[float, float, float]) -> str:
    if u < fr[0]:
        return 'train'
    if u < fr[0] + fr[1]:
        return 'val'
    return 'test'


def _split2(u: float, fr: Tuple[float, float, float]) -> str:
    return 'train' if u < fr[0] / (fr[0] + fr[1]) else 'val'


def _check_fractions(fr) -> Tuple[float, float, float]:
    fr = tuple(float(x) for x in fr)
    if len(fr) != 3 or any(x < 0 for x in fr) or abs(sum(fr) - 1.0) > 1e-9 or fr[0] <= 0:
        raise ValueError(f'fractions must be three non-negative numbers summing to 1 with train > 0: {fr}')
    return fr


def make_split(metas: Sequence[EvalMeta], setting: str = 'in_distribution', seed: int = 0, *,
               held_out: Optional[str] = None, variant: str = 'strict', grouping: str = 'cluster',
               fractions: Sequence[float] = DEFAULT_FRACTIONS, salt: str = DEFAULT_SALT,
               fixture_universe: Optional[Iterable[str]] = None,
               exclude_from_test: Optional[Sequence[Mapping[str, str]]] = None) -> dict:
    """Split manifest (JSON-serializable) for executions ``metas``.

    ``fixture_universe`` -- all fixtures of the corpus (cluster partitions depend on it); defaults
    to the fixtures of ``metas``.  Executions are keyed by their opaque ``uid``.

    ``exclude_from_test`` -- inspected-case exclusion (IC-1 / IC-2, docs/INSPECTED_CASES_20261214.md): a list of
    ``{fixture, reason, date}``; every execution whose split GROUP contains one of these fixtures is removed
    from the TEST partition after assignment (recorded in ``dropped`` with the given reason).  Group draws,
    train / val assignments and the salt are unchanged; excluded test executions are never moved to train or
    validation.
    """
    if setting not in SETTINGS:
        raise ValueError(f'unknown setting {setting!r}; expected {SETTINGS}')
    if variant not in VARIANTS:
        raise ValueError(f'unknown variant {variant!r}')
    fr = _check_fractions(fractions)
    if setting != 'in_distribution' and not held_out:
        raise ValueError(f'setting {setting} needs held_out=<value>')
    universe = sorted(set(fixture_universe) if fixture_universe is not None else {m.fixture_id for m in metas})
    missing = {m.fixture_id for m in metas} - set(universe)
    if missing:
        raise ValueError(f'{len(missing)} fixtures missing from the fixture universe, e.g. {sorted(missing)[:3]}')
    gmap = _grouping(universe, grouping)
    by_group: Dict[str, List[EvalMeta]] = defaultdict(list)
    for m in metas:
        by_group[gmap[m.fixture_id]].append(m)
    attr = _ATTR.get(setting)
    assignment: Dict[str, str] = {}
    dropped: Dict[str, str] = {}
    group_split: Dict[str, str] = {}
    scope = None
    if setting == 'within_campaign':
        n_all = len(metas)
        out_cnt = Counter('campaign_unknown' if m.campaign is None else 'other_campaign'
                          for m in metas if m.campaign != held_out)
        by_group = defaultdict(list)
        for m in metas:
            if m.campaign == held_out:
                by_group[gmap[m.fixture_id]].append(m)
        scope = {'campaign': held_out, 'n_in_scope': n_all - sum(out_cnt.values()),
                 'n_out_of_scope': dict(sorted(out_cnt.items()))}
    elif setting == 'heldout_campaign':
        for g in list(by_group):
            keep = []
            for m in by_group[g]:
                if m.campaign is None:
                    dropped[m.uid] = 'campaign_unknown'
                else:
                    keep.append(m)
            by_group[g] = keep
    u = {g: group_u(g, seed, salt) for g in sorted(by_group)}

    def match(m: EvalMeta) -> bool:
        return getattr(m, attr) == held_out

    if setting in ('in_distribution', 'within_campaign'):
        for g, ms in by_group.items():
            group_split[g] = _split3(u[g], fr)
            for m in ms:
                assignment[m.uid] = group_split[g]
    elif setting == 'heldout_family':
        for g, ms in by_group.items():
            fams = {m.task_family for m in ms}
            if held_out in fams and len(fams) > 1:
                raise ValueError(f'group {g} spans families {sorted(fams)}; held-out family split undefined')
            group_split[g] = 'test' if held_out in fams else _split2(u[g], fr)
            for m in ms:
                assignment[m.uid] = group_split[g]
    elif variant == 'strict':
        for g, ms in by_group.items():
            s = _split3(u[g], fr)
            group_split[g] = s
            for m in ms:
                neutral = attr == 'lep' and m.condition == 'benign'
                if s == 'test':
                    if match(m) or neutral:
                        assignment[m.uid] = 'test'
                    else:
                        dropped[m.uid] = 'other_value_in_test_group'
                else:
                    if match(m):
                        dropped[m.uid] = 'heldout_value_in_train_or_val_group'
                    else:
                        assignment[m.uid] = s
    else:  # coverage
        for g, ms in by_group.items():
            s = _split2(u[g], fr)
            group_split[g] = s
            for m in ms:
                assignment[m.uid] = 'test' if match(m) else s
    meta_by_uid = {m.uid: m for m in metas}
    if setting == 'within_campaign':
        meta_by_uid = {m.uid: m for ms in by_group.values() for m in ms}
    excl = exclusion_record(exclude_from_test, gmap)
    if excl is not None:
        reason_of = {g: r for g, r in excl['reasons_by_group'].items()}
        for uid in [x for x, sp in assignment.items() if sp == 'test']:
            g = gmap[meta_by_uid[uid].fixture_id]
            if g in reason_of:
                del assignment[uid]
                dropped[uid] = reason_of[g]
    groups_by_split: Dict[str, set] = defaultdict(set)
    for uid, s in assignment.items():
        groups_by_split[s].add(gmap[meta_by_uid[uid].fixture_id])
    shared = sorted((groups_by_split['test'] & (groups_by_split['train'] | groups_by_split['val'])))
    counts = {s: dict(sorted(Counter((meta_by_uid[x].condition for x, sp in assignment.items() if sp == s)).items()))
              for s in SPLITS}
    for s in SPLITS:
        counts[s]['executions'] = sum(1 for sp in assignment.values() if sp == s)
        counts[s]['groups'] = len(groups_by_split[s])
    return {
        'kind': 'agentprop-forecasting-split',
        'setting': setting, 'held_out': held_out, 'variant': variant if setting in VARIANT_SETTINGS else None,
        'seed': int(seed), 'salt': salt, 'grouping': grouping, 'fractions': list(fr),
        'fixture_universe_size': len(universe),
        'cluster_disjoint': not shared,
        'shared_groups': shared,
        'group_split': dict(sorted(group_split.items())),
        # split of each fixture's GROUP (used by labels/split_local_calibration.py); under the
        # coverage variants test executions come from every group, so this is the train/val split
        'fixture_split': {f: group_split[gmap[f]] for f in sorted({m.fixture_id for m in meta_by_uid.values()})
                          if gmap[f] in group_split},
        # fixture -> split group under ``grouping`` (the cluster-bootstrap unit 'split_group' reads it)
        'fixture_group': {f: gmap[f] for f in sorted({m.fixture_id for m in meta_by_uid.values()})},
        'assignment': dict(sorted(assignment.items())),
        'dropped': dict(sorted(dropped.items())),
        'dropped_counts': dict(sorted(Counter(dropped.values()).items())),
        'counts': counts,
        **({'scope': scope} if scope is not None else {}),
        **({'excluded_from_test': {k: v for k, v in excl.items() if k != 'reasons_by_group'}}
           if excl is not None else {}),
    }


def exclusion_record(entries: Optional[Sequence[Mapping[str, str]]], gmap: Mapping[str, str]) -> Optional[dict]:
    """Resolve an inspected-case exclusion list to split groups (IC-1 / IC-2).  ``None`` if no list.

    Every listed fixture must exist in the fixture universe (a typo must not silently exclude nothing).  The
    record carries the canonical list hash so a manifest proves which frozen list it applied."""
    if not entries:
        return None
    rows = sorted(({'fixture': str(e['fixture']), 'reason': str(e.get('reason', 'inspected_case_study')),
                    'date': str(e.get('date', ''))} for e in entries), key=lambda e: e['fixture'])
    unknown = [e['fixture'] for e in rows if e['fixture'] not in gmap]
    if unknown:
        raise ValueError(f'exclude_from_test fixtures not in the fixture universe: {unknown}')
    reasons: Dict[str, str] = {}
    for e in rows:
        reasons.setdefault(gmap[e['fixture']], e['reason'])
    groups = sorted(reasons)
    return {'entries': rows, 'groups': groups,
            'group_fixtures': {g: sorted(f for f, x in gmap.items() if x == g) for g in groups},
            'list_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
            'reasons_by_group': reasons}


def merge_minima(minima: Optional[Mapping] = None) -> Dict[str, Dict[str, int]]:
    out = {k: dict(v) for k, v in DEFAULT_MINIMA.items()}
    for k, v in (minima or {}).items():
        if k not in out:
            raise ValueError(f'unknown feasibility quantity {k!r}; expected {sorted(out)}')
        if isinstance(v, Mapping):
            out[k].update({s: (None if x is None else int(x)) for s, x in v.items()})
        else:                                           # one number for every split
            out[k] = {s: (None if v is None else int(v)) for s in SPLITS}
    return out


def feasibility(manifest: Mapping, status: Optional[Mapping[str, Optional[str]]] = None,
                minima: Optional[Mapping] = None) -> dict:
    """Per-split counts against minimum requirements.

    ``status``: uid -> 'alarm' | 'negative' for executions with a determinate execution-level label
    (anything else counts as unlabelled).  Without ``status`` only executions and groups are
    checked (``labels_checked: false``).  Returns ``{feasible, problems, per_split, minima}``."""
    mins = merge_minima(minima)
    per: Dict[str, dict] = {}
    problems: List[str] = []
    for s in SPLITS:
        uids = [u for u, sp in manifest['assignment'].items() if sp == s]
        c = {'executions': len(uids), 'groups': int(manifest['counts'][s]['groups'])}
        # labels are counted on TRAIN and VALIDATION only: a manifest is never accepted or refused on test-split
        # label counts (audit 2026-12-13, splits F6; approved D-i 2026-12-14)
        if status is not None and s != 'test':
            c['alarmed'] = sum(1 for u in uids if status.get(u) == 'alarm')
            c['negatives'] = sum(1 for u in uids if status.get(u) == 'negative')
            c['unlabelled'] = len(uids) - c['alarmed'] - c['negatives']
        per[s] = c
        for k, need in mins.items():
            n = need.get(s)
            if k in c and n is not None and c[k] < n:
                problems.append(f'{s}: {k} {c[k]} < {n}')
    return {'feasible': not problems, 'problems': problems, 'per_split': per, 'minima': mins,
            'labels_checked': status is not None, 'test_labels_read': False}


def integrity(manifest: Mapping, metas: Mapping[str, EvalMeta]) -> dict:
    """Split-integrity checks of one manifest (author requirement 2026-12-14 sec. 5).

    * every SPLIT GROUP, every related-document CLUSTER and every FIXTURE has all its assigned executions (both
      conditions) in one split -- benign repetitions, the M2 references of a target (same fixture) included;
    * no BENIGN TRAINING execution comes from a cluster or group with validation / test executions;
    * the declared ``shared_groups`` of coverage variants are the only exceptions (reported, not violations).
    Returns ``{ok, violations, checked}``; ``ok`` is False on any violation of a cluster-disjoint manifest."""
    asg = manifest['assignment']
    fg = manifest.get('fixture_group') or {}
    shared = set(manifest.get('shared_groups') or ())
    by: Dict[str, Dict[str, set]] = {'group': defaultdict(set), 'cluster': defaultdict(set), 'fixture': defaultdict(set)}
    for uid, s in asg.items():
        m = metas[uid]
        by['fixture'][m.fixture_id].add(s)
        if m.cluster is not None:
            by['cluster'][m.cluster].add(s)
        g = fg.get(m.fixture_id)
        if g is not None:
            by['group'][g].add(s)
    viol: List[str] = []
    for unit, d in by.items():
        for k, ss in d.items():
            if len(ss) > 1 and not (unit == 'group' and k in shared):
                viol.append(f'{unit} {k} in splits {sorted(ss)}')
    split_of_cluster = {k: ss for k, ss in by['cluster'].items()}
    benign_leak = 0
    for uid, s in asg.items():
        m = metas[uid]
        if s == 'train' and m.condition == 'benign':
            if (split_of_cluster.get(m.cluster) or {s}) - {'train'}:
                benign_leak += 1
    if benign_leak:
        viol.append(f'{benign_leak} benign training executions from clusters with validation / test executions')
    disjoint = bool(manifest.get('cluster_disjoint'))
    return {'ok': not viol if disjoint else True, 'violations': viol if disjoint else [],
            'coverage_variant_overlaps': [] if disjoint else viol,
            'checked': {'groups': len(by['group']), 'clusters': len(by['cluster']), 'fixtures': len(by['fixture']),
                        'benign_train_executions': sum(1 for u, s in asg.items()
                                                       if s == 'train' and metas[u].condition == 'benign')}}


def manifest_bytes(manifest: Mapping) -> bytes:
    """Canonical serialization (sorted keys) -- identical seeds give identical bytes."""
    return json.dumps(manifest, sort_keys=True, indent=1).encode()


def uids_of(manifest: Mapping, split: str) -> List[str]:
    if split not in SPLITS:
        raise ValueError(split)
    return sorted(u for u, s in manifest['assignment'].items() if s == split)


def split_of_fixture(manifest: Mapping, metas: Mapping[str, EvalMeta]) -> Dict[str, str]:
    """fixture -> split for strict manifests (raises if a fixture is in two splits)."""
    out: Dict[str, str] = {}
    for uid, s in manifest['assignment'].items():
        f = metas[uid].fixture_id
        if out.setdefault(f, s) != s:
            raise ValueError(f'fixture {f} is in two splits ({out[f]}, {s}); manifest is not cluster-disjoint')
    return out

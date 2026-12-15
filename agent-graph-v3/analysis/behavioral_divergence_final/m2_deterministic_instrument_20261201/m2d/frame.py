"""The comparison frame: exactly the repaired pipeline's `early` design rows,
read (metadata only) from its regenerated score cache.

targets   16,767 logical perturbed IDs of the frozen ledger; 16,680 have an
          early benign triple (reps 0-2 of the same fixture x topology) and get
          three rows (reference pairs 01 / 02 / 12, one marked primary by the
          pre-scoring shape rule); the 6 second physical executions of
          reused IDs are separate rows (collision_extra) and excluded from
          the paired frame; 87 IDs have no early pair (unknown by construction)
benign    every rotation j of an early triple (pseudo-target j vs the other
          two) under every checkpoint template (key set x origin roles) of its
          family x topology whose keys exist in all three runs
clusters  related-document clusters (filing / paper / issue), m2r keys;
          company- and repository-level clusters are added for sensitivity
"""
from __future__ import annotations

import collections
import gzip
import json
import pickle

from . import paths

FIELDS = ('trace_id', 'exec_id', 'fixture', 'topology', 'family', 'mode', 'lep', 'cluster', 'kind', 'design',
          'subset', 'primary', 'refs', 'keys', 'template', 'rotation', 'applicable', 'refs_shape_matched',
          'target_shape_matched', 'collision_extra', 'origin_roles_prefix', 'origin_roles', 'target_meta',
          'ref_meta', 'eligible_keys')


def _load_rows():
    rows = []
    with gzip.open(paths.FABLE_SCR / 'm2r_cache' / 'scores.jsonl.gz', 'rt') as fh:
        for line in fh:
            if '"design": "early"' not in line:
                continue
            r = json.loads(line)
            rows.append({k: r[k] for k in FIELDS if k in r})
    return rows


def company_cluster(fixture: str) -> str:
    """Coarser clusters: financial = company ticker, code = repository,
    research = the related-document cluster itself."""
    p = fixture.split('_')
    if fixture.startswith('fin_finqa_'):
        return 'co:' + p[3]
    if fixture.startswith('code_review_swe_'):
        return 'repo:' + p[3] + '/' + p[4]
    return 'res:' + fixture


def load(cache=True):
    """Frame rows with integer row ids (targets first, then benign)."""
    pk = paths.CACHE / 'frame.pkl'
    if cache and pk.exists():
        return pickle.load(open(pk, 'rb'))
    rows = _load_rows()
    tg = sorted([r for r in rows if r['kind'] == 'target'],
                key=lambda r: (r['trace_id'], bool(r.get('collision_extra')), r['subset']))
    bn = sorted([r for r in rows if r['kind'] == 'benign'],
                key=lambda r: (r['exec_id'], r['rotation'], r['template']))
    allr = tg + bn
    for i, r in enumerate(allr):
        r['rid'] = i
        r['company'] = company_cluster(r['fixture'])
        tm, rm = r.get('target_meta'), r.get('ref_meta') or []
        r['campaign'] = ('same_month' if tm and all(m and m['month'] == tm['month'] for m in rm)
                         else 'mixed_month')
        r['t_month'] = tm['month'] if tm else None
        r['template_key'] = r.get('template') or '|'.join(
            [r['family'], r['topology'], ','.join(r['keys']), ','.join(r.get('origin_roles_prefix') or [])])
    out = {'rows': allr, 'n_target_rows': len(tg)}
    pickle.dump(out, open(pk, 'wb'))
    return out


def primary_targets(fr):
    return [r for r in fr['rows'] if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')]


def benign_rows(fr):
    return [r for r in fr['rows'] if r['kind'] == 'benign']


def frame_ids():
    """The 16,767 logical perturbed IDs of the frozen ledger (paired frame)."""
    ids = set()
    with gzip.open(paths.FABLE_SCR / 'orig_out' / 'calls.jsonl.gz', 'rt') as fh:
        for line in fh:
            ids.add(json.loads(line)['trace_id'])
    return ids


def by_group(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[r['fixture'] + '__' + r['topology']].append(r)
    return g
